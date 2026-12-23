"""Build review tables from completed detector, sky and calibration files."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from score_motion import levels


FIELDS = ("Crab", "CenA", "cygX3", "NGC_4151", "NGC_1068")


def collect(directory, pattern):
    files = sorted(directory.glob(pattern))
    if not files:
        raise ValueError(f"No {pattern} files in {directory}.")
    # "null" labels the field with no source. Preserve it as a real method.
    return pd.concat([pd.read_csv(p, keep_default_na=False, na_values=[""])
                      for p in files], ignore_index=True)


def check_keys(table, keys, expected):
    observed = list(table[list(keys)].itertuples(index=False, name=None))
    if len(observed) != len(set(observed)) or set(observed) != set(expected):
        raise ValueError(f"Missing, duplicate or unexpected rows for {keys}.")


def original_tables(root, out):
    keys = ["name", "injected"]
    sky = collect(root/"sky", "sky_*.csv")
    sky["seed"] = sky["seed"].fillna(-1).astype(int)
    expected = [(name, level) for name in FIELDS for level in levels(name)]
    check_keys(sky, keys + ["degree", "seed"], [(n, f, d, s) for n, f in expected
                                               for d in (0, 1) for s in (-1, *range(2101, 2106))])
    sky["first_bin"] = sky["first_bin"].fillna(0).astype(int) if "first_bin" in sky else 0
    sky["max_iterations"] = sky["max_iterations"].fillna(2000).astype(int)
    sky["projection_gap"] = sky["error"] - sky["predicted_error"]
    sky.to_csv(out / "sky.csv", index=False)
    original = sky[sky.seed == -1]
    cut = collect(root/"skycut", "sky_*.csv")
    check_keys(cut, keys + ["degree"], [(n, f, d) for n, f in expected for d in (0, 1)])
    motion = collect(root/"frozen", "motion_*.csv")
    bands = pd.read_csv(root/"spectra"/"bands.csv")
    for table in (motion, bands):
        check_keys(table, keys, expected)
    columns = ["library_flux", "scale", "noise", "null_component", "response",
               "background_projection", "fit_s", "map_s"]
    comparison = motion.set_index(keys)[columns].copy()
    comparison["sky_reference"] = original.query("degree == 0").set_index(keys).target
    for label, table in [("sky", original), ("cut", cut)]:
        for i, method in enumerate(["rank8", "dipole"]):
            comparison[f"{label}_{method}"] = table[table.degree == i].set_index(keys).recovered
    comparison["band"] = bands.set_index(keys).band
    comparison["band_noise"] = bands.set_index(keys).band_noise
    comparison["gain"] = comparison["scale"] - comparison.groupby(level=0)["scale"].transform(
        lambda values: values.xs(0., level=1).iloc[0])
    if not np.isfinite(comparison.to_numpy()).all():
        raise ValueError("Missing original results.")
    comparison.reset_index().to_csv(out/"original.csv", index=False)
    cut.to_csv(out/"sky_cut.csv", index=False)
    controls = collect(root/"validation", "control_*.csv")
    check_keys(controls, ["longitude", "latitude"],
               [(lon, lat) for lon in range(0, 360, 30) for lat in (-30, 0, 30)])
    controls.to_csv(out/"positions.csv", index=False)


def map_tables(root, out):
    table = collect(root/"map_validation", "heldout_*.csv")
    check_keys(table, ["name", "seed", "method"], [(n, s, m) for n in FIELDS
               for s in (2402, 2403, 2404) for m in ("separate", "pooled")])
    if table.unsupported.sum() or not np.isfinite(table.deviance).all():
        raise ValueError("Unsupported held-out observations or invalid deviance.")
    if (table.groupby(["name", "seed"])[["scale", "observed"]].nunique() != 1).any().any():
        raise ValueError("The two maps must use the same training fit and held-out counts.")
    runs = table.pivot(index=["name", "seed"], columns="method", values="deviance")
    runs["improvement"] = 1.-runs.pooled/runs.separate
    runs.to_csv(out/"map_scores.csv")
    table.to_csv(out/"map_runs.csv", index=False)


def trial_tables(root, out, seeds, window=False):
    prefix = "window_" if window else ""
    data = collect(root/f"{prefix}trials", "draw_*.csv")
    if (data.first_bin != 3).any() or (data.degree != ("4-6" if window else "6+8")).any():
        raise ValueError("Do not combine different detector settings.")
    check_keys(data, ["name", "seed", "method", "injected"],
               [(n, s, m, f) for n in FIELDS for s in seeds for f in levels(n)
                for m in (("events", "folded") if f else ("null",))])
    if (data.noise <= 0).any() or not np.isfinite(data[["scale", "noise", "bias"]]).all().all():
        raise ValueError("Invalid amplitude or counting variance.")
    check = data.set_index(["name", "seed", "method", "injected"])
    null = data.loc[data.method == "null"].set_index(["name", "seed"]).scale
    shifts = check.scale - null.reindex(check.index.droplevel([2, 3])).to_numpy()
    np.testing.assert_allclose(check.bias, check.scale - check.index.get_level_values(3), atol=1.e-12)
    filled = check.index.get_level_values(3) > 0
    np.testing.assert_allclose(shifts[filled], check.gain[filled]*check.index.get_level_values(3)[filled],
                               atol=1.e-12)
    data["inside68"] = data.bias.abs() <= data.noise
    data["inside95"] = data.bias.abs() <= 1.96*data.noise
    data["standardized"] = data.bias / data.noise
    summary = data.groupby(["name", "method", "injected"]).agg(
        n=("seed", "size"), median=("scale", "median"), bias=("bias", "median"),
        mean=("scale", "mean"), sd=("scale", "std"), median_noise=("noise", "median"),
        q16=("scale", lambda v: v.quantile(.16)), q84=("scale", lambda v: v.quantile(.84)),
        gain=("gain", "median"), inside68=("inside68", "sum"), inside95=("inside95", "sum"),
        seconds_per_seed=("seconds_per_seed", "median"))
    summary.to_csv(out / f"{prefix}trials.csv")
    data.to_csv(out / f"{prefix}draws.csv", index=False)


def window_tables(root, out):
    """Keep the exploratory settings separate from the frozen comparison."""
    controls = collect(root/"window_controls", "control_*.csv")
    check_keys(controls, ["longitude", "latitude"],
               [(lon, lat) for lon in range(0, 360, 30) for lat in (-30, 0, 30)])
    controls.to_csv(out/"window_positions.csv", index=False)
    expected = [(name, level) for name in FIELDS for level in levels(name)]
    for prefix, source in [("", "frozen"), ("window_", "window")]:
        bands = pd.read_csv(root/f"{prefix}spectra"/"bands.csv")
        fit = collect(root/source, "motion_*.csv")
        for table in (bands, fit):
            check_keys(table, ["name", "injected"], expected)
        if (fit.first_bin != 3).any() or (fit.degree != ("4-6" if prefix else "6+8")).any():
            raise ValueError("Unexpected degrees or energy selection.")
        bands.to_csv(out/f"{prefix}bands.csv", index=False)
        fit.to_csv(out/f"{prefix}motion.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--only", nargs="+", choices=["original", "maps", "trials", "window", "window-trials"],
                        default=["original", "maps", "trials"])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if "original" in args.only:
        original_tables(args.root, args.output)
    if "maps" in args.only:
        map_tables(args.root, args.output)
    if "trials" in args.only:
        trial_tables(args.root, args.output, range(3101, 3133))
    if "window" in args.only:
        window_tables(args.root, args.output)
    if "window-trials" in args.only:
        trial_tables(args.root, args.output, range(3101, 3133), window=True)


if __name__ == "__main__":
    main()
