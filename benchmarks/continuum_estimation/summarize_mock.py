"""Verify the full mock, nested source lists and independent training split before plotting."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from mock_cygnus import EXTENDED
from mock_inputs import verify_weeks
from mock_project import METHODS
from mock_variable import ALL
from pool_detector import VARIANTS
from summarize_motion import check_keys


def inspect_fits(directory, sizes, fraction):
    table = pd.read_csv(directory/"estimates.csv")
    runs = pd.read_csv(directory/"fits.csv")
    controls = [(m, n, k) for m in METHODS for n in sizes for k in ("integrated", "fixed", "free")]
    check_keys(runs, ["method", "sources", "model"], controls)
    check_keys(table, ["method", "sources", "model", "name"],
               [(m, n, k, name) for m, n, k in controls for name in
                (*ALL[:n], *(("Crab_below", "Crab_above") if k == "free" else ()))])
    if ((table.noise <= 0.).any() or (table.unit <= 0.).any()
            or not np.isfinite(table[["scale", "unit", "noise", "flux"]]).all().all()
            or not np.isfinite(runs.condition).all()
            or (table[table.model != "integrated"].positive < 0).any()):
        raise ValueError("Nonphysical rates or invalid conditional errors.")
    np.testing.assert_allclose(table.flux, table.scale*table.unit, rtol=1.e-9, atol=1.e-13)
    np.testing.assert_allclose(table.offset, table.scale-1., atol=1.e-10)
    for m, n, variant in controls:
        raw = np.load(directory/"fits"/f"{m}_{n}_{variant}.npz")
        results = table[(table.method == m) & (table.sources == n) & (table.model == variant)]
        np.testing.assert_array_equal(results.name, raw["names"])
        np.testing.assert_allclose(results.scale*fraction, raw["scale"], atol=1.e-10)
        np.testing.assert_allclose(results.noise*fraction, np.sqrt(np.diag(raw["covariance"])))
        if variant != "integrated":
            np.testing.assert_allclose(results.positive*fraction, raw["positive"], atol=1.e-10)
    return table.assign(fraction=fraction), runs.assign(fraction=fraction)


def held_out(folder, count, observed):
    data = pd.concat([pd.read_csv(folder/f"{m}_heldout.csv") for m in METHODS], ignore_index=True)
    check_keys(data, ["method", "variant"], [(m, v) for m in METHODS for v in ("separate", *VARIANTS)])
    if ((data.observed != observed).any() or (data.unsupported != 0).any() or (data.deviance <= 0.).any()
            or not np.isfinite(data[["observed", "expected", "seconds", "deviance"]]).all().all()):
        raise ValueError("Held-out events or support changed.")
    for method in METHODS:
        result = data[data.method == method].set_index("variant")
        for label in ("pooled", "separate"):
            np.testing.assert_allclose(result[f"vs_{label}"],
                                       1.-result.deviance/result.loc[label, "deviance"], atol=1.e-12)
    return data.assign(sources=count)


def review(base, nine, ten, train, joint, out):
    out.mkdir(parents=True, exist_ok=True)
    weeks = pd.read_csv(base/"weeks.csv")
    verify_weeks(weeks)
    if weeks.sha256.nunique() != 14 or not weeks.sha256.str.fullmatch("[0-9a-f]{64}").all():
        raise ValueError("Expected unique weekly checksums.")
    full = json.loads((base/"observation.json").read_text())
    split = json.loads((train/"split.json").read_text())
    if split["seed"] != 2420 or split["fraction"] != .8:
        raise ValueError("The training split is different from the planned one.")
    for key in ("fitted", "retained", "rows", "excluded", "energy_counts"):
        np.testing.assert_array_equal(np.array(split["training"][key])+split["testing"][key], full[key])
    composition = pd.read_csv(nine/"composition.csv").set_index("name")
    np.testing.assert_array_equal(composition.index, ["mock", "background", *EXTENDED, "other"])
    np.testing.assert_array_equal(composition.iloc[0], composition.iloc[1:].sum())
    np.testing.assert_equal(int(composition.loc["mock", "live"]), full["retained"])
    inventory = pd.read_csv(nine/"frozen_inventory.csv").sort_values("name")
    same = pd.read_csv(nine/"limited_inventory.csv").sort_values("name")
    pd.testing.assert_frame_equal(inventory, same)
    if inventory.name.nunique() != 62 or inventory.retained.sum() != composition.loc["other", "live"]:
        raise ValueError("Extra source files do not cover the remaining live counts.")
    fits = [inspect_fits(d, sizes, p) for d, sizes, p in [
        (base, [5, 8], 1.), (nine, [9], 1.), (ten, [10], 1.),
        (train, [9], .8), (joint, [10], .8)]]
    estimates, diagnostics = [pd.concat(group, ignore_index=True) for group in zip(*fits)]
    estimates.to_csv(out/"estimates.csv", index=False)
    diagnostics.to_csv(out/"fits.csv", index=False)
    for label in ("fixed", "free"):
        tab = estimates[(estimates.model == label) & (estimates.fraction == 1.)]
        wide = tab.pivot(index=["method", "name"], columns="sources", values="scale")
        wide.to_csv(out/f"{label}.csv")
    scores = pd.concat([held_out(folder, n, split["testing"]["fitted"])
                        for folder, n in [(train, 9), (joint, 10)]], ignore_index=True)
    scores.to_csv(out/"heldout.csv", index=False)
    cases = scores.pivot(index=["method", "variant"], columns="sources", values="deviance")
    cases["drop"] = 1.-cases[10]/cases[9]
    cases.to_csv(out/"added_source.csv")
    print(cases.round(6).to_string())
    parts = pd.read_csv(ten/"parts.csv")
    if not np.isfinite(parts.select_dtypes(include="number")).all().all():
        raise ValueError("Missing terms in catalog decomposition.")
    check_keys(parts, ["method", "sources", "model", "name"],
               [(m, n, k, name) for m in METHODS for n in (9, 10) for k in ("fixed", "free")
                for name in (*ALL[:n], *(("Crab_below", "Crab_above") if k == "free" else ()))])
    columns = ["method", "sources", "model", "name"]
    match = estimates[estimates.fraction == 1.].set_index(columns)
    np.testing.assert_allclose(parts["sum"], match.loc[parts.set_index(columns).index].scale, atol=1.e-9)
    overlap = pd.concat([pd.read_csv(d/"overlap"/"overlap.csv") for d in (ten, joint)], ignore_index=True)
    check_keys(overlap, ["method", "variant", "fraction"],
               [(m, v, p) for m in METHODS for v in ("none", "single", "split") for p in (1., .8)])
    overlap.to_csv(out/"overlap.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "nine", "ten", "train", "joint", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    review(args.base, args.nine, args.ten, args.train, args.joint, args.output)


if __name__ == "__main__":
    main()
