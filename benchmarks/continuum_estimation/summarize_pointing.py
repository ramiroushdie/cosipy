"""Collect the preselected angular comparison and keep each test field identifiable."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from summarize_motion import FIELDS, check_keys, collect
from score_motion import levels


EXTRA = ("4C71p07", "3C454p3_low", "3C454p3_high")
METHODS = ("frozen", "limited", "pointing")


def make_spectra(transfer, root, out):
    reference = pd.read_csv(transfer/"review"/"original.csv")
    frozen = reference[["name", "injected", "scale", "noise", "library_flux"]].copy()
    frozen.rename(columns={"library_flux": "unit"}, inplace=True)
    frozen["normalization"] = 1.
    frozen["method"] = "frozen"
    frozen["flux"] = frozen.scale*frozen.unit
    fixed = [frozen]
    bands = [pd.read_csv(transfer/"review"/"bands.csv").assign(method="frozen")]
    for section in ["spectra", "quasar", "ref_quasar", "states", "ref_states"]:
        table = pd.read_csv(root/section/"fixed.csv")
        if table.projection_error.max() > 2.e-6:
            raise ValueError("Projected spectrum no longer matches the count response.")
        fixed.append(table)
        for method in table.method.unique():
            bands.append(pd.read_csv(root/section/method/"bands.csv").assign(method=method))
    keys = ["name", "method", "injected"]
    data = pd.concat(fixed, ignore_index=True)
    spectra = pd.concat(bands, ignore_index=True).rename(columns={"flux": "band_flux"})
    expected = [(name, method, level) for name in (*FIELDS, *EXTRA)
                for method in METHODS for level in levels(name)]
    for table in (data, spectra):
        check_keys(table, keys, expected)
    table = data.merge(spectra, on=keys, validate="one_to_one")
    table["population"] = np.where(table.name.isin(FIELDS), "development",
                                   np.where(table.name == EXTRA[0], "new", "time_selection"))
    null = table[table.injected == 0].set_index(["name", "method"])
    index = table.set_index(["name", "method"]).index
    table["offset"] = null.scale.reindex(index).to_numpy()
    table["band_offset"] = null.band.reindex(index).to_numpy()
    table["change"] = table.scale-table.offset
    table["band_change"] = table.band-table.band_offset
    table["fixed_error"] = table.scale-table.injected
    table["band_error"] = table.band-table.injected
    if not np.isfinite(table[["scale", "noise", "band", "band_noise", "offset"]]).all().all():
        raise ValueError("Invalid spectrum or null prediction.")
    np.testing.assert_allclose(table.nominal, table.injected*table.unit, atol=1.e-12)
    table.to_csv(out/"spectra.csv", index=False)
    sky = pd.concat([collect(root/f"sky_{first}", "sky_*.csv") for first in (0, 3)])
    check_keys(sky, ["name", "first_bin", "degree", "injected"],
               [(EXTRA[0], first, d, level) for first in (0, 3) for d in (0, 1) for level in (0., 1.)])
    sky.to_csv(out/"sky_quasar.csv", index=False)


def compare_controls(root, out):
    table = collect(root/"controls", "point_*.csv")
    expected = [(7.5+i*30, lat, m) for i in range(12) for lat in (-20, 0, 20) for m in METHODS]
    check_keys(table, ["longitude", "latitude", "method"], expected)
    if (table.excluded.nunique() != 1 or (table.noise <= 0.).any()
            or not np.isfinite(table[["flux", "standardized", "noise"]]).all().all()):
        raise ValueError("Invalid or mismatched position controls.")
    np.testing.assert_allclose(table.scale/table.noise, table.standardized, atol=1.e-10)
    test = table.pivot(index=["latitude", "longitude"], columns="method", values="standardized")
    # A positive normalization rescales both the estimate and the noise.
    np.testing.assert_allclose(test.limited, test.pointing, atol=1.e-10)
    summary = table.groupby("method").agg(
        positions=("flux", "size"), rms=("flux", lambda v: np.sqrt((v**2).mean())),
        largest=("flux", lambda v: v.abs().max()), outside=("standardized", lambda v: (v.abs()>1.96).sum()))
    summary.to_csv(out/"controls_summary.csv")
    table.to_csv(out/"controls.csv", index=False)


def compare_fields(root, out):
    fields, response = [], []
    for name, directory, reference, targets in [
            ("five", "joint", "field_baseline", FIELDS),
            ("pair", "pair", "pair_baseline", ("Crab", "4C71p07"))]:
        rows = []
        for method in METHODS:
            path = root/reference/"joint_field.csv" if method == "frozen" else root/directory/f"{method}_joint_field.csv"
            rows.append(pd.read_csv(path).assign(method=method, field=name))
        combined = pd.concat(rows, ignore_index=True)
        check_keys(combined, ["name", "method"], [(n, m) for n in targets for m in METHODS])
        if combined.events.nunique() != 1 or not np.isfinite(combined.joint).all():
            raise ValueError("The simultaneous fits must use the same events.")
        combined["absolute_error"] = (combined.joint-1.).abs()
        fields.append(combined)
        matrices = pd.concat([pd.read_csv(root/d/"cross_response.csv") for d in (reference, directory)])
        check_keys(matrices, ["target", "component", "method"],
                   [(i, j, m) for i in targets for j in targets for m in METHODS])
        response.append(matrices.assign(field=name))
    all_fits = pd.concat(fields, ignore_index=True)
    all_fits.to_csv(out/"fields.csv", index=False)
    all_fits.groupby(["field", "method"]).absolute_error.agg(["mean", "median", "max"]).to_csv(
        out/"field_errors.csv")
    pd.concat(response, ignore_index=True).to_csv(out/"cross_response.csv", index=False)


def compare_maps(transfer, root, out):
    extra = collect(root/"map_validation", "heldout_*.csv")
    data = pd.concat([pd.read_csv(transfer/"review"/"map_runs.csv"), extra], ignore_index=True)
    check_keys(data, ["name", "seed", "method"],
               [(n, s, m) for n in (*FIELDS, *EXTRA) for s in range(2402, 2405) for m in ("pooled", "separate")])
    if ((data.groupby(["name", "seed"])[["scale", "observed"]].nunique() != 1).any().any()
            or data.unsupported.sum() or not np.isfinite(data.deviance).all()):
        raise ValueError("Check predictive support, training estimates and held-out counts.")
    results = data.pivot(index=["name", "seed"], columns="method", values="deviance")
    results["improvement"] = 1.-results.pooled/results.separate
    data.to_csv(out/"map_runs.csv", index=False)
    results.to_csv(out/"map_scores.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("transfer", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    compare_controls(args.root, args.output)
    compare_maps(args.transfer, args.root, args.output)
    make_spectra(args.transfer, args.root, args.output)
    compare_fields(args.root, args.output)


if __name__ == "__main__":
    main()
