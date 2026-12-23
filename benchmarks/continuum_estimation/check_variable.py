"""Check the time-dependent foreground in the fixed mock fits, including sign and energy."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from mock_attribution import decomposition, locate
from mock_covariance import sum_covariance
from mock_cygnus import EXTENDED
from mock_fit import observations
from mock_project import METHODS
from mock_variable import ALL, VARIABLE
from prepare_recovery import write_rows


def last_score(transfer, pointing, cache, results, variable, output, label):
    """Apply one new row of frozen weights to the same 71 simulation files."""
    target = variable/"targets"/VARIABLE
    groups = np.load(target/"pointing.npz")["groups"]
    weight = np.load(target/f"{label}.npy", mmap_mode="r")
    parts = np.load(results/f"{label}_components.npz")
    others = np.load(results/f"{label}_other.npz")
    np.testing.assert_array_equal(parts["sources"], EXTENDED)
    names = [*EXTENDED, *others["names"]]
    old = np.concatenate([parts["values"], others["values"]], axis=2)
    scores = []
    for name in names:
        if name in EXTENDED:
            events = locate(name, transfer, pointing, cache)
        else:
            events = np.load(cache/"extra"/f"{name}.npy", mmap_mode="r")
        _, score, _ = sum_covariance(events, [groups], [weight])
        scores.append(score)
    matrix = np.concatenate([old, np.stack(scores, axis=2)], axis=1)
    np.savez(output/f"{label}_catalog.npz", names=names, scores=matrix)


def evaluate(output):
    rows = []
    for method in METHODS:
        label = "frozen" if method == "frozen" else "limited"
        correct = np.load(output/f"{label}_catalog.npz")
        score, matrix, bands, covariance = observations(output, method, ALL)
        for model in ("fixed", "free"):
            keys = list(ALL)
            design = matrix
            if model == "free":
                keys = ["Crab_below", "Crab", "Crab_above", *ALL[1:]]
                design = np.concatenate([bands, matrix[:, :, 1:]], axis=2)
            total, part, background = decomposition(score, design, covariance, correct["scores"])
            reference = np.load(output/"fits"/f"{method}_10_{model}.npz")
            np.testing.assert_allclose(total, reference["scale"], atol=1.e-9)
            for idx, name in enumerate(keys):
                for component, value in zip([*correct["names"], "background"],
                                            np.r_[part[idx], background[idx]]):
                    rows.append(dict(method=method, model=model, name=name,
                                     component=component, value=value))
    write_rows(output/"catalog.csv", rows)


def compare_catalogs(initial, variable, output):
    """Keep input components, source lists and energy fits distinct."""
    tables = []
    for size, root in [(9, initial), (10, variable)]:
        table = pd.read_csv(root/"catalog.csv")
        table["component"] = table.component.str.split("_3months").str[0]
        table = table[["method", "model", "name", "component", "value"]]
        table["sources"] = size
        summary = pd.read_csv(root/"estimates.csv")
        keys = ["method", "model", "name"]
        scales = table.groupby(keys).value.sum()
        target = summary.set_index(keys).loc[scales.index]
        np.testing.assert_allclose(scales, target.scale, atol=1.e-8)
        tables.append(table)
    data = pd.concat(tables, ignore_index=True)
    by = ["sources", "method", "model", "name"]
    keep = ["Crab", VARIABLE, "cygX1_hard", "cygX3", "background"]
    data["component"] = data.component.where(data.component.isin(keep), "other")
    wide = data.pivot_table(index=by, columns="component", values="value", aggfunc="sum")
    wide["sum"] = wide.sum(axis=1)
    wide.to_csv(output/"parts.csv")
    print(wide.reset_index().query("name == 'cygX3' and model == 'fixed'").round(4).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("transfer", type=Path)
    parser.add_argument("pointing", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("variable", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stage", choices=["frozen", "limited", "combine"], required=True)
    args = parser.parse_args()
    if args.stage == "combine":
        evaluate(args.output)
        compare_catalogs(args.results, args.output, args.output)
    else:
        last_score(args.transfer, args.pointing, args.cache, args.results,
                   args.variable, args.output, args.stage)


if __name__ == "__main__":
    main()
