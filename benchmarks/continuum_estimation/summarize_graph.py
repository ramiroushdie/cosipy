"""Check the two-by-two graph comparison and collect paired scores."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from pool_detector import VARIANTS
from summarize_motion import FIELDS, check_keys, collect
from summarize_pointing import EXTRA


SOURCES = (*FIELDS, *EXTRA)
SEEDS = (2410, 2411, 2412)


def paired_scores(table):
    keys = ["name", "seed"]
    expected = [(n, s, v) for n in SOURCES for s in SEEDS for v in VARIANTS]
    check_keys(table, [*keys, "variant"], expected)
    if (not np.isfinite(table.select_dtypes(include="number")).all().all()
            or (table.unsupported != 0).any() or (table.first_bin != 3).any()
            or (table.fraction != .8).any() or (table.deviance <= 0.).any()
            or (table.groupby(keys)[["scale", "observed", "empty_planes"]].nunique() != 1).any().any()):
        raise ValueError("Inconsistent source fit or test data.")
    rates = table.pivot(index=keys, columns="variant", values="expected")
    for key in VARIANTS[1:]:
        np.testing.assert_allclose(rates[key], rates.pooled, rtol=1.e-12)
    values = table.pivot(index=keys, columns="variant", values="deviance")
    for name, variant, reference in [
            ("wider_only", "wider", "pooled"), ("graph_only", "graph", "pooled"),
            ("both_vs_pooled", "both", "pooled"), ("graph_after_wider", "both", "wider"),
            ("wider_after_graph", "both", "graph")]:
        values[name] = 1.-values[variant]/values[reference]
    return values.reset_index()


def projected_errors(data):
    keys = ["name", "variant"]
    check_keys(data, [*keys, "energy"], [(n, v, e) for n in SOURCES for v in VARIANTS
                                          for e in range(3, 19)])
    if not np.isfinite(data.select_dtypes(include="number")).all().all():
        raise ValueError("Nonfinite projection or count.")
    group = data.groupby(keys)
    result = group[["estimate", "simulated", "projection", "l1", "null_term",
                    "source_term", "residual"]].sum()
    result["unit"] = group.unit.first()
    result["scale"] = group.scale.first()
    result["count_error"] = result.estimate-result.simulated
    result["projection_flux"] = result.projection*result.unit
    result["absolute_projection"] = result.projection.abs()
    result["l1_fraction"] = result.l1/result.simulated
    np.testing.assert_allclose(result.source_term+result.null_term, result.scale, atol=1.e-9)
    np.testing.assert_allclose(result.source_term-result.projection, result.residual, atol=1.e-9)
    return result.reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    runs = collect(args.root/"splits", "*.csv")
    scores = paired_scores(runs)
    projections = collect(args.root/"diagnostics", "*.csv")
    errors = projected_errors(projections)
    runs.to_csv(args.output/"runs.csv", index=False)
    scores.to_csv(args.output/"paired.csv", index=False)
    errors.to_csv(args.output/"errors.csv", index=False)
    projections.to_csv(args.output/"energy.csv", index=False)
    for key in scores.columns[-5:]:
        print(key, (scores[key] > 0).sum(), "wins", (100*scores[key]).agg(["min", "median", "max"]).to_list())
    print(runs.groupby("variant")[["margins_s", "prediction_and_score_s",
                                   "pointing_weight", "direction_weight"]].median())
    print(errors.groupby("variant")[["absolute_projection", "l1_fraction"]].median())
    print(errors.pivot(index="name", columns="variant", values="projection"))


if __name__ == "__main__":
    main()
