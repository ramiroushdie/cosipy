"""Check the balanced map against the original comparisons and full-data projections."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from balance_maps import balanced_planes
from check_graph import project
from mock_project import METHODS
from prepare_recovery import write_rows
from summarize_motion import check_keys


def mock_projections(cache, ten, output):
    contrast = np.load(cache/"targets"/"Crab"/"frozen.npy", mmap_mode="r")
    baseline = pd.read_csv(ten/"map_summary.csv")
    baseline = baseline[baseline.variant == "both"].set_index("method")
    rows = []
    for method in METHODS:
        label = f"variable_{method}_both"
        old = np.load(cache/"maps"/f"{label}.npy", mmap_mode="r")
        margins = dict(np.load(ten/f"{label}_margins.npz"))
        previous = baseline.loc[method, "projection"]
        change = 0.
        for e, new in enumerate(balanced_planes(margins, [])):
            np.testing.assert_allclose(new.sum(axis=(0, 2)), margins["totals"][e], atol=1.e-7)
            change += project(contrast[:, e], new-old[:, e])
        rows.append(dict(name=method, standard=previous, balanced=previous+change))
    write_rows(output/"mock_projection.csv", rows)


def review(graph, output):
    graph_rows = pd.read_csv(graph/"review"/"paired.csv")
    cases = output/"cases"
    scores = pd.concat([pd.read_csv(p) for p in sorted(cases.glob("*_24*.csv"))], ignore_index=True)
    expected = list(graph_rows[["name", "seed"]].itertuples(index=False, name=None))
    check_keys(scores, ["name", "seed"], expected + [(method, 2420) for method in METHODS])
    if (scores.after >= 1.e-10).any() or not np.isfinite(scores.drop(columns="name")).all().all():
        raise ValueError("Invalid balance or count score.")
    np.testing.assert_allclose(1.-scores.balanced/scores.standard, scores["drop"], atol=1.e-12)
    labels = sorted(cases.glob("*_truth.csv")) + [output/"mock_projection.csv"]
    projected = pd.concat([pd.read_csv(p) for p in labels], ignore_index=True)
    check_keys(projected, ["name"], [(name,) for name in sorted(set(scores.name))])
    projected["improved"] = projected.balanced.abs() < projected.standard.abs()
    scores.to_csv(output/"balanced_scores.csv", index=False)
    projected.to_csv(output/"balanced_projections.csv", index=False)
    for name, block in scores.groupby(scores.seed == 2420):
        print("Mock" if name else "Controlled", (block["drop"] > 0).sum(), len(block),
              "median %", 100.*block["drop"].median(), "min/max %",
              100.*block["drop"].min(), 100.*block["drop"].max(),
              "max error", block.before.max(), block.after.max(), "max updates", block.updates.max())
    print(projected.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["mock", "review"])
    for name in ("cache", "ten", "graph", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.stage == "mock":
        mock_projections(args.cache, args.ten, args.output)
    else:
        review(args.graph, args.output)


if __name__ == "__main__":
    main()
