"""Check source-shaped errors after the allocation steps on full observations."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from allocate_background import refine
from check_graph import project
from check_mock_map import subtract_events
from mock_attribution import locate
from mock_cygnus import EXTENDED
from mock_project import METHODS
from mock_variable import VARIABLE
from pool_detector import build_margins, pooled_planes
from prepare_recovery import write_rows
from score_motion import load_grouped
from summarize_motion import check_keys


def evaluate(data, signal, info, weights, target, label):
    """Apply the same Crab contrast at each update to the same count reference."""
    margins = build_margins(data, signal, info, 1., "both")
    output = []
    for step in range(4):
        if step:
            margins = refine(data, signal, info, margins)
        if step == 2:
            continue
        projection = residual = error = 0.
        for e, plane in enumerate(pooled_planes(margins)):
            difference = plane-target[:, e]
            projection += project(weights[:, e], difference)
            residual += difference.sum()
            error += np.abs(difference).sum()
        output.append(dict(name=label, step=step, projection=projection,
                           count_error=residual, absolute_error=error))
    np.testing.assert_allclose([r["count_error"] for r in output], output[0]["count_error"], atol=.01)
    return output


def crab(transfer):
    info, base, events, unit = load_grouped(transfer/"groups8"/"Crab")
    w = np.load(transfer/"frozen_weights"/"Crab_1.npy", mmap_mode="r")
    data = base+events
    signal = unit.astype(float)*max(0., project(w, data))
    return evaluate(data, signal, info, w, base, "Crab")


def mock(transfer, pointing, cache, method):
    maps = cache/"maps"
    info = dict(np.load(maps/"axes.npz"))
    data = np.load(maps/"counts.npy", mmap_mode="r")
    signal = np.load(maps/f"variable_{method}_source.npy", mmap_mode="r")
    w = np.load(cache/"targets"/"Crab"/"frozen.npy", mmap_mode="r")
    files = [locate(name, transfer, pointing, cache) for name in EXTENDED]
    path, = (cache/"extra").glob(f"{VARIABLE}_*.npy")
    files.append(np.load(path, mmap_mode="r"))
    target = subtract_events(data, files, info["groups"])
    return evaluate(data, signal, info, w, target, method)


def review(allocation, graph, joint):
    split = pd.concat([pd.read_csv(p) for p in sorted((allocation/"splits").glob("*.csv"))])
    checks = pd.concat([pd.read_csv(p) for p in sorted((allocation/"checks").glob("*.csv"))])
    expect = [(name, seed, step) for name in (*METHODS, "Crab")
              for seed in ([2410, 2411, 2412] if name == "Crab" else [2420])
              for step in (0, 1, 3)]
    check_keys(split, ["name", "seed", "step"], expect)
    check_keys(checks, ["name", "step"], [(n, s) for n in (*METHODS, "Crab") for s in (0, 1, 3)])
    graph_runs = pd.read_csv(graph/"review"/"paired.csv")
    for row in split[split.step == 0].itertuples():
        if row.name == "Crab":
            expected = graph_runs[(graph_runs.name == "Crab") & (graph_runs.seed == row.seed)].both
        else:
            prior = pd.read_csv(joint/f"{row.name}_heldout.csv")
            expected = prior[prior.variant == "both"].deviance
        np.testing.assert_allclose(row.deviance, expected, rtol=1.e-8)
    if (split.unsupported != 0).any() or not np.isfinite(split.deviance).all():
        raise ValueError("Held-out counts outside the model.")
    split.to_csv(allocation/"scores.csv", index=False)
    checks.to_csv(allocation/"projected.csv", index=False)
    print(split.pivot(index=["name", "seed"], columns="step", values="improvement")*100)
    print(checks.pivot(index="name", columns="step", values="projection")*100)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("transfer", "pointing", "cache", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--stage", choices=["Crab", *METHODS, "review"], required=True)
    parser.add_argument("--graph", type=Path)
    parser.add_argument("--joint", type=Path)
    args = parser.parse_args()
    if args.stage == "review":
        if not args.graph or not args.joint:
            parser.error("Supply the graph and split fit results for the review.")
        review(args.output, args.graph, args.joint)
        return
    rows = crab(args.transfer) if args.stage == "Crab" else mock(
        args.transfer, args.pointing, args.cache, args.stage)
    folder = args.output/"checks"
    folder.mkdir(parents=True, exist_ok=True)
    write_rows(folder/f"{args.stage}.csv", rows)
    print(rows, flush=True)


if __name__ == "__main__":
    main()
