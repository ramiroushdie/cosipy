"""Preserve both fitted margins after applying the common detector pattern."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from check_graph import project
from pool_detector import build_margins, pooled_planes, shared_pattern
from prepare_recovery import write_rows
from score_motion import load_grouped
from validate_motion import heldout_deviance, thin


def balance(rows, columns, pattern, tolerance=1.e-10, iterations=80):
    """Scale a positive base measure to two probability margins plane by plane."""
    if (rows.ndim != 2 or columns.ndim != 2 or len(rows) != len(columns)
            or pattern.shape != (rows.shape[1], columns.shape[1])
            or not all(np.isfinite(a).all() for a in (pattern, rows, columns))
            or pattern.min() <= 0. or rows.min() < 0. or columns.min() < 0.
            or not np.allclose(rows.sum(axis=1), 1., rtol=0., atol=1.e-9)
            or not np.allclose(columns.sum(axis=1), 1., rtol=0., atol=1.e-9)
            or tolerance <= 0. or iterations < 1):
        raise ValueError("Use normalized margins and a positive common modulation.")
    right = columns
    for step in range(iterations):
        left = rows / (right @ pattern.T)
        implied = left @ pattern
        error = np.max(np.abs(right*implied-columns).sum(axis=1))
        if not step:
            before = error
        if error < tolerance:
            return left, right, dict(updates=step, before=before, after=error)
        right = columns/implied
    raise ValueError("Iterative proportional fitting did not converge.")


def balanced_planes(margins, diagnostics, degree=2, strength=30000.):
    """Yield one energy block at a time and keep both margin errors."""
    pattern = shared_pattern(margins, degree, strength)
    for e, direction in enumerate(margins["direction"]):
        pointing = margins["pointing"][e]
        left, right, info = balance(pointing, direction, pattern)
        diagnostics.append(info)
        mass = margins["totals"][e]
        yield (mass[:, None]*left).T[:, :, None] * pattern[:, None, :] * right[None, :, :]


def compare(counts, signal, test, metadata, scale, fraction, reference):
    start = perf_counter()
    margins = build_margins(counts, signal, metadata, scale, "both")
    prep = perf_counter()-start
    data = []
    rows = {}
    for label, predicted in (("standard", pooled_planes(margins)), ("balanced", balanced_planes(margins, data))):
        started = perf_counter()
        score = heldout_deviance(predicted, test, signal, scale, fraction, 3, metadata["seconds"])
        rows[label] = score["deviance"]
        rows[label+"_s"] = perf_counter()-started
        if label == "standard":
            np.testing.assert_allclose(rows[label], reference, rtol=1.e-9)
            check = score
        else:
            np.testing.assert_allclose(score["expected"], check["expected"], rtol=1.e-10)
            np.testing.assert_equal(score["observed"], check["observed"])
    return dict(scale=scale, prep_s=prep, **rows, drop=1.-rows["balanced"]/rows["standard"],
                **{name: max(d[name] for d in data) for name in data[0]})


def split_case(directory, graph, seed):
    info, background, signal, unit = load_grouped(directory)
    previous = pd.read_csv(graph/"splits"/f"{directory.name}_{seed}.csv")
    base, = previous[previous.variant == "both"].itertuples()
    train, test = thin(background+signal, base.fraction, seed)
    del background, signal
    return compare(train, base.fraction*unit, test, info, base.scale, base.fraction, base.deviance)


def full_case(directory, weights, graph):
    info, background, signal, unit = load_grouped(directory)
    counts = background+signal
    contrast = np.load(weights/f"{directory.name}_1.npy", mmap_mode="r")
    scale = project(contrast, counts)
    margins = build_margins(counts, unit, info, scale, "both")
    values = {}
    for label, generator in (("standard", pooled_planes(margins)), ("balanced", balanced_planes(margins, []))):
        values[label] = sum(project(contrast[:, e], plane-background[:, e])
                            for e, plane in enumerate(generator) if e >= 3)
    old = pd.read_csv(graph/"diagnostics"/f"{directory.name}.csv")
    np.testing.assert_allclose(values["standard"], old[old.variant == "both"].projection.sum(), atol=1.e-8)
    return values

def mock_case(initial, train, joint, method):
    from mock_map import KEYS, combine_templates
    from mock_variable import VARIABLE

    info = dict(np.load(train/"targets"/"Crab"/"pointing.npz"), nside=8)
    train_counts = np.load(train/"counts.npy", mmap_mode="r")
    test = np.load(train.parent/(train.name+"_heldout")/"counts.npy", mmap_mode="r")
    settings = np.load(joint/"fits"/f"{method}_10_free.npz")
    keys = (*KEYS, VARIABLE)
    np.testing.assert_array_equal(settings["names"], keys)
    fraction = float(settings["fraction"])
    files = [np.load(initial/"maps"/f"{key}.npy", mmap_mode="r") for key in keys]
    signal = combine_templates(files, settings["positive"])
    del files
    prior = pd.read_csv(joint/f"{method}_heldout.csv")
    previous, = prior[prior.variant == "both"].deviance
    return compare(train_counts, signal, test, info, 1., fraction, previous)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--field", nargs=3, type=Path, metavar=("DIRECTORY", "WEIGHTS", "GRAPH"))
    group.add_argument("--mock", nargs=3, type=Path, metavar=("CACHE", "TRAIN", "JOINT"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.field:
        directory, weights, graph = args.field
        name = directory.name
        for seed in (2410, 2411, 2412):
            row = dict(name=name, seed=seed, **split_case(directory, graph, seed))
            write_rows(args.output/f"{name}_{seed}.csv", [row])
            print(row, flush=True)
        full = dict(name=name, **full_case(directory, weights, graph))
        write_rows(args.output/f"{name}_truth.csv", [full])
        print(full, flush=True)
    else:
        for method in ("frozen", "limited", "pointing"):
            row = dict(name=method, seed=2420, **mock_case(*args.mock, method))
            write_rows(args.output/f"{method}_2420.csv", [row])
            print(row, flush=True)


if __name__ == "__main__":
    main()
