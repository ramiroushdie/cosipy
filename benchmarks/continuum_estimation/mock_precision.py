"""Measure paired predictive gains and their test-count variance at fixed training fits."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from mock_map import KEYS, combine_templates
from mock_project import METHODS
from mock_variable import VARIABLE
from motion_fit import background_planes
from pool_detector import build_margins, pooled_planes
from prepare_recovery import write_rows
from validate_motion import heldout_rates


def gain(counts, first, second):
    """Return deviance of first minus second and a Poisson variance estimate.

    Conditional on the two trained models, only the log rate ratio multiplies
    a random count. Use observed counts for the plug-in variance.
    """
    if (counts.shape != first.shape or counts.shape != second.shape or np.min(counts) < 0
            or np.min(first) <= 0. or np.min(second) <= 0.
            or not all(np.isfinite(x).all() for x in (counts, first, second))):
        raise ValueError("Use nonnegative counts and matched positive predictions.")
    delta = 2.*np.log(second/first)
    shift = 2.*(first-second).sum() + (counts*delta).sum()
    variance = (counts*delta**2).sum()
    return float(shift), float(variance)


def trained_model(basis, data, info, folder, method, count):
    keys = KEYS if count == 9 else (*KEYS, VARIABLE)
    solution = np.load(folder/"fits"/f"{method}_{count}_free.npz")
    fraction = float(solution["fraction"])
    np.testing.assert_array_equal(solution["names"], keys)
    if fraction != .8:
        raise ValueError("Expected the 80 percent training observation.")
    sources = [np.load(basis/f"{name}.npy", mmap_mode="r") for name in keys]
    signal = combine_templates(sources, solution["positive"])
    variants = ("both",) if count == 9 else ("separate", "pooled", "wider", "both")
    results = {}
    for variant in variants:
        if variant == "separate":
            planes = background_planes(data, signal, info["seconds"], 1., degree=2,
                                       strength=30000., pseudocount=.5)
        else:
            planes = pooled_planes(build_margins(data, signal, info, 1., variant))
        results[f"{count}_{variant}"] = heldout_rates(planes, signal, 1., fraction, info["seconds"])
    return results


def compare(initial, train, split, joint, method):
    info = dict(np.load(train/"targets"/"Crab"/"pointing.npz"), nside=8)
    data = np.load(train/"counts.npy", mmap_mode="r")
    generators = {}
    reference = {}
    for count, directory in ((9, split), (10, joint)):
        generators.update(trained_model(initial/"maps", data, info, directory, method, count))
        for row in pd.read_csv(directory/f"{method}_heldout.csv").itertuples():
            reference[f"{count}_{row.variant}"] = row.deviance
    pairs = [("9_both", "10_both"), ("10_separate", "10_pooled"),
             ("10_pooled", "10_both"), ("10_wider", "10_both"),
             ("10_separate", "10_both")]
    test = np.load(train.parent/(train.name+"_heldout")/"counts.npy", mmap_mode="r")
    rows = []
    for e in range(data.shape[1]):
        estimates = {name: next(gen)[1] for name, gen in generators.items()}
        if e < 3:
            continue
        for first, second in pairs:
            shift, variance = gain(test[:, e], estimates[first], estimates[second])
            rows.append(dict(method=method, energy=e, first=first, second=second, delta=shift,
                             variance=variance, observed=test[:, e].sum()))
    grouped = pd.DataFrame(rows).groupby(["method", "first", "second"])[
        ["delta", "variance", "observed"]].sum().reset_index()
    grouped["conditional_sd"] = np.sqrt(grouped.variance)
    grouped["relative"] = grouped.delta/grouped["first"].map(reference)
    expected = grouped["first"].map(reference)-grouped["second"].map(reference)
    np.testing.assert_allclose(grouped.delta, expected, atol=1.e-5, rtol=1.e-8)
    write_rows(joint/f"{method}_precision_energy.csv", rows)
    grouped.to_csv(joint/f"{method}_precision.csv", index=False)
    print(grouped.round(6).to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("initial", "train", "split", "joint"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--method", choices=METHODS, required=True)
    args = parser.parse_args()
    compare(args.initial, args.train, args.split, args.joint, args.method)


if __name__ == "__main__":
    main()
