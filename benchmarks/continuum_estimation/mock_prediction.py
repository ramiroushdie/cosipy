"""Predict held-out mock counts after a complete training-only fit."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from detector_groups import fold_groups, group_counts
from mock_map import KEYS, combine_templates
from mock_project import METHODS
from mock_variable import VARIABLE
from motion_fit import background_planes
from pool_detector import VARIANTS, build_margins, pooled_planes
from prepare_recovery import write_rows
from validate_motion import heldout_deviance


def prepare_split(initial, cache, output):
    """Compare summed bins only after saving the disjoint training and test counts."""
    split = json.loads((output/"split.json").read_text())
    info = dict(np.load(cache/"targets"/"Crab"/"pointing.npz"))
    validation = cache.parent/(cache.name+"_heldout")
    grid = np.load(cache/"rates"/"pointing.npz")
    shape = (len(grid["energy"])-1, len(grid["phi"])-1, 12*int(grid["nside"])**2)
    for name, folder in [("testing", validation), ("training", cache)]:
        events = np.load(folder/"events.npy", mmap_mode="r")
        data, excluded = group_counts(events, info["groups"], shape)
        if excluded != split[name]["excluded"]:
            raise ValueError("The split changed the live-event count.")
        np.testing.assert_array_equal(data.sum(axis=(0, 2, 3)), split[name]["energy_counts"])
        np.save(folder/"counts.npy", data)
        del data, events
    original = np.load(initial/"maps"/"axes.npz")
    for key in ("keys", "seconds", "groups"):
        np.testing.assert_array_equal(info[key], original[key])
    full = np.load(initial/"maps"/"counts.npy", mmap_mode="r")
    test = np.load(validation/"counts.npy", mmap_mode="r")
    train = np.load(cache/"counts.npy", mmap_mode="r")
    for e in range(shape[0]):
        np.testing.assert_array_equal(full[:, e], train[:, e]+test[:, e])
    print("Exact reconstruction", full.shape, int(train.sum()), int(test.sum()), flush=True)


def fold_variable(initial, variable):
    """Fold the additional transient through the Crab pointing groups once."""
    basis = initial/"maps"
    groups = np.load(basis/"axes.npz")["groups"]
    np.testing.assert_array_equal(groups, np.load(variable/"targets"/"Crab"/"pointing.npz")["groups"])
    path = dict(np.load(variable/"rates"/f"{VARIABLE}_path.npz"))
    rates = np.load(variable/"rates"/f"{VARIABLE}.npy", mmap_mode="r")
    new = fold_groups(groups, path, rates)
    if np.min(new) < 0. or not np.isfinite(new).all():
        raise ValueError("Invalid time-dependent template.")
    np.save(basis/f"{VARIABLE}.npy", new)
    print("Full and selected MAXI counts", new.sum(dtype=float), new[:, 3:].sum(dtype=float))


def predict(initial, cache, output, method, additional=None):
    """Use response-only basis cubes. Load validation counts solely for scoring."""
    fraction = json.loads((output/"split.json").read_text())["fraction"]
    directory = cache/"targets"/"Crab"
    info = dict(np.load(directory/"pointing.npz"), nside=8)
    train = np.load(cache/"counts.npy", mmap_mode="r")
    keys = KEYS if additional is None else (*KEYS, VARIABLE)
    folder = output if additional is None else additional
    count = len(keys)-2
    solution = np.load(folder/"fits"/f"{method}_{count}_free.npz")
    np.testing.assert_array_equal(solution["names"], keys)
    np.testing.assert_equal(float(solution["fraction"]), fraction)
    # Only the folded physical unit responses are shared with the full fit.
    templates = [np.load(initial/"maps"/f"{key}.npy", mmap_mode="r") for key in keys]
    signal = combine_templates(templates, solution["positive"])
    del templates
    testing = cache.parent/(cache.name+"_heldout")/"counts.npy"
    rows = []
    for variant in ("separate", *VARIANTS):
        start = perf_counter()
        if variant == "separate":
            planes = background_planes(train, signal, info["seconds"], 1.,
                                       degree=2, strength=30000., pseudocount=.5)
        else:
            inputs = build_margins(train, signal, info, 1., variant)
            planes = pooled_planes(inputs)
        score = heldout_deviance(planes, np.load(testing, mmap_mode="r"), signal,
                                 1., fraction, 3, info["seconds"])
        result = dict(method=method, variant=variant, seconds=perf_counter()-start, **score)
        print(result, flush=True)
        rows.append(result)
    if (len({r["observed"] for r in rows}) != 1 or any(r["unsupported"] for r in rows)
            or not all(np.isfinite(r["deviance"]) for r in rows)):
        raise ValueError("Invalid or mismatched validation scores.")
    for row in rows:
        row["vs_pooled"] = 1.-row["deviance"]/rows[1]["deviance"]
        row["vs_separate"] = 1.-row["deviance"]/rows[0]["deviance"]
    write_rows(folder/f"{method}_heldout.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("initial", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stage", choices=["prepare", "variable", *METHODS], required=True)
    parser.add_argument("--additional", type=Path, help="Additional template cache for folding or fit folder for scoring")
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare_split(args.initial, args.cache, args.output)
    elif args.stage == "variable":
        if args.additional is None:
            parser.error("Supply the variable response cache.")
        fold_variable(args.initial, args.additional)
    else:
        predict(args.initial, args.cache, args.output, args.stage, args.additional)


if __name__ == "__main__":
    main()
