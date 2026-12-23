"""Compare fixed-source subtraction with a nonnegative allocation of detector counts."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from mock_map import KEYS, combine_templates
from mock_project import METHODS
from mock_variable import VARIABLE
from motion_fit import motion_score
from pool_detector import build_margins, pooled_planes
from prepare_recovery import write_rows
from score_motion import load_grouped
from validate_motion import heldout_deviance, thin


def allocation(data, base, signal, totals):
    """Apportion observations by component probability and preserve plane mass.

    All three arrays use pointing, scatter angle and detector direction.
    Empty or over-subtracted planes stay at their original background total.
    """
    if (data.ndim != 3 or base.shape != data.shape or signal.shape != data.shape
            or totals.shape != (data.shape[1],)
            or any(a.min() < 0 or not np.isfinite(a).all() for a in (data, base, signal, totals))):
        raise ValueError("Need nonnegative, finite count planes and residual totals.")
    expected = base+signal
    # If both predicted intensities vanish, there is no source support.
    fraction = np.divide(base, expected, out=np.ones_like(base, dtype=float), where=expected > 0.)
    assigned = data*fraction
    mass = assigned.sum(axis=(0, 2))
    if np.any((totals > 0) & (mass == 0)):
        raise ValueError("Background probability vanished over a populated plane.")
    norm = np.divide(totals, mass, out=np.zeros_like(totals, dtype=float), where=mass > 0)
    return assigned*norm[None, :, None]


def refine(counts, signal, info, current, variant="both"):
    """Update a map using only its training events and fixed physical source."""
    assigned = np.empty(counts.shape, dtype=float)
    for e, base in enumerate(pooled_planes(current)):
        assigned[:, e] = allocation(counts[:, e], base, signal[:, e], current["totals"][e])
    zero = np.broadcast_to(0., counts.shape)
    result = build_margins(assigned, zero, info, 0., variant)
    np.testing.assert_allclose(result["totals"], current["totals"], rtol=1.e-10, atol=1.e-8)
    return result


def compare(counts, signal, info, testing, fraction, name, seed, variant="both"):
    """Keep the training source model, test events and prediction support fixed."""
    rows = []
    start = perf_counter()
    inputs = build_margins(counts, signal, info, 1., variant)
    elapsed = perf_counter()-start
    for step in range(4):
        if step:
            start = perf_counter()
            inputs = refine(counts, signal, info, inputs, variant)
            elapsed += perf_counter()-start
        if step == 2:
            continue
        metrics = heldout_deviance(pooled_planes(inputs), testing, signal, 1., fraction, 3,
                                   info["seconds"])
        row = dict(name=name, variant=variant, seed=seed, step=step,
                   fit_s=elapsed, **metrics)
        rows.append(row)
        print(name, seed, step, metrics["deviance"], elapsed, flush=True)
    for row in rows:
        row["improvement"] = 1.-row["deviance"]/rows[0]["deviance"]
    return rows


def mock(initial, train, split, joint, method):
    settings = json.loads((split/"split.json").read_text())
    fraction = settings["fraction"]
    info = dict(np.load(train/"targets"/"Crab"/"pointing.npz"), nside=8)
    counts = np.load(train/"counts.npy", mmap_mode="r")
    solution = np.load(joint/"fits"/f"{method}_10_free.npz")
    keys = [*KEYS, VARIABLE]
    np.testing.assert_array_equal(solution["names"], keys)
    np.testing.assert_equal(float(solution["fraction"]), fraction)
    templates = [np.load(initial/"maps"/f"{key}.npy", mmap_mode="r") for key in keys]
    signal = combine_templates(templates, solution["positive"])
    del templates
    testing = np.load(train.parent/(train.name+"_heldout")/"counts.npy", mmap_mode="r")
    return compare(counts, signal, info, testing, fraction, method, settings["seed"])


def crab(directory, seed):
    info, base, events, response = load_grouped(directory)
    counts, testing = thin(base+events, .8, seed)
    unit = .8*response
    scale = motion_score(counts, unit, info["seconds"], degree=(6, 8), start=3)["scale"]
    signal = unit.astype(float)*max(0., scale)
    del unit
    return compare(counts, signal, info, testing, .8, "Crab", seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--crab", type=Path)
    parser.add_argument("--seed", type=int, choices=[2410, 2411, 2412])
    parser.add_argument("--mock", type=Path, nargs=4, metavar=("BASIS", "TRAIN", "SPLIT", "FIT"))
    parser.add_argument("--method", choices=METHODS)
    args = parser.parse_args()
    if args.crab and args.seed and not args.mock:
        rows = crab(args.crab, args.seed)
    elif args.mock and args.method and not args.crab:
        rows = mock(*args.mock, args.method)
    else:
        parser.error("Supply --crab with --seed or --mock with --method.")
    args.output.mkdir(parents=True, exist_ok=True)
    write_rows(args.output/f"{rows[0]['name']}_{rows[0]['seed']}.csv", rows)


if __name__ == "__main__":
    main()
