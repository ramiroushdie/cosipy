"""Check total-count prediction and recovery of independent Band injections."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from joint_recovery import fit_joint, poisson_gap
from prepare_recovery import write_rows


def paired_counts(background, template, seed, levels=(0., 0.3, 1.)):
    """Use the same background draw for a seed across methods and injections."""
    streams = np.random.SeedSequence(seed).spawn(len(levels) + 1)
    null = np.random.default_rng(streams[0]).poisson(background)
    for level, stream in zip(levels, streams[1:]):
        yield level, null + np.random.default_rng(stream).poisson(level * template)


def run_trial(background, template, rank, seed):
    rows = []
    null_background = None
    for level, counts in paired_counts(background, template, seed):
        start = perf_counter()
        row = dict(seed=seed, rank=rank, injected=level, recovered=None, absorbed=None,
                   delta_stat=None, covered=None, failure="")
        try:
            fit = fit_joint(counts, template, rank)
            row["recovered"] = fit["scale"]
            if level == 0:
                null_background = fit["background"]
            elif null_background is not None:
                # Project the paired background change onto the injected counts.
                signal = level * template
                weights = signal / np.maximum(null_background + signal, 1)
                change = fit["background"] - null_background
                row["absorbed"] = np.sum(weights * change) / np.sum(weights * signal)
            # At the nonnegative boundary the optimum is already the null fit.
            # Reoptimizing the same point can introduce a spurious likelihood gap.
            delta = 0.
            if fit["scale"] != level:
                constrained = fit_joint(counts, template, rank, fixed_scale=level)
                delta = 2 * (constrained["objective"] - fit["objective"])
                if delta < 0:
                    raise RuntimeError("Constrained solution improved the free fit.")
            row.update(delta_stat=delta, covered=int(delta <= 1))
        except RuntimeError as error:
            row["failure"] = str(error)
        row["runtime_s"] = perf_counter() - start
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[104, 105, 106])
    parser.add_argument("--matched", action="store_true",
                        help="Generate counts from this rank's fitted background for a closure test.")
    args = parser.parse_args()
    data = np.load(args.directory / "data.npz")
    counts, template = data["counts"], data["band"]
    if not np.array_equal(counts, counts.astype(int)):
        raise ValueError("Thinning needs integer event counts.")
    training = np.random.default_rng(731).binomial(counts.astype(int), 0.8)
    fit = fit_joint(training, 0.8 * template, args.rank)
    prediction = 0.25 * (fit["background"] + fit["scale"] * 0.8 * template)
    validation = 2 * poisson_gap(counts - training, prediction)
    print("Validation deviance", args.rank, validation, flush=True)

    if args.matched:
        background = np.load(args.directory / f"joint_{args.rank}.npy")
        prefix = "matched"
    else:
        background = np.load(args.directory / "reference.npy")
        prefix = "injections"
    rows = []
    for seed in args.seeds:
        for row in run_trial(background, template, args.rank, seed):
            row["validation_deviance"] = validation
            row["flux_300_1000_keV"] = None if row["recovered"] is None else row["recovered"] * float(data["flux"])
            rows.append(row)
            print(row, flush=True)
        write_rows(args.directory / f"{prefix}_{args.rank}.csv", rows)


if __name__ == "__main__":
    main()
