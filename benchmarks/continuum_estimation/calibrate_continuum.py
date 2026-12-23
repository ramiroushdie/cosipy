"""Check amplitude recovery and penalized likelihood gaps on separate Crab maps."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from check_injections import paired_counts
from compare_tutorial_fits import fit_template_amplitudes
from joint_recovery import fit_joint
from prepare_recovery import write_rows


LEVELS = (0., 0.03, 0.1, 0.3, 1.)
MODELS = {"dipole": (8, 1), "rank8": (8, 0), "rank12": (12, 0)}


def inputs(directory, output, case):
    data = np.load(directory / "data.npz")
    source = data["band"]
    if case in ("dc3", "folded"):
        mean = np.load(directory / "reference.npy")
        injected = source if case == "folded" else data["counts"] - mean
    else:
        mean = np.load(output / f"{case}.npz")["tutorial"].astype(float)
        injected = np.load(output / "Crab_DC4.npz")["tutorial"].astype(float)
    if injected.shape != mean.shape or mean.shape != source.shape:
        raise ValueError("The response and both maps must use the same grid.")
    return mean, injected, source


def profile(counts, source, model, target):
    """Fit first, then evaluate the reference point with all nuisance terms free."""
    rank, degree = MODELS[model]
    fit = fit_joint(counts, source, rank, sky_degree=degree)
    gap = None
    if target is not None:
        gap = 0.
        if fit["scale"] != target:
            fixed = fit_joint(counts, source, rank, sky_degree=degree, fixed_scale=target)
            gap = 2 * (fixed["objective"] - fit["objective"])
            if gap < -0.01:
                raise RuntimeError(f"Constrained fit improved by {-gap / 2}.")
            gap = max(0., gap)
    return fit["scale"], gap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--case", choices=["dc3", "folded", "exclusive", "full"], required=True)
    parser.add_argument("--model", choices=MODELS, default="dipole")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    mean, injected, source = inputs(args.directory, args.output, args.case)
    path = args.output / f"trial_{args.case}_{args.model}_{args.seed}.csv"
    rows = []
    for level, counts in paired_counts(mean, injected, args.seed, levels=LEVELS):
        # Use the expected Band fit as the target when the injected shape differs.
        target = 0.
        if level:
            target = fit_template_amplitudes(mean + level * injected, source, mean)[0][0]
        start = perf_counter()
        recovered, gap = profile(counts, source, args.model, target if args.profile else None)
        elapsed = perf_counter() - start
        rows.append(dict(case=args.case, model=args.model, seed=args.seed, fraction=level,
                         target=target, recovered=recovered, error=recovered-target,
                         gap=gap, seconds=elapsed))
        write_rows(path, rows)
        print(rows[-1], flush=True)


if __name__ == "__main__":
    main()
