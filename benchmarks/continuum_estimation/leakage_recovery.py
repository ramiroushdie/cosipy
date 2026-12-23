"""Refill after accounting for source counts outside the response mask."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import brentq

from masked_patterns import complete_patterns


def solve_leakage(counts, template, mask, rank=4):
    """Match the fitted and subtracted amplitudes using a nonnegative root.

    Each trial removes only predicted source counts from the visible donors.
    The original counts enter the likelihood. The simulated background never
    enters a trial. The output is conditional on the supplied source shape.
    """
    from compare_tutorial_fits import fit_template_amplitudes

    if (counts.shape != template.shape or counts.shape != mask.shape or mask.dtype != bool
            or not mask.any() or mask.all() or not template[mask].any()):
        raise ValueError("Expected matching counts, source and a nontrivial Boolean mask.")
    if not np.isfinite(template).all() or (template < 0).any():
        raise ValueError("Expected a finite nonnegative template.")
    if not np.isfinite(counts).all() or (counts < 0).any() or not counts.any():
        raise ValueError("Expected finite nonnegative counts with a positive total.")
    evaluations = 0

    def residual(scale):
        nonlocal evaluations
        evaluations += 1
        donors = np.maximum(counts - scale * template, 0.)
        background = complete_patterns(donors, mask, rank)
        (recovered, _), _ = fit_template_amplitudes(counts, template, background)
        return recovered - scale

    initial = residual(0.)
    if initial < 1e-8:
        return 0., initial, evaluations
    # A source alone cannot account for more than the total observed counts.
    limit = counts.sum() / template.sum()
    high = min(max(initial * 2, 0.1), limit)
    values = {0.: initial}
    while True:
        values[high] = residual(high)
        if values[high] <= 0:
            break
        if high >= limit:
            raise RuntimeError("No source/background fixed point in the physical range.")
        high = min(high * 2, limit)

    def cached(scale):
        if scale in values:
            return values[scale]
        return residual(scale)

    scale = brentq(cached, 0., high, xtol=1e-5, maxiter=25)
    return scale, initial, evaluations


def main():
    from check_injections import paired_counts
    from cosipy.background_estimation import ContinuumEstimationInterp
    from prepare_recovery import write_rows
    from stress_recovery import LEVELS, load_case, response_mask

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--case", choices=["dc3", "dc4", "alternate"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--fraction", type=float, default=0.4)
    args = parser.parse_args()
    truth, source, _ = load_case(args.directory, args.output, args.case)
    inputs = json.loads((args.directory / "inputs.json").read_text())["inputs"]
    mask_source = source
    if args.case != "alternate":
        _, mask_source = ContinuumEstimationInterp.load_projected_psr(inputs["psr"]["path"])
    mask = response_mask(mask_source, args.fraction)
    rows = []
    path = args.output / f"leakage_{args.case}_{args.fraction}_{args.seed}.csv"
    for level, counts in paired_counts(truth, source, args.seed, levels=LEVELS):
        start = perf_counter()
        scale, initial, calls = solve_leakage(counts, source, mask)
        rows.append(dict(case=args.case, seed=args.seed, containment=args.fraction, injected=level,
                         uncorrected=initial, recovered=scale, evaluations=calls, seconds=perf_counter()-start))
        print(rows[-1], flush=True)
        write_rows(path, rows)


if __name__ == "__main__":
    main()
