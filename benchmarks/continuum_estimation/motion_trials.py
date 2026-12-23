"""Refit paired Poisson draws of the DC4 fields with fixed pointing and source settings."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from mode_filter import sky_basis
from motion_fit import combine_scores, plane_scores
from prepare_recovery import write_rows
from score_motion import levels, load_grouped


def draws(background, source, template, fractions, seed, energy, field, folded=True):
    """Reuse the same Poisson background at each level. Give each signal its own stream."""
    case = np.random.SeedSequence([seed, field, energy])
    noise, events, response = case.spawn(3)
    null = np.random.default_rng(noise).poisson(background)
    yield "null", 0., null
    for name, sequence, mean in [("events", events, source), ("folded", response, template)]:
        if name == "folded" and not folded:
            continue
        for level, stream in zip(fractions, sequence.spawn(len(fractions))):
            signal = np.random.default_rng(stream).poisson(level * mean)
            yield name, level, null + signal


def trial(background, source, template, seconds, fractions, seed, field, first, degrees, folded, window=False):
    """Hold only one measured energy in memory while recomputing all margins."""
    live = seconds[None, :, None] / seconds.sum()
    sizes = (np.asarray(degrees) + 1)**2
    basis = sky_basis(template.shape[-1], max(degrees))
    coefficients = {}
    for e in range(first, template.shape[1]):
        signal = template[:, e].transpose(1, 0, 2).astype(float)
        streams = draws(background[:, e], source[:, e], template[:, e], fractions, seed, e, field, folded)
        for method, level, observed in streams:
            block, weights = plane_scores(observed.transpose(1, 0, 2).astype(float), signal, live, basis, sizes, window=window)
            coefficients.setdefault((method, level), []).append(block)
            del weights
    results = {}
    for key, blocks in coefficients.items():
        combined = np.zeros((len(blocks)+first, *blocks[0].shape))
        combined[first:] = np.stack(blocks)
        results[key] = combine_scores(combined)[0]
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--degree", type=int, nargs="+", default=[6, 8])
    parser.add_argument("--first", type=int, default=3)
    parser.add_argument("--events-only", action="store_true")
    parser.add_argument("--window", action="store_true")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error("Expected distinct nonnegative seeds.")
    name = args.directory.name
    field = ["Crab", "CenA", "cygX3", "NGC_4151", "NGC_1068"].index(name)
    metadata, background, source, template = load_grouped(args.directory)
    if not 0 <= args.first < template.shape[1]:
        parser.error("Measured energy index out of range.")
    args.output.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        start = perf_counter()
        results = trial(background, source, template, metadata["seconds"], levels(name)[1:],
                        seed, field, args.first, args.degree, not args.events_only, args.window)
        elapsed = perf_counter()-start
        null = results["null", 0.]["scale"]
        rows = []
        for (method, level), result in results.items():
            scale = result["scale"]
            rows.append(dict(name=name, seed=seed, method=method, injected=level,
                             degree=("-" if args.window else "+").join(map(str, args.degree)), first_bin=args.first,
                             scale=scale, noise=result["noise"], bias=scale-level,
                             gain=(scale-null)/level if level else None,
                             flux=float(metadata["flux"])*scale, seconds_per_seed=elapsed))
        write_rows(args.output / f"draw_{name}_{seed}.csv", rows)
        print(name, seed, "seconds", elapsed, flush=True)


if __name__ == "__main__":
    main()
