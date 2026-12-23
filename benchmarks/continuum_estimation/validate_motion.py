"""Choose detector-map smoothing by predicting held-out counts."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import xlogy

from motion_fit import background_planes, motion_score
from prepare_recovery import write_rows
from pool_detector import pooled_margins, pooled_planes
from score_motion import load_grouped


def thin(counts, fraction, seed):
    """Split the integer observations once. The two parts always sum to the data."""
    if (not 0. < fraction < 1. or not np.issubdtype(counts.dtype, np.integer)
            or np.min(counts) < 0):
        raise ValueError("Use nonnegative integer counts and a fraction in (0, 1).")
    rng = np.random.default_rng(seed)
    training = np.empty_like(counts)
    for e in range(counts.shape[1]):
        training[:, e] = rng.binomial(counts[:, e], fraction)
    return training, counts-training


def heldout_rates(prediction, response, scale, fraction, seconds, first=0):
    """Scale a training fit to test exposure. Spread a half-count over empty planes."""
    seconds = np.asarray(seconds, dtype=float)
    if (not 0. < fraction < 1. or seconds.shape != (response.shape[0],)
            or np.any(seconds < 0.) or not np.isfinite(seconds).all() or seconds.sum() <= 0.
            or not 0 <= first < response.shape[1]):
        raise ValueError("Invalid exposure or fit range.")
    prior = .5 * (seconds/seconds.sum())[:, None, None] / response.shape[-1]
    for energy, base in enumerate(prediction):
        if energy < first:
            continue
        absent = base.sum(axis=(0, 2), keepdims=True) == 0.
        rate = base + max(0., scale) * response[:, energy]
        if absent.any():
            rate += prior * absent
        rate *= (1.-fraction)/fraction
        yield energy, rate, int(absent.sum())


def heldout_deviance(prediction, testing, response, scale, fraction, first, seconds):
    """Predict held-out total counts at their exposure, including the fixed-shape source."""
    total = observed = model = unsupported = empty = 0.
    for energy, rate, missing in heldout_rates(prediction, response, scale, fraction, seconds, first):
        empty += missing
        data = testing[:, energy]
        unsupported += np.sum((rate == 0.) & (data > 0))
        model += rate.sum()
        observed += data.sum()
        if unsupported:
            raise ValueError("Held-out count outside predictive support.")
        total += 2. * np.sum(rate - data + xlogy(data, data / rate))
    return dict(deviance=total, observed=observed, expected=model,
                empty_planes=empty, unsupported=unsupported)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--fraction", type=float, default=.8)
    parser.add_argument("--degree", type=int, nargs="+", default=[6, 8])
    parser.add_argument("--pool", action="store_true", help="Include learned margin pooling")
    parser.add_argument("--first", type=int, default=3)
    parser.add_argument("--strengths", type=float, nargs="+", default=[30., 300., 3000., 30000.])
    parser.add_argument("--degrees", type=int, nargs="+", default=[0, 2, 4, 6])
    parser.add_argument("--pseudocount", type=float, default=.5)
    args = parser.parse_args()
    info, base, events, template = load_grouped(args.directory)
    training, testing = thin(base+events, args.fraction, args.seed)
    response = args.fraction*template
    seconds = info["seconds"]
    fit = motion_score(training, response, seconds, degree=args.degree, start=args.first)
    scale = fit["scale"]
    args.output.mkdir(parents=True, exist_ok=True)
    file = args.output / f"heldout_{args.directory.name}_{args.seed}.csv"
    rows = []

    def evaluate(method, prediction, options, start):
        result = heldout_deviance(prediction, testing, response, scale, args.fraction, args.first, seconds)
        rows.append(dict(name=args.directory.name, seed=args.seed, fraction=args.fraction,
                         scale=scale, flux_degree="+".join(map(str, args.degree)), first_bin=args.first,
                         method=method, **options, **result, seconds=perf_counter()-start))
        print(method, options, result["deviance"], result["unsupported"], flush=True)
        write_rows(file, rows)

    choices = [(2, 30000.)] if args.pool else [
        (d, k) for d in args.degrees for k in (args.strengths if d else args.strengths[:1])]
    for degree, strength in choices:
        start = perf_counter()
        options = dict(degree=degree, strength=strength, pseudocount=args.pseudocount)
        planes = background_planes(training, response, seconds, scale, **options)
        evaluate("separate", planes, options, start)
    if args.pool:
        start = perf_counter()
        margins = pooled_margins(training, response, seconds, scale)
        np.savez(file.with_suffix(".npz"), rows=margins["row_weights"], cols=margins["col_weights"])
        for degree in args.degrees:
            for strength in (args.strengths if degree else args.strengths[:1]):
                options = dict(degree=degree, strength=strength, pseudocount=None)
                planes = pooled_planes(margins, degree, strength)
                evaluate("pooled", planes, options, start)
                start = perf_counter()


if __name__ == "__main__":
    main()
