"""Test a joint Poisson fit against a second folded Band source."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from joint_recovery import fit_joint, poisson_gap
from prepare_recovery import write_rows


def select_rank(counts, source, ranks, output):
    """Use only observed training and validation photons to rank the backgrounds."""
    if not np.array_equal(counts, counts.astype(int)):
        raise ValueError("Poisson thinning requires integer counts.")
    training = np.random.default_rng(731).binomial(counts.astype(int), 0.8)
    rows = []
    for rank in ranks:
        fit = fit_joint(training, 0.8 * source, rank)
        prediction = 0.25 * (fit["background"] + 0.8 * fit["scale"] * source)
        rows.append(dict(rank=rank, seed=731, deviance=2 * poisson_gap(counts-training, prediction)))
    write_rows(output / "validation.csv", rows)
    return min(rows, key=lambda row: row["deviance"])["rank"]


def field(background, primary, companion, seed, ratio):
    """Pair the primary and background draws across ratios and sky positions."""
    streams = np.random.SeedSequence(seed).spawn(3)
    counts = np.random.default_rng(streams[0]).poisson(background)
    counts += np.random.default_rng(streams[1]).poisson(primary)
    counts += np.random.default_rng(streams[2]).poisson(ratio * companion)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--separation", type=float)
    parser.add_argument("--rank", type=int, default=12)
    parser.add_argument("--seeds", type=int, nargs="+", default=[611, 612, 613])
    args = parser.parse_args()
    data = np.load(args.directory / "data.npz")
    source = data["band"]
    args.output.mkdir(parents=True, exist_ok=True)
    if args.separation is None:
        print("Selected rank", select_rank(data["counts"], source, [8, 12, 16, 24, 32], args.output))
        return
    offset = np.load(args.output / f"offset_{args.separation:g}.npz")
    np.testing.assert_allclose(float(offset["separation"]), args.separation)
    second = offset["components"].sum(0)
    templates = np.stack((source, second))
    overlap = (source * second).sum() / (np.linalg.norm(source) * np.linalg.norm(second))
    truth = np.load(args.directory / "reference.npy")
    rows = []
    for seed in args.seeds:
        for ratio in (0.1, 0.3, 1.):
            counts = field(truth, source, second, seed, ratio)
            for modeled in (False, True):
                start = perf_counter()
                result = fit_joint(counts, templates if modeled else source, args.rank)
                scales = np.atleast_1d(result["scale"])
                rows.append(dict(seed=seed, rank=args.rank, separation_deg=args.separation,
                                 cds_cosine=overlap, flux_ratio=ratio, modeled=modeled,
                                 primary=scales[0], companion=scales[1] if modeled else None,
                                 deviance=result["deviance"], seconds=perf_counter()-start))
                print(args.separation, seed, ratio, modeled, scales, flush=True)
                write_rows(args.output / f"field_{args.separation:g}.csv", rows)


if __name__ == "__main__":
    main()
