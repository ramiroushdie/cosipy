"""Repeat both inpainting methods with paired Band injections and a fixed GCN seed."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from check_injections import paired_counts
from compare_tutorial_fits import fit_template_amplitudes
from prepare_recovery import write_rows
from residual_recovery import make_features, train_residual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    data = np.load(args.directory / "data.npz")
    mask, band = data["mask"], data["band"]
    truth = np.load(args.directory / "reference.npy")
    rows = []
    null = {}
    for level, counts in paired_counts(truth, band, args.seed):
        start = perf_counter()
        shape = (-1, mask.shape[-1])
        baseline, _ = make_features(counts.reshape(shape), mask.reshape(shape))
        interpolation = baseline.numpy().reshape(counts.shape)
        residual, _ = train_residual(counts, mask, seed=0, epochs=20)
        for method, background in (("reference", truth), ("interpolation", interpolation),
                                   ("residual_0", residual)):
            (scale, rate), _ = fit_template_amplitudes(counts, band, background)
            expected = scale * band + rate * background
            gradients = np.stack([band.ravel(), background.ravel()])
            fisher = (gradients / np.maximum(expected.ravel(), 1e-30)) @ gradients.T
            sigma = np.sqrt(np.linalg.inv(fisher)[0, 0])
            if level == 0:
                null[method] = background
                leakage = None
            else:
                leakage = (background - null[method])[mask].sum() / (level * band[mask].sum())
            rows.append(dict(seed=args.seed, method=method, injected=level, recovered=scale,
                             conditional_sigma=sigma, covered=int(abs(scale - level) <= sigma),
                             masked_leakage_fraction=leakage))
        print(level, perf_counter() - start, flush=True)
        write_rows(args.directory / f"fill_injections_{args.seed}.csv", rows)


if __name__ == "__main__":
    main()
