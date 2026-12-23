"""Check an angular projection against rotated controls, real positions and faint draws."""

import argparse
from pathlib import Path
from time import perf_counter

import healpy as hp
import numpy as np

from check_injections import paired_counts
from mode_filter import project_modes, sky_basis
from prepare_recovery import write_rows
from stress_recovery import LEVELS, load_case


def controls(counts, source, degree, rank):
    """Compute first-order responses to eleven rotated templates on the observed data."""
    pixels = counts.shape[-1]
    nside = hp.npix2nside(pixels)
    theta, phi = hp.pix2ang(nside, np.arange(pixels))
    data = counts.reshape(-1, pixels)
    noise = np.sqrt(np.maximum(data.mean(axis=1, keepdims=True), 1))
    modes = sky_basis(pixels, degree)
    fit = project_modes(counts, source[None], degree, rank)
    direction = fit["design"][0]
    projected = []
    for turn in range(1, 12):
        indices = hp.ang2pix(nside, theta, phi + turn*np.pi/6)
        control = source[..., indices].reshape(data.shape) / noise
        control -= (control @ modes) @ modes.T
        left, right = fit["factors"]
        control -= left @ (left.T @ control)
        control -= (control @ right) @ right.T
        control -= direction * (control * direction).sum() / (direction**2).sum()
        projected.append((fit["residual"] * control).sum() / (control**2).sum())
    return np.sqrt(np.mean(np.square(projected))), fit["scale"][0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--case", choices=["dc3", "dc4", "alternate"])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(711, 721)))
    args = parser.parse_args()
    data = np.load(args.directory / "data.npz")
    rows = []
    if not args.case:
        for degree in range(0, 11, 2):
            for rank in (4, 8, 10, 12):
                rms, scale = controls(data["counts"], data["band"], degree, rank)
                rows.append(dict(degree=degree, rank=rank, control_rms=rms, scale=scale))
        write_rows(args.output / "rotations.csv", rows)
        return
    truth, source, mask = load_case(args.directory, args.output, args.case)
    for seed in args.seeds:
        for level, counts in paired_counts(truth, source, seed, levels=LEVELS):
            start = perf_counter()
            fit = project_modes(counts, source[None])
            background = fit["background"]
            scale = fit["scale"][0]
            sigma = np.sqrt(fit["covariance"][0, 0])
            rows.append(dict(case=args.case, seed=seed, injected=level, recovered=scale,
                             sigma=sigma, covered=int(abs(scale-level) <= sigma),
                             masked_bias=background[mask].sum()/truth[mask].sum()-1,
                             negative_cells=(background < 0).sum(), seconds=perf_counter()-start))
        write_rows(args.output / f"modes_{args.case}_{args.seeds[0]}.csv", rows)
        print(args.case, seed, rows[-1]["recovered"], flush=True)


if __name__ == "__main__":
    main()
