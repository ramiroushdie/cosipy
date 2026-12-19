"""Recover a known power law with the same response used to generate it."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from check_injections import paired_counts
from compare_crab_spectra import fit_spectrum
from joint_recovery import fit_joint, power_law
from prepare_recovery import write_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--rank", type=int, required=True)
    args = parser.parse_args()
    data = np.load(args.directory / "data.npz")
    background = np.load(args.directory / "reference.npy")
    response, edges = data["response"], data["edges"]
    flux = float(data["flux"])
    fold = power_law(response, edges, flux)
    source, _ = fold(2.2)
    rows = []
    for seed in (204, 205, 206):
        for level, counts in paired_counts(background, source, seed, (0.3, 1.)):
            reference = fit_spectrum(counts.ravel(), background.ravel(),
                                     response.reshape(len(edges) - 1, -1), edges)
            start = perf_counter()
            result = fit_joint(counts, source, args.rank, spectrum=fold)
            rows.append(dict(rank=args.rank, seed=seed, injected=level, recovered=result["scale"],
                             index=result["index"], reference=reference["flux_300_1000_keV"] / flux,
                             reference_index=reference["photon_index"], seconds=perf_counter() - start))
            write_rows(args.directory / f"slope_{args.rank}.csv", rows)
            print(rows[-1], flush=True)


if __name__ == "__main__":
    main()
