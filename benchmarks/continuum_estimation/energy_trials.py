"""Fit a common Band amplitude and independent true-energy amplitudes on paired draws."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from check_injections import paired_counts
from compare_spiking import estimate
from compare_tutorial_fits import fit_template_amplitudes
from energy_fit import band_contributions, fit_bins
from masked_patterns import energy_patterns, replace_empty_fills
from prepare_recovery import write_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--reuse", action="store_true", help="Reuse maps saved for these exact inputs.")
    args = parser.parse_args()
    data = np.load(args.directory / "data.npz")
    mask, band = data["mask"], data["band"]
    truth = np.load(args.directory / "reference.npy")
    parts = np.load(args.output / "components.npz")
    components, edges, flux = parts["components"], parts["edges"], parts["flux"]
    np.testing.assert_allclose(components.sum(0), band, rtol=1e-10, atol=1e-12)
    rows = []
    for level, counts in paired_counts(truth, band, args.seed):
        methods = ("spiking", "spiking_floor", "continuous", "fill", "patterns", "per_energy", "reference")
        for method in methods:
            cache = args.output / f"{method}_{args.seed}_{level}.npy"
            if method == "reference":
                background = truth
            elif method == "spiking_floor":
                spiking = np.load(args.output / f"spiking_{args.seed}_{level}.npy")
                background = replace_empty_fills(counts, mask, spiking)
            elif method == "per_energy":
                background = energy_patterns(counts, mask, rank=2)
            elif args.reuse:
                background = np.load(cache)
                np.testing.assert_array_equal(background[~mask], counts[~mask])
            else:
                background, _ = estimate(counts, mask, method, ring=True, seed=0)
                np.save(cache, background)
            start = perf_counter()
            (scale, norm), _ = fit_template_amplitudes(counts, band, background)
            print(method, args.seed, level, scale, flush=True)
            contributions = [None] * len(components)
            if scale > 1e-8:
                contributions = band_contributions(counts, components, background, scale, norm)
                np.testing.assert_allclose(contributions.sum(), scale, atol=1e-5)
            fit = fit_bins(counts, components, background, scale, norm)
            seconds = perf_counter() - start
            for k, (low, high) in enumerate(zip(edges[:-1], edges[1:])):
                rows.append(dict(method=method, seed=args.seed, injected=level,
                                 masked_zeros=int(np.sum(mask & (background == 0))),
                                 low_keV=low, high_keV=high, band_scale=scale,
                                 band_contribution=contributions[k], free_scale=fit["scales"][k],
                                 flux=fit["scales"][k] * flux[k],
                                 source_counts=fit["counts"][k], background_norm=fit["norm"],
                                 fit_s=seconds))
    write_rows(args.output / f"energy_{args.seed}.csv", rows)


if __name__ == "__main__":
    main()
