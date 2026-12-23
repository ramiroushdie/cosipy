"""Compare continuous and spiking corrections on identical paired DC3 injections."""

import argparse
from pathlib import Path

import numpy as np

from check_injections import paired_counts
from compare_spiking import METHODS, estimate
from compare_tutorial_fits import fit_template_amplitudes
from prepare_recovery import write_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data = np.load(args.directory / "data.npz")
    mask, band = data["mask"], data["band"]
    truth = np.load(args.directory / "reference.npy")
    # These two diagnostics use simulation truth only after estimation.
    # Swapping one region at a time isolates its effect on the all-cell fit.
    rows = []
    for level, counts in paired_counts(truth, band, args.seed):
        prediction, timing = estimate(counts, mask, args.method, ring=True, seed=0)
        scale, _ = fit_template_amplitudes(counts, band, prediction)[0]
        control, _ = fit_template_amplitudes(counts, band, truth)[0]
        inside_only, _ = fit_template_amplitudes(counts, band, np.where(mask, prediction, truth))[0]
        outside_only, _ = fit_template_amplitudes(counts, band, np.where(mask, truth, prediction))[0]
        if level == 0:
            null = prediction[mask]
            leakage = None
        else:
            leakage = (prediction[mask] - null).sum() / (level * band[mask].sum())
        rows.append(dict(method=args.method, data_seed=args.seed, containment=0.6,
                         model_seed=None if args.method in ("fill", "patterns") else 0,
                         injected=level, recovered=scale, reference=control,
                         masked_bias=prediction[mask].sum() / truth[mask].sum() - 1,
                         leakage=leakage, inside_only=inside_only, outside_only=outside_only,
                         **timing))
        print(args.method, args.seed, level, scale, flush=True)
        write_rows(args.output / f"injection_{args.method}_{args.seed}.csv", rows)


if __name__ == "__main__":
    main()
