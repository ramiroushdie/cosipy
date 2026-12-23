"""Compare source recovery across paired brightness draws and background maps."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from check_injections import paired_counts
from compare_tutorial_fits import fit_template_amplitudes
from joint_recovery import fit_joint
from masked_patterns import complete_patterns
from prepare_recovery import write_rows


LEVELS = (0., 0.03, 0.1, 0.3, 1.)


def response_mask(source, fraction=0.6):
    """Use the tutorial's strict cumulative threshold within each scatter plane."""
    if not 0 < fraction < 1 or not np.isfinite(source).all() or (source < 0).any():
        raise ValueError("Expected a nonnegative response and a fraction between zero and one.")
    order = np.argsort(source, axis=-1)[..., ::-1]
    cumulative = np.take_along_axis(source, order, axis=-1).cumsum(axis=-1)
    hidden = np.zeros_like(source, dtype=bool)
    np.put_along_axis(hidden, order, cumulative < fraction * cumulative[..., -1:], axis=-1)
    return hidden


def load_case(directory, output, case):
    data = np.load(directory / "data.npz")
    source, mask = data["band"], data["mask"]
    if case == "dc3":
        truth = np.load(directory / "reference.npy")
    elif case == "smooth":
        truth = np.load(output / "smooth.npy")
    elif case == "matched":
        truth = np.load(output / "joint12.npy")
    elif case == "dc4":
        truth = np.load(output / "dc4.npz")["tutorial"]
    elif case == "alternate":
        alternate = np.load(output / "alternate_components.npz")
        background = np.load(output / "dc4.npz")
        np.testing.assert_allclose(background["alternate_edges"], alternate["measured"])
        source = alternate["components"].sum(0)
        truth = background["alternate"]
        mask = response_mask(source)
    else:
        raise ValueError(f"Unknown background case {case}")
    if truth.shape != source.shape or mask.shape != truth.shape:
        raise ValueError("Data, response and mask shapes differ.")
    return truth.astype(float), source, mask


def best_start(counts, source, rank, fixed_scale=None):
    """Compare the two initializations without access to injection truth."""
    fits = [fit_joint(counts, source, rank, fixed_scale=fixed_scale, log_start=log)
            for log in (False, True)]
    return min(fits, key=lambda fit: fit["objective"])


def main():
    from compare_spiking import predict_band_shift

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--case", choices=["dc3", "dc4", "alternate", "matched", "smooth"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--rank", type=int, default=12)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    truth, source, mask = load_case(args.directory, args.output, args.case)
    # Rank eight showed two competing local optima on DC3.
    solve = best_start if args.rank == 8 else fit_joint
    rows = []
    null = {}
    path = args.output / f"brightness_{args.case}_{args.rank}_{args.seed}.csv"
    for level, counts in paired_counts(truth, source, args.seed, levels=LEVELS):
        for method in ("reference", "patterns", "joint"):
            start = perf_counter()
            delta = None
            if method == "joint":
                result = solve(counts, source, args.rank)
                scale, background = result["scale"], result["background"]
                if args.profile:
                    delta = 0.
                    if scale != level:
                        fixed = solve(counts, source, args.rank, fixed_scale=level)
                        delta = 2 * (fixed["objective"] - result["objective"])
                    if delta < -0.01:
                        raise RuntimeError(f"Constrained fit improved objective by {-delta/2}.")
            else:
                background = truth if method == "reference" else complete_patterns(counts, mask, 4)
                scale = fit_template_amplitudes(counts, source, background)[0][0]
            elapsed = perf_counter() - start
            absorbed, predicted = None, None
            if not level:
                null[method] = background
            else:
                weights = source / np.maximum(truth + level * source, 1)
                absorbed = ((background - null[method]) * weights).sum() / (level * (source * weights).sum())
                predicted = predict_band_shift(truth, background, source, level, 1.)
            rows.append(dict(case=args.case, seed=args.seed, injected=level, method=method,
                             rank=args.rank if method == "joint" else (4 if method == "patterns" else None),
                             recovered=scale, shift=scale / level - 1 if level else None,
                             predicted_shift=predicted, absorbed=absorbed, delta_stat=delta,
                             containment=0.6, mask_bias=background[mask].sum()/truth[mask].sum()-1,
                             masked_mae=np.abs(background[mask] - truth[mask]).mean(), seconds=elapsed))
            write_rows(path, rows)
            print(args.case, args.seed, level, method, scale, delta, flush=True)


if __name__ == "__main__":
    main()
