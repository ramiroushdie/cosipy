"""Compare the DC3 and latitude-ring fills with continuous and spiking GCNs."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from compare_recovery import fit_fill
from joint_recovery import power_law
from masked_patterns import complete_patterns
from prepare_recovery import write_rows
from residual_recovery import make_features, train_residual


METHODS = ("fill", "continuous", "spiking", "patterns")


def estimate(counts, mask, method, ring, seed, rank=4):
    if method == "patterns":
        start = perf_counter()
        values = complete_patterns(counts, mask, rank)
        return values, {"inference_s": perf_counter() - start}
    if method == "fill":
        start = perf_counter()
        shape = (-1, counts.shape[-1])
        values, _ = make_features(counts.reshape(shape), mask.reshape(shape), ring=ring)
        return values.numpy().reshape(counts.shape), {"inference_s": perf_counter() - start}
    return train_residual(counts, mask, seed, 20, ring=ring, spiking=method == "spiking")


def predict_band_shift(reference, estimate, template, scale, multiplier):
    """Project the map error off the fitted background normalization."""
    source = scale * template
    background = multiplier * reference
    total = source + background
    weight = np.divide(1., total, out=np.zeros_like(total), where=total > 0)
    coefficient = np.sum(weight * source * background) / np.sum(weight * background**2)
    direction = weight * (source - coefficient * background)
    error = multiplier * (estimate - reference)
    return -np.sum(direction * error) / np.sum(direction * source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ring", action="store_true")
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--rank", type=int, default=4)
    args = parser.parse_args()
    if args.method == "patterns" and args.ring:
        parser.error("The shared-pattern fill does not use ring interpolation.")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    data = np.load(args.directory / "data.npz")
    counts, mask, matrix, edges = (data[key] for key in ("counts", "mask", "response", "edges"))
    band, flux = data["band"], float(data["flux"])
    reference = np.load(args.directory / "reference.npy")
    templates = {"band": (band, flux), "fixed_power_law": (power_law(matrix, edges, flux)(2.2)[0], flux)}

    def evaluate(background):
        return fit_fill(counts, background, mask, matrix, edges, templates)

    controls = evaluate(reference)
    band_scale = controls["band"]["flux"] / flux
    multiplier = (counts.sum() - band_scale * band.sum()) / reference.sum()
    geometry = "ring" if args.ring else "flat"
    name = f"patterns_{args.rank}" if args.method == "patterns" else f"{geometry}_{args.method}"
    rows = []
    for seed in ([None] if args.method in ("fill", "patterns") else [0, 1, 2]):
        background, timing = estimate(counts, mask, args.method, args.ring, seed, args.rank)
        np.testing.assert_array_equal(background[~mask], counts[~mask])
        if not np.isfinite(background).all() or (background < 0).any():
            raise ValueError("Invalid estimate")
        bias = background[mask].sum() / reference[mask].sum() - 1
        mae = np.abs(background[mask] - reference[mask]).mean()
        predicted = predict_band_shift(reference, background, band, band_scale, multiplier)
        for model, fit in evaluate(background).items():
            shift = fit["flux"] / controls[model]["flux"] - 1
            index = fit["index"]
            rows.append(dict(method=name, seed=seed, containment=0.6, fit=model, flux=fit["flux"],
                             flux_shift=shift, index=index, at_bound=fit["at_bound"],
                             index_shift=None if index is None else index - controls[model]["index"],
                             predicted_band_shift=predicted if model == "band" else None,
                             masked_bias=bias, masked_mae=mae, fit_s=fit["seconds"], **timing))
            print(name, seed, model, shift, flush=True)
        write_rows(args.output / f"{name}.csv", rows)
        np.save(args.output / f"{name}_{seed}.npy", background)


if __name__ == "__main__":
    main()
