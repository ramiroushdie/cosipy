"""Compare source recovery on the same DC3 counts with three spectral models."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from compare_crab_spectra import fit_spectrum
from compare_tutorial_fits import fit_template_amplitudes
from joint_recovery import fit_joint, power_law
from prepare_recovery import write_rows


def fit_fill(counts, background, mask, matrix, edges, templates):
    """Match the two historical power-law domains and all-cell fixed shapes."""
    results = {}
    for name, selected in (("masked_power_law", mask), ("all_power_law", np.ones_like(mask))):
        start = perf_counter()
        fit = fit_spectrum(counts[selected], background[selected], matrix[:, selected], edges)
        results[name] = dict(flux=fit["flux_300_1000_keV"], index=fit["photon_index"],
                             deviance=fit["poisson_deviance"], at_bound=fit["parameter_at_bound"],
                             seconds=perf_counter() - start)
    for name, (template, flux) in templates.items():
        start = perf_counter()
        (scale, rate), ll = fit_template_amplitudes(counts, template, background)
        expected = scale * template + rate * background
        jacobian = np.stack([template.ravel(), background.ravel()])
        fisher = (jacobian / np.maximum(expected.ravel(), 1e-30)) @ jacobian.T
        results[name] = dict(flux=scale * flux, index=None, deviance=-2 * ll,
                             at_bound=scale < 1e-8, seconds=perf_counter() - start,
                             sigma=flux * np.sqrt(np.linalg.inv(fisher)[0, 0]))
    return results


def fit_patterns(counts, rank, templates, fold):
    results = {}
    for name in ("band", "fixed_power_law", "all_power_law"):
        shape = "fixed_power_law" if name == "all_power_law" else name
        template, flux = templates[shape]
        spectrum = fold if name == "all_power_law" else None
        start = perf_counter()
        fit = fit_joint(counts, template, rank, spectrum=spectrum)
        index = fit["index"]
        bounded = fit["scale"] == 0 or (index is not None and np.isclose(index, [0.5, 5.]).any())
        results[name] = dict(flux=fit["scale"] * flux, index=index, deviance=fit["deviance"],
                             at_bound=bounded, seconds=perf_counter() - start)
        if name == "band":
            background = fit["background"]
            # Estimate local curvature by refitting all background factors on both sides.
            start = perf_counter()
            step = 0.01
            if fit["scale"] > step:
                gap = 0.
                for direction in (-1, 1):
                    fixed = fit_joint(counts, template, rank, fixed_scale=fit["scale"] + direction * step)
                    gap += fixed["objective"] - fit["objective"]
                if gap > 0:
                    results[name]["sigma"] = flux * step / np.sqrt(gap)
            results[name]["curvature_s"] = perf_counter() - start
    return background, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--ranks", nargs="*", type=int, default=[1, 4, 6, 8])
    parser.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--label", default="comparison")
    args = parser.parse_args()
    data = np.load(args.directory / "data.npz")
    counts, mask, matrix, edges = (data[key] for key in ("counts", "mask", "response", "edges"))
    band, flux = data["band"], float(data["flux"])
    reference = np.load(args.directory / "reference.npy")
    fold = power_law(matrix, edges, flux)
    templates = {"band": (band, flux), "fixed_power_law": (fold(2.2)[0], flux)}

    def evaluate(background):
        return fit_fill(counts, background, mask, matrix, edges, templates)

    controls = evaluate(reference)
    rows = []

    def record(method, estimate, results, timing):
        mae = np.mean(np.abs(estimate[mask] - reference[mask]))
        for name, result in results.items():
            control = controls[name]
            shift = result["flux"] / control["flux"] - 1
            index = result["index"]
            delta = None if index is None else index - control["index"]
            rows.append(dict(method=method, fit=name, flux=result["flux"], reference=control["flux"],
                             shift=shift, index=index, index_shift=delta, sigma=result.get("sigma"),
                             at_bound=result["at_bound"], deviance=result["deviance"], masked_mae=mae,
                             fit_s=result["seconds"], curvature_s=result.get("curvature_s"),
                             preparation_s=timing.get("preparation_s"), training_s=timing.get("training_s"),
                             inference_s=timing.get("inference_s"), validation_nll_change=timing.get("validation_nll_change")))
            print(method, name, shift, delta, flush=True)
        write_rows(args.directory / f"{args.label}.csv", rows)

    record("reference", reference, controls, {})
    if args.seeds:
        from residual_recovery import make_features, train_residual

        start = perf_counter()
        shape = (-1, mask.shape[-1])
        baseline, _ = make_features(counts.reshape(shape), mask.reshape(shape))
        estimate = baseline.numpy().reshape(counts.shape)
        elapsed = perf_counter() - start
        record("interpolation", estimate, evaluate(estimate), {"inference_s": elapsed})
        for seed in args.seeds:
            estimate, timing = train_residual(counts, mask, seed, args.epochs)
            record(f"residual_{seed}", estimate, evaluate(estimate), timing)
            np.save(args.directory / f"residual_{seed}.npy", estimate)
    for rank in args.ranks:
        background, results = fit_patterns(counts, rank, templates, fold)
        record(f"joint_{rank}", background, results, {})
        np.save(args.directory / f"joint_{rank}.npy", background)


if __name__ == "__main__":
    main()
