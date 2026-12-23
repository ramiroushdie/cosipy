"""Run the frozen sky-frame continuum fits on one DC4 field at a time."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from check_injections import paired_counts
from compare_tutorial_fits import fit_template_amplitudes
from continuum_sources import library_fluxes, source_position
from joint_recovery import fit_joint
from prepare_recovery import write_rows
from stress_recovery import response_mask


def folded_source(config, parts):
    """Reweight the stored true-energy components at this source's position."""
    lon, lat = source_position(config)
    np.testing.assert_allclose([parts["longitude"], parts["latitude"]], [lon, lat], atol=1e-7, rtol=0)
    rates, flux = library_fluxes(config, parts["edges"])
    if (parts["flux"] <= 0).any():
        raise ValueError("The folding spectrum must have support in every true-energy bin.")
    return np.tensordot(rates / parts["flux"], parts["components"], axes=1), flux


def load_field(config, live, folds):
    """Load one position. Check the sky, spectrum and energy axes before fitting."""
    events = np.load(live / "events" / f"{config.stem}.npz")
    background = np.load(live / "full.npz")
    parts = np.load(folds / config.stem / "alternate_position.npz")
    for data in (events, background):
        np.testing.assert_allclose(parts["measured"], data["alternate_edges"])
    np.testing.assert_array_equal(background["phi"], events["phi"])
    template, flux = folded_source(config, parts)
    return background["alternate"].astype(float), events["alternate"].astype(float), template, flux


def field_draws(background, source, seed, levels):
    """Use paired Poisson draws. Intermediate levels on the original map are expectations."""
    if seed is None:
        for level in levels:
            yield level, background + level * source
    else:
        yield from paired_counts(background, source, seed, levels=levels)


def predict_amplitude_shift(template, estimate, reference, counts, target):
    """Separate background error and count residuals in source amplitude units.

    Freeze Poisson weights at the trial amplitude and fitted background.
    The sparse reference map can contain zeros, so never divide by it.
    """
    total = target * template + estimate
    weight = np.divide(1., total, out=np.zeros_like(total), where=total > 0)
    coefficient = np.sum(weight * template * estimate) / np.sum(weight * estimate**2)
    contrast = weight * (template - coefficient * estimate)
    information = np.sum(contrast * template)
    if information <= 0:
        raise ValueError("No source information after profiling background.")
    projected = np.sum(contrast * (reference - estimate)) / information
    residual = np.sum(contrast * (counts - target * template - reference)) / information
    return projected, residual


def compare(background, source, template, flux, degree, seed, levels):
    """Return the null and full source fits. The mask only enters scoring."""
    draws = field_draws(background, source, seed, levels)
    mask = response_mask(template, 0.6)
    for level, observed in draws:
        start = perf_counter()
        limit = 2000
        try:
            fit = fit_joint(observed, template, rank=8, sky_degree=degree, maxiter=limit)
        except RuntimeError as error:
            if "ITERATIONS REACHED LIMIT" not in str(error):
                raise
            limit = 6000
            print("Retrying the same fit with", limit, "iterations.", flush=True)
            fit = fit_joint(observed, template, rank=8, sky_degree=degree, maxiter=limit)
        elapsed = perf_counter() - start
        rate = fit["scale"]
        model = fit["background"]
        expected = background + level * source
        (target, norm), _ = fit_template_amplitudes(expected, template, background)
        (reference, _), _ = fit_template_amplitudes(observed, template, background)
        if not level:
            target = 0.
        projection = residual = predicted = None
        if target:
            projection, residual = predict_amplitude_shift(template, model, norm*background, observed, target)
            predicted = projection + residual
        yield dict(degree=degree, seed=seed, injected=level, nominal=flux*level,
                   target=target, reference=reference, recovered=rate, flux=rate*flux,
                   error=rate-target, shift=rate/target-1 if target else None,
                   background_error=projection, count_residual=residual,
                   predicted_error=predicted, containment=0.6, masked_cells=mask.sum(),
                   masked_bias=model[mask].sum()/background[mask].sum()-1,
                   iterations=fit["iterations"], max_iterations=limit, seconds=elapsed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("live", type=Path)
    parser.add_argument("folds", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--degree", type=int, choices=[0, 1], default=0)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--first", type=int, default=0, help="First measured energy bin")
    args = parser.parse_args()
    name = args.config.stem
    mean, source, template, flux = load_field(args.config, args.live, args.folds)
    if not 0 <= args.first < len(mean):
        parser.error("First measured energy bin outside the response.")
    if args.first:
        mean, source, template = (a[args.first:] for a in (mean, source, template))
    args.output.mkdir(parents=True, exist_ok=True)
    levels = (0., 0.03, 1.) if name == "Crab" else (0., 1.)
    tag = "original" if args.seed is None else str(args.seed)
    path = args.output / f"sky_{name}_{args.degree}_{tag}.csv"
    rows = []
    for values in compare(mean, source, template, flux, args.degree, args.seed, levels):
        rows.append(dict(name=name, first_bin=args.first, counts=source.sum(), predicted=template.sum(), **values))
        write_rows(path, rows)
        print(name, values["injected"], values["target"], values["recovered"], flush=True)


if __name__ == "__main__":
    main()
