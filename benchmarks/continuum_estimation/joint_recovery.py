"""Joint Poisson fit of a folded source and shared angular background patterns."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import xlogy

from compare_crab_spectra import (
    FIT_BOUNDS, FLUX_BAND_KEV,
    integrated_power_law, power_law_quadrature,
)


def poisson_gap(counts, expected):
    """Negative log likelihood relative to the saturated model, including zeros."""
    return float((expected - counts + xlogy(counts, counts / expected)).sum())


def power_law(response, edges, flux=1.):
    """Return counts and their index derivative at a given 300–1,000 keV photon flux."""
    if response.shape[0] + 1 != len(edges) or not np.all(np.diff(edges) > 0):
        raise ValueError("Response must match the increasing true-energy edges.")
    if not np.isfinite(flux) or flux <= 0 or np.any(response < 0) or not np.isfinite(response).all():
        raise ValueError("Expected a positive flux and finite nonnegative response.")
    bins = power_law_quadrature(edges)
    band = power_law_quadrature(np.array(FLUX_BAND_KEV))
    matrix = response.reshape(len(edges) - 1, -1)

    def fold(index):
        spectrum, slope = integrated_power_law(index, bins)
        integral, derivative = integrated_power_law(index, band)
        template = (spectrum / integral @ matrix).reshape(response.shape[1:])
        change = (slope / integral @ matrix).reshape(template.shape)
        return flux * template, flux * (change - template * derivative[0] / integral[0])

    return fold


def fit_joint(counts, template, rank, *, spectrum=None, fixed_scale=None, penalty=1.0):
    """Fit all cells with one level per plane and rank shared log-rate patterns.

    The template is the fixed source at unit scale. For a free index, spectrum
    returns the template and derivative at that index, in the same flux units.
    fixed_scale holds the source fixed while refitting all nuisance parameters.
    """
    if counts.ndim != 3 or template.shape != counts.shape:
        raise ValueError("Expected matching (Em, Phi, PsiChi) cubes.")
    for values in (counts, template):
        if not np.isfinite(values).all() or np.any(values < 0) or not values.any():
            raise ValueError("Expected finite nonnegative cubes with positive totals.")
    if fixed_scale is not None and (fixed_scale < 0 or not np.isfinite(fixed_scale)):
        raise ValueError("Source scale must be finite and nonnegative.")
    pixels = counts.shape[-1]
    data = counts.reshape(-1, pixels)
    if not 1 <= rank < min(data.shape) or not np.isfinite(penalty) or penalty <= 0:
        raise ValueError("Use a positive penalty and a rank below both matrix dimensions.")

    # Scale each plane by its typical Poisson noise before factorization.
    # All-zero planes still enter the likelihood, including the source term.
    level = np.maximum(data.mean(axis=1, keepdims=True), 1e-10)
    noise = np.sqrt(np.maximum(level, 1.))
    left, singular, right = np.linalg.svd((data - level) / noise, full_matrices=False)
    weights = np.sqrt(np.maximum(singular[:rank], 1.))
    rows = data.shape[0]
    split = rows + rows * rank
    factors_end = split + rank * pixels
    initial = np.concatenate([np.zeros(rows), (left[:, :rank] * weights**2).ravel(),
                              (right[:rank] * weights[:, None]**2).ravel()])
    bounds = [(None, None)] * len(initial)
    signal = template.reshape(data.shape)
    scale_unit = np.sqrt(np.sum(signal**2 / noise**2))
    if fixed_scale is None:
        initial = np.append(initial, 0.)
        bounds.append((0., None))
    if spectrum is not None:
        initial = np.append(initial, 2.2 * scale_unit)
        bounds.append(tuple(x * scale_unit for x in FIT_BOUNDS[1]))

    def objective(parameters, report=False):
        offset = parameters[:rows, None] / np.sqrt(pixels)
        coefficients = parameters[rows:split].reshape(rows, rank) / weights
        patterns = parameters[split:factors_end].reshape(rank, pixels) / weights[:, None]
        log_change = (offset + coefficients @ patterns) / noise
        background = level * np.exp(log_change.clip(-30, 30))
        scale = fixed_scale
        if scale is None:
            scale = parameters[factors_end] / scale_unit
        source = signal
        index = None
        if spectrum is not None:
            index = parameters[-1] / scale_unit
            folded, derivative = spectrum(index)
            source = folded.reshape(data.shape)
        expected = background + scale * source
        gap = poisson_gap(data, expected)
        regularizer = penalty * (np.sum(coefficients**2) + np.sum(patterns**2)) / 2
        if report:
            return dict(scale=scale, index=index, background=background.reshape(counts.shape),
                        deviance=2 * gap, objective=gap + regularizer)
        residual = 1 - data / expected
        gradient = residual * background / noise
        gradient[np.abs(log_change) >= 30] = 0
        source_gradient = []
        if fixed_scale is None:
            source_gradient.append(np.sum(residual * source) / scale_unit)
        if spectrum is not None:
            source_gradient.append(scale * np.sum(residual * derivative.reshape(data.shape)) / scale_unit)
        return gap + regularizer, np.concatenate([
            gradient.sum(axis=1) / np.sqrt(pixels),
            ((gradient @ patterns.T + penalty * coefficients) / weights).ravel(),
            ((coefficients.T @ gradient + penalty * patterns) / weights[:, None]).ravel(),
            source_gradient,
        ])

    fit = minimize(objective, initial, method="L-BFGS-B", bounds=bounds, jac=True,
                   options={"maxiter": 600, "ftol": 1e-9, "gtol": 1e-5})
    if not fit.success:
        raise RuntimeError(f"Joint fit failed: {fit.message}")
    result = objective(fit.x, report=True)
    result["iterations"] = fit.nit
    return result
