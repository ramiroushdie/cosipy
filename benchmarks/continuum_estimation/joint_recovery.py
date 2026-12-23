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


def fit_joint(counts, template, rank, *, spectrum=None, fixed_scale=None, penalty=1.0,
              log_start=False, sky_degree=0, maxiter=600):
    """Fit all cells with one level per plane and rank shared log-rate patterns.

    sky_degree adds smooth sky modes to each plane independently. The
    shared patterns are orthogonal to those modes in log-rate space.

    Stack fixed shapes on a leading axis for simultaneous nonnegative
    amplitudes (e.g. different positions or true-energy bins). Each amplitude
    multiplies its own response-folded template in the same Poisson fit.

    The template is the fixed source at unit scale. For a free index, spectrum
    returns the template and derivative at that index, in the same flux units.
    fixed_scale holds the source fixed while refitting all nuisance parameters.
    """
    multiple = template.ndim == counts.ndim + 1
    if multiple and (spectrum is not None or fixed_scale is not None):
        raise ValueError("Multiple templates require free amplitudes and fixed shapes.")
    templates = template if multiple else template[None, ...]
    if counts.ndim != 3 or not len(templates) or templates.shape[1:] != counts.shape:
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
    initial_map = (data - level) / noise
    if log_start:
        # A second, data-only start in the same coordinates as the log-rate model.
        initial_map = noise * np.log((data + 0.5) / (level + 0.5))
    if not isinstance(sky_degree, (int, np.integer)) or sky_degree < 0:
        raise ValueError("Sky degree must be a nonnegative integer.")
    basis = None
    if sky_degree:
        from mode_filter import sky_basis

        basis = sky_basis(pixels, sky_degree)
        if rank + basis.shape[1] > pixels:
            raise ValueError("Too many independent and shared sky modes.")
        amplitudes = initial_map @ basis
        initial_map -= amplitudes @ basis.T
    left, singular, right = np.linalg.svd(initial_map, full_matrices=False)
    weights = np.sqrt(np.maximum(singular[:rank], 1.))
    rows = data.shape[0]
    offsets = np.zeros(rows) if basis is None else amplitudes.ravel()
    split = len(offsets) + rows * rank
    factors_end = split + rank * pixels
    initial = np.concatenate([offsets, (left[:, :rank] * weights**2).ravel(),
                              (right[:rank] * weights[:, None]**2).ravel()])
    bounds = [(None, None)] * len(initial)
    signals = templates.reshape(len(templates), *data.shape)
    scale_units = np.sqrt(np.sum((signals / noise)**2, axis=(1, 2)))
    if np.any(scale_units == 0):
        raise ValueError("Every template must have positive support.")
    scale_unit = scale_units[0]
    if multiple:
        design = signals.reshape(len(signals), -1)
        if np.linalg.matrix_rank(design @ design.T) < len(design):
            raise ValueError("Linearly dependent templates cannot be separated.")
    if fixed_scale is None:
        initial = np.append(initial, np.zeros(len(signals)))
        bounds.extend([(0., None)] * len(signals))
    if spectrum is not None:
        initial = np.append(initial, 2.2 * scale_unit)
        bounds.append(tuple(x * scale_unit for x in FIT_BOUNDS[1]))

    def objective(parameters, report=False):
        if basis is None:
            offset = parameters[:rows, None] / np.sqrt(pixels)
        else:
            offset = parameters[:len(offsets)].reshape(rows, -1) @ basis.T
        coefficients = parameters[len(offsets):split].reshape(rows, rank) / weights
        patterns = parameters[split:factors_end].reshape(rank, pixels) / weights[:, None]
        if basis is not None:
            patterns -= (patterns @ basis) @ basis.T
        log_change = (offset + coefficients @ patterns) / noise
        background = level * np.exp(log_change.clip(-30, 30))
        scale = fixed_scale
        source = signals[0]
        if multiple:
            scale = parameters[factors_end:] / scale_units
        elif scale is None:
            scale = parameters[factors_end] / scale_unit
        index = None
        if spectrum is not None:
            index = parameters[-1] / scale_unit
            folded, derivative = spectrum(index)
            source = folded.reshape(data.shape)
        if multiple:
            expected = background + (scale @ design).reshape(data.shape)
        else:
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
        if multiple:
            source_gradient = (design @ residual.ravel()) / scale_units
        elif fixed_scale is None:
            source_gradient.append(np.sum(residual * source) / scale_unit)
        if spectrum is not None:
            source_gradient.append(scale * np.sum(residual * derivative.reshape(data.shape)) / scale_unit)
        pattern_gradient = coefficients.T @ gradient + penalty * patterns
        offset_gradient = gradient.sum(axis=1) / np.sqrt(pixels)
        if basis is not None:
            pattern_gradient -= (pattern_gradient @ basis) @ basis.T
            offset_gradient = (gradient @ basis).ravel()
        return gap + regularizer, np.concatenate([
            offset_gradient,
            ((gradient @ patterns.T + penalty * coefficients) / weights).ravel(),
            (pattern_gradient / weights[:, None]).ravel(),
            source_gradient,
        ])

    fit = minimize(objective, initial, method="L-BFGS-B", bounds=bounds, jac=True,
                   options={"maxiter": maxiter, "ftol": 1e-9, "gtol": 1e-5})
    if not fit.success:
        raise RuntimeError(f"Joint fit failed: {fit.message}")
    result = objective(fit.x, report=True)
    result["iterations"] = fit.nit
    return result
