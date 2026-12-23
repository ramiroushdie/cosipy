"""Fit nonnegative source amplitudes per true-energy bin with one shared background."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import kl_div


def fit_bins(counts, components, background, scale, norm):
    """Start from the tied Band fit and free all bins simultaneously."""
    if components.shape[1:] != counts.shape or background.shape != counts.shape:
        raise ValueError("Expected the same measured cells in every template.")
    design = np.vstack((components.reshape(len(components), -1), background.ravel()))
    observed = counts.ravel()
    for values in (observed, design):
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("Counts and templates must be finite and nonnegative.")
    use = design.sum(0) > 0
    if observed[~use].any() or not design.sum(1).all():
        raise ValueError("A template or observed cell lacks support.")
    design, observed = design[:, use], observed[use]
    # Scale parameters by approximate Poisson curvature for the optimizer.
    curvature = np.sqrt(((design**2) / np.maximum(observed, 1.)).sum(1))
    initial = np.r_[np.full(len(components), scale), norm] * curvature
    matrix = np.ascontiguousarray(design / curvature[:, None])

    def objective(x):
        expected = x @ matrix
        loss = kl_div(observed, expected).sum()
        return loss, matrix @ (1 - observed / expected)

    # A tiny positive floor keeps the score finite in cells with zero fill.
    lower = 1e-12 * curvature
    result = minimize(objective, np.maximum(initial, lower), jac=True, method="L-BFGS-B",
                      bounds=[(floor, None) for floor in lower],
                      options={"gtol": 1e-7, "ftol": 1e-14, "maxls": 60})
    projected = np.where(result.x <= lower, np.minimum(result.jac, 0), result.jac)
    if not result.success or np.max(np.abs(projected)) > 1e-3:
        raise RuntimeError(f"Bin fit failed with projected gradient {np.max(np.abs(projected))}")
    amplitudes = result.x / curvature
    return dict(scales=amplitudes[:-1], norm=amplitudes[-1],
                counts=amplitudes[:-1] * design[:-1].sum(1))


def band_cell_weights(counts, source, background, scale, norm):
    """Weight each response cell using the full fit and one floating background.

    Multiply by any subset of the folded source to get its signed contribution.
    Keep the projection and denominator fixed when splitting by angle or energy.
    """
    if scale <= 1e-8 or norm <= 0:
        raise ValueError("The score split requires an interior fit.")
    if not background.any():
        raise ValueError("The background requires nonzero support.")
    mean = scale * source + norm * background
    weight = np.divide(1., mean, out=np.zeros_like(mean), where=mean > 0)
    bg_weight = weight * background
    ratio = (source * bg_weight).sum() / (background * bg_weight).sum()
    information = ((source - ratio * background)**2 * weight).sum()
    if not np.isfinite(information) or information <= 0:
        raise ValueError("The source and background must be distinguishable.")
    residual = counts - norm * background
    residual -= background * ((residual * bg_weight).sum() / (background * bg_weight).sum())
    return residual * weight / information


def band_contributions(counts, components, background, scale, norm):
    """Sum signed contributions per true energy using the common Band fit."""
    weights = band_cell_weights(counts, components.sum(axis=0), background, scale, norm)
    return components.reshape(len(components), -1) @ weights.ravel()
