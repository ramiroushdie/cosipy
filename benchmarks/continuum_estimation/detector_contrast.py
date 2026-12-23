"""Separate a moving source from an empirical detector background using margins."""

import numpy as np


def _sums(counts, model, seconds, shrink, prior):
    """Evaluate the score polynomial and its conditional null variance by plane.

    After removing a trial source, a separable background has zero residual
    against its row-by-column product. Multiply by the residual total before
    expansion to avoid divisions by small residual margins. The terms from
    pairing a photon with itself cancel in N*D - r*c.
    """
    n = counts.astype(float, copy=False)
    s = model.astype(float, copy=False)
    r, c = n.sum(axis=2, keepdims=True), n.sum(axis=0, keepdims=True)
    u, v = s.sum(axis=2, keepdims=True), s.sum(axis=0, keepdims=True)
    total, predicted = r.sum(axis=0, keepdims=True), u.sum(axis=0, keepdims=True)
    size = np.maximum(1., total)
    fractions = seconds[:, None, None] / seconds.sum()
    direction = (1. - shrink) * c + shrink * total / n.shape[2] + prior
    weights = s / (fractions * direction)
    # Double centering removes any additive row or column term in the weights.
    # Under a fixed-margin null the resulting score has mean zero.
    row_mean = (weights * c).sum(axis=2, keepdims=True) / size
    col_mean = (weights * r).sum(axis=0, keepdims=True) / size
    grand_mean = (row_mean * r).sum(axis=0, keepdims=True) / size
    contrast = weights - row_mean - col_mean + grand_mean

    def dot(values):
        return np.einsum("gpi,gpi->p", contrast, values)

    ratio = predicted / size
    constant = dot(n)
    slope = dot(s + ratio * n)
    curve = dot(ratio * s - (u / size) * v)
    variance = np.sum(contrast**2 * (r / np.maximum(1., total-1)) * c, axis=(0, 2))
    supported = total.ravel() > 1
    return np.stack([constant, slope, curve, variance], axis=1) * supported[:, None]


def moment_terms(counts, model, sectors, seconds, *, shrink=0.1, prior=1., chunk=64):
    """Return coefficients per stratum and plane using combined counts only.

    The first axis indexes pointing groups, the last local RING direction.
    The intervening axes identify independent background planes.
    """
    seconds = np.asarray(seconds, dtype=float)
    sectors = np.asarray(sectors)
    if (counts.ndim < 3 or counts.shape != model.shape or len(counts) < 2
            or seconds.shape != (len(counts),) or sectors.shape != seconds.shape):
        raise ValueError("Expected matching group, plane and detector dimensions.")
    if (not np.isfinite(seconds).all() or (seconds <= 0).any() or not np.isfinite(sectors).all()
            or not 0 <= shrink <= 1 or not np.isfinite(prior) or prior <= 0 or chunk < 1):
        raise ValueError("Invalid exposures, strata, or regularization.")
    shape = (len(counts), -1, counts.shape[-1])
    observed, source = counts.reshape(shape), model.reshape(shape)
    levels = np.unique(sectors)
    result = np.zeros((len(levels), observed.shape[1], 4))
    for k, sector in enumerate(levels):
        group = np.flatnonzero(sectors == sector)
        live = seconds[group]
        for first in range(0, observed.shape[1], chunk):
            part = slice(first, first + chunk)
            data, template = observed[group, part], source[group, part]
            if (not np.isfinite(data).all() or not np.isfinite(template).all()
                    or (data < 0).any() or (template < 0).any()):
                raise ValueError("Counts and rates must be finite and nonnegative.")
            result[k, part] = _sums(data, template, live, shrink, prior)
    return result.reshape((len(levels), *counts.shape[1:-1], 4))


def solve_terms(terms):
    """Select the signed root continuous at zero source curvature."""
    constant, slope, curve, variance = terms.reshape(-1, 4).sum(axis=0)
    discriminant = slope**2 - 4 * curve * constant
    if not np.isfinite(terms).all() or slope <= 0 or discriminant <= 0 or variance <= 0:
        raise ValueError("Insufficient source contrast or no stable root.")
    scale = 2 * constant / (slope + np.sqrt(discriminant))
    return dict(scale=scale, linear=constant/slope, null_sigma=np.sqrt(variance)/slope,
                score=constant, information=slope, curvature=curve, null_variance=variance)


def background_margins(counts, model, sectors, scale):
    """Estimate a nonnegative detector map for each group at a fitted amplitude.

    Clip negative margins and renormalize each to the remaining plane count.
    The signed diagnostic is kept separate from this physical prediction.
    """
    if not np.isfinite(scale):
        raise ValueError("Amplitude must be finite.")
    result = np.empty_like(counts, dtype=float)
    for sector in np.unique(sectors):
        group = np.flatnonzero(sectors == sector)
        residual = counts[group] - max(0., scale) * model[group].astype(float)
        total = np.maximum(0., residual.sum(axis=(0, -1), keepdims=True))

        def positive_marginal(axis):
            margin = np.maximum(0., residual.sum(axis=axis, keepdims=True))
            norm = margin.sum(axis=(0, -1), keepdims=True)
            return np.divide(margin, norm, out=np.zeros_like(margin), where=norm > 0)

        result[group] = total * positive_marginal(-1) * positive_marginal(0)
    return result
