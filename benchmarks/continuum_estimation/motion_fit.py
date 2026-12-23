"""Estimate the continuum amplitude from the movement of a source across the detector."""

import numpy as np

from mode_filter import sky_basis


def _margins(data, source, scale):
    """Form nonnegative pointing and direction margins after source subtraction."""
    rows = np.maximum(0., data.sum(2, keepdims=True) - scale * source.sum(2, keepdims=True))
    cols = np.maximum(0., data.sum(1, keepdims=True) - scale * source.sum(1, keepdims=True))
    return rows, cols


def _templates(data, source, fractions, basis, sizes, scale, shrink, prior):
    """Remove two nuisance spaces in a plane of pointing groups by local direction.

    Each detector pixel can have its own level at the common pointing rates.
    Each pointing can modulate the average directional distribution by smooth
    spherical modes. Row and column projections commute in the weighted space.
    """
    rows, cols = _margins(data, source, scale)
    mean = cols.mean(axis=-1, keepdims=True)
    spatial = (1. - shrink) * cols + shrink * mean + prior
    noise = np.sqrt(fractions * spatial)
    rates = rows / np.sqrt(fractions)
    rates /= np.maximum(np.linalg.norm(rates, axis=1, keepdims=True), 1.e-20)
    angular = (cols / np.sqrt(spatial)).transpose(0, 2, 1) * basis[None, :, :]
    modes = np.linalg.qr(angular, mode="reduced")[0]
    design = source / noise
    design -= rates * (rates * design).sum(axis=1, keepdims=True)
    # Each degree is a prefix of the same ordered orthogonal basis.
    for size in sizes:
        block = modes[:, :, :size]
        projected = design - (design @ block) @ block.transpose(0, 2, 1)
        supported = (cols > 0).sum(axis=2, keepdims=True) > size
        supported &= (rows > 0).sum(axis=1, keepdims=True) > 1
        yield (projected / noise) * supported


def plane_scores(data, signal, fractions, basis, sizes, scale=0., shrink=.1, prior=1., window=False):
    """Evaluate related projections and their covariance on one energy block."""
    if (not np.isfinite(data).all() or not np.isfinite(signal).all()
            or (data < 0).any() or (signal < 0).any()):
        raise ValueError("Counts and source templates must be finite and nonnegative.")
    weights = list(_templates(data, signal, fractions, basis, sizes, scale, shrink, prior))
    if window:
        if len(sizes) != 2 or sizes[0] >= sizes[1]:
            raise ValueError("A harmonic window needs two increasing degrees.")
        # Keep only the angular subspace gained between the two projections.
        # Drop planes that cannot support the complete upper basis.
        _, cols = _margins(data, signal, scale)
        valid = (cols > 0).sum(axis=2, keepdims=True) > sizes[1]
        weights = [(weights[0]-weights[1])*valid]
    n = len(weights)
    stats = np.empty((len(data), n, 2+n))
    for k, w in enumerate(weights):
        stats[:, k, 0] = np.einsum("pgi,pgi->p", w, data)
        stats[:, k, 1] = np.einsum("pgi,pgi->p", w, signal)
        for j in range(k+1):
            cov = np.einsum("pgi,pgi,pgi->p", w, weights[j], data)
            stats[:, k, 2+j] = stats[:, j, 2+k] = cov
    return stats, weights


def combine_scores(stats):
    """Average signed amplitudes. Carry the cross terms from shared photons."""
    score, info = stats[:, :, :, :2].sum(axis=(0, 1)).T
    if not np.isfinite(stats).all() or (info <= 1.e-15).any():
        raise ValueError("No identifiable source motion on the selected grid.")
    coefficients = 1. / (len(info) * info)
    terms = np.stack([stats[:, :, :, 0] @ coefficients, stats[:, :, :, 1] @ coefficients,
                      (stats[:, :, :, 2:] @ coefficients) @ coefficients], axis=2)
    variance = terms[:, :, 2].sum()
    if variance <= 0:
        raise ValueError("No measurable variance on the selected grid.")
    fit = dict(scale=score @ coefficients, noise=np.sqrt(variance), terms=terms,
               estimates=score/info)
    return fit, coefficients


def motion_score(counts, template, seconds, *, degree=(6, 8), scale=0., start=0,
                 shrink=.1, prior=1., return_weights=False, window=False):
    """Return a signed amplitude and a plug-in estimate of counting noise.

    Axes are pointing group, measured energy, Phi and local PsiChi. With a
    sequence of degrees the fit averages their unit-response estimates.
    With window=True, retain modes above the first degree through the second.
    No simulated background or source events enter this function.
    """
    seconds = np.asarray(seconds, dtype=float)
    if (counts.ndim != 4 or counts.shape != template.shape or seconds.shape != (len(counts),)
            or not np.isfinite(seconds).all() or (seconds <= 0).any() or len(counts) < 2):
        raise ValueError("Expected matching 4D cubes and positive time per pointing.")
    if (not isinstance(start, (int, np.integer)) or not 0 <= start < counts.shape[1]
            or not 0 <= shrink <= 1 or not np.isfinite(prior) or prior <= 0
            or not np.isfinite(scale) or scale < 0):
        raise ValueError("Invalid energy selection, trial amplitude or variance weights.")
    degrees = np.atleast_1d(degree)
    if (degrees.ndim != 1 or not len(degrees) or not np.issubdtype(degrees.dtype, np.integer)
            or (degrees < 0).any() or len(np.unique(degrees)) != len(degrees)):
        raise ValueError("Use distinct nonnegative integer harmonic degrees.")
    sizes = (degrees+1)**2
    fractions = seconds[None, :, None] / seconds.sum()
    basis = sky_basis(counts.shape[-1], int(degrees.max()))
    n = 1 if window else len(sizes)
    stats = np.zeros((*counts.shape[1:3], n, 2+n))
    weights = [np.zeros_like(counts, dtype=float) for _ in range(n)] if return_weights else []
    for energy in range(start, counts.shape[1]):
        data, signal = (a[:, energy].transpose(1, 0, 2).astype(float, copy=False)
                        for a in (counts, template))
        stats[energy], planes = plane_scores(data, signal, fractions, basis, sizes,
                                             scale, shrink, prior, window)
        for storage, block in zip(weights, planes):
            storage[:, energy] = block.transpose(1, 0, 2)
        del planes
    fit, coefficients = combine_scores(stats)
    if return_weights:
        for storage, coefficient in zip(weights, coefficients):
            storage *= coefficient
        for storage in weights[1:]:
            weights[0] += storage
        fit["weights"] = weights[0]
    return fit


def _smooth_map(residual, fractions, basis, strength, pseudocount):
    """Fit nonnegative detector rates, preserving each residual plane total."""
    rows = np.maximum(0., residual.sum(axis=-1, keepdims=True))
    cols = np.maximum(0., residual.sum(axis=1, keepdims=True))
    total = np.maximum(0., residual.sum(axis=(1, 2), keepdims=True))
    # The pseudocount redistributes existing mass. It never adds events.
    base = cols + pseudocount
    base /= base.sum(axis=-1, keepdims=True)
    row_mass = rows + pseudocount * fractions
    row_mass *= total / row_mass.sum(axis=1, keepdims=True)
    if basis.shape[1] == 1:
        return row_mass * base
    # Center the nonconstant modes in the empirical direction distribution.
    # The normal equations below fit their fractional modulation in each row.
    modes = basis[:, 1:]
    centered = modes[None, :, :] - base @ modes
    gram = centered.transpose(0, 2, 1) @ (base.transpose(0, 2, 1) * centered)
    moments = residual @ centered
    coefficients = np.linalg.solve(gram, moments.transpose(0, 2, 1)).transpose(0, 2, 1)
    coefficients /= rows + strength
    factors = 1. + coefficients @ centered.transpose(0, 2, 1)
    np.maximum(factors, 1.e-8, out=factors)
    factors *= base
    factors /= factors.sum(axis=-1, keepdims=True)
    return factors * row_mass


def background_planes(counts, template, seconds, scale, *, degree=6, strength=300., pseudocount=.5):
    """Yield a background prediction per measured energy in detector coordinates.

    Each returned block has axes (pointing group, Phi, PsiChi). The signed
    amplitude is useful for checking empty fields. A physical prediction
    subtracts at most the positive part of that amplitude.
    """
    seconds = np.asarray(seconds, dtype=float)
    if (counts.ndim != 4 or counts.shape != template.shape or seconds.shape != (len(counts),)
            or not np.isfinite(seconds).all() or (seconds <= 0).any()):
        raise ValueError("Expected equal cubes and positive exposure per group.")
    if not np.isfinite([scale, strength, pseudocount]).all() or strength <= 0 or pseudocount <= 0:
        raise ValueError("Use finite scales and positive smoothing strengths.")
    basis = sky_basis(counts.shape[-1], degree)
    fractions = seconds[None, :, None] / seconds.sum()
    for energy in range(counts.shape[1]):
        observed = counts[:, energy]
        source = template[:, energy]
        if (not np.isfinite(observed).all() or not np.isfinite(source).all()
                or (observed < 0).any() or (source < 0).any()):
            raise ValueError("Expected finite nonnegative counts and rates.")
        residual = observed.astype(float) - max(0., scale) * source.astype(float)
        fitted = _smooth_map(residual.transpose(1, 0, 2), fractions, basis, strength, pseudocount)
        yield fitted.transpose(1, 0, 2)
