"""Compare bilinear and spherical harmonic integration along a DC4 pointing path."""

import healpy as hp
import numpy as np


def _real_modes(theta, phi, degree):
    """Generate cosine and sine modes in degree order using a Legendre recurrence.

    Scale each column on the response grid before taking the pseudoinverse.
    This avoids storing an interval by coefficient matrix for the full mission.
    """
    x = np.cos(theta)
    sine = np.sin(theta)
    diagonal = np.ones_like(x)
    for m in range(degree + 1):
        if m:
            diagonal = -(2*m-1)*sine*diagonal
        cosine_m = np.cos(m*phi)
        sine_m = np.sin(m*phi)
        previous, term = np.zeros_like(x), diagonal
        for ell in range(m, degree+1):
            if not m:
                yield ell*ell, term
            else:
                yield ell*ell+2*m-1, term*cosine_m
                yield ell*ell+2*m, term*sine_m
            previous, term = term, ((2*ell+1)*x*term - (ell+m)*previous)/(ell+1-m)


def harmonic_exposure(groups, path, pixels, degree):
    """Integrate modes at the actual incidence angles, then fit them to pixel centers.

    This gives a signed quadrature for linear source contrasts. A pixel's
    coefficient can be negative. Use nonnegative physical rates for any
    Poisson likelihood, source subtraction, or simulated data generation.
    """
    side = hp.npix2nside(pixels)
    if not isinstance(degree, (int, np.integer)) or not 0 <= degree < min(3*side, 32):
        raise ValueError("Use an angular degree supported by the response.")
    groups = np.asarray(groups)
    values = [np.asarray(path[key], dtype=float) for key in ("theta", "phi", "visible")]
    theta, phi, seconds = values
    if (groups.ndim != 1 or not np.issubdtype(groups.dtype, np.integer)
            or any(x.shape != groups.shape or not np.isfinite(x).all() for x in values)
            or (groups < -1).any() or (seconds < 0.).any() or (theta < 0.).any()
            or (theta > np.pi).any() or ((groups < 0) & (seconds > 0)).any()
            or not np.any(seconds > 0)):
        raise ValueError("Expected valid incidence angles and visible live intervals.")
    use = seconds > 0
    live = seconds[use]
    row = groups[use]
    n = int(groups.max())+1
    if n > len(groups) or not np.array_equal(np.unique(groups[groups >= 0]), np.arange(n)):
        raise ValueError("Pointing rows must be consecutive.")
    grid_theta, grid_phi = hp.pix2ang(side, np.arange(pixels))
    design = np.empty((pixels, (degree+1)**2))
    path_sum = np.empty((n, design.shape[1]))
    for index, column in _real_modes(np.r_[grid_theta, theta[use]], np.r_[grid_phi, phi[use]], degree):
        norm = np.linalg.norm(column[:pixels])
        if norm < 1.e-12:
            raise ValueError("Response grid cannot resolve the requested modes.")
        design[:, index] = column[:pixels]/norm
        path_sum[:, index] = np.bincount(row, live*column[pixels:], minlength=n)/norm
    if np.linalg.cond(design) > 1.e6:
        raise ValueError("Ill-conditioned sampling of the incident angular basis.")
    exposure = path_sum @ np.linalg.pinv(design)
    np.testing.assert_allclose(exposure @ design, path_sum, rtol=1.e-9, atol=1.e-7)
    np.testing.assert_allclose(exposure.sum(axis=1), np.bincount(row, live, minlength=n),
                               rtol=1.e-9, atol=1.e-7)
    return exposure


def projected_terms(weights, exposure, rates):
    """Project a signed exposure separately in each measured-energy bin."""
    if (rates.ndim != 4 or weights.shape[1:] != rates.shape[1:]
            or exposure.shape != (len(weights), len(rates)) or not np.isfinite(exposure).all()):
        raise ValueError("The exposure must connect pointing groups to response pixels.")
    matrix = exposure.astype(np.float32)
    terms = np.zeros(weights.shape[1])
    for e in range(weights.shape[1]):
        if not np.any(weights[:, e]):
            continue
        prediction = (matrix @ rates[:, e].reshape(len(rates), -1)).reshape(weights[:, e].shape)
        terms[e] = np.einsum("gpi,gpi->", weights[:, e], prediction, dtype=float)
    return terms
