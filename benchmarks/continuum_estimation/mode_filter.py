"""Estimate signed source amplitudes after removing smooth and shared angular modes."""

from functools import lru_cache

import healpy as hp
import numpy as np
from scipy.linalg import eigh
from scipy.special import sph_harm_y


@lru_cache(maxsize=10)
def sky_basis(pixels, degree):
    """Orthonormalize real spherical harmonics on the discrete RING grid."""
    nside = hp.npix2nside(pixels)
    if not 0 <= degree < 3 * nside:
        raise ValueError("Choose a degree supported by the HEALPix grid.")
    theta, phi = hp.pix2ang(nside, np.arange(pixels))
    modes = []
    for order in range(degree + 1):
        for m in range(order + 1):
            mode = sph_harm_y(order, m, theta, phi)
            modes.append(mode.real)
            if m:
                modes.append(mode.imag)
    return np.linalg.qr(np.stack(modes, axis=1))[0]


def project_modes(counts, templates, degree=6, rank=8):
    """Profile smooth per-plane emission and rank shared patterns by least squares.

    Each measurement plane gets one noise scale from its observed counts.
    Amplitudes are signed to expose offsets on background-only draws. A
    negative amplitude is a diagnostic, not a physical negative source.
    """
    if counts.ndim != 3 or templates.ndim != 4 or templates.shape[1:] != counts.shape:
        raise ValueError("Stack source templates on a leading axis before fitting.")
    for array in (counts, templates):
        if not np.isfinite(array).all() or (array < 0).any():
            raise ValueError("Inputs must be finite and nonnegative.")
    data = counts.reshape(-1, counts.shape[-1])
    modes = sky_basis(data.shape[1], degree)
    if not 0 <= rank < min(len(data), data.shape[1] - modes.shape[1]):
        raise ValueError("Too many shared angular patterns.")
    noise = np.sqrt(np.maximum(data.mean(1, keepdims=True), 1.))

    def high_pass(values):
        return (values - (values @ modes) @ modes.T) / noise

    y = high_pass(data)
    signals = high_pass(templates.reshape(len(templates), *data.shape))
    amplitudes = np.zeros(len(templates))
    for iteration in range(30):
        residual = y - np.tensordot(amplitudes, signals, axes=1)
        design = signals
        if rank:
            # Remove the tangent space of both fitted factors from the score.
            _, left = eigh(residual @ residual.T, subset_by_index=(len(data)-rank, len(data)-1))
            right = np.linalg.qr((left.T @ residual).T)[0]
            residual = residual - left @ (left.T @ residual)
            design = signals - left @ (left.T @ signals)
            design = design - (design @ right) @ right.T
        matrix = design.reshape(len(signals), -1)
        info = matrix @ matrix.T
        if np.linalg.cond(info) > 1e10 or np.any(np.diag(info) < 1e-16):
            raise ValueError("Source templates cannot be separated after projection.")
        step = np.linalg.solve(info, matrix @ residual.ravel())
        if np.max(np.abs(step)) < 1e-6:
            sky = data - np.tensordot(amplitudes, templates, axes=1).reshape(data.shape)
            background = (sky - noise * residual).reshape(counts.shape)
            return dict(scale=amplitudes, background=background, factors=(left, right) if rank else None,
                        covariance=np.linalg.inv(info),
                        residual=residual, design=design, iterations=iteration + 1)
        amplitudes += step
    raise RuntimeError("Angular projection did not converge.")
