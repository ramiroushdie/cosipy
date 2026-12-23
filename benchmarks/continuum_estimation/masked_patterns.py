"""Complete the mask with angular patterns learned from the visible counts."""

import numpy as np


def complete_patterns(counts, hidden, rank, iterations=30):
    """Alternate rank truncation and restoration of the visible cells.

    Stack measured energy and scatter angle along the rows. Center each row
    on its visible mean and scale by its expected Poisson noise. The initial
    value in a hole is the row mean. Empty planes remain at zero.
    """
    if counts.shape != hidden.shape or hidden.dtype != bool or counts.ndim < 2:
        raise ValueError("Expected one Boolean mask value per cell.")
    visible = ~hidden.reshape(-1, counts.shape[-1])
    if not 1 <= rank < min(visible.shape) or iterations < 1:
        raise ValueError("Use a positive, reduced rank and at least one iteration.")
    data = np.where(visible, counts.reshape(visible.shape), 0.)
    if not np.isfinite(data).all() or (data < 0).any():
        raise ValueError("Visible counts must be finite and nonnegative.")
    level = data.sum(axis=1, keepdims=True) / np.maximum(visible.sum(axis=1, keepdims=True), 1)
    noise = np.sqrt(np.maximum(level, 1))
    observed = np.where(visible, (data - level) / noise, 0.)
    filled = observed
    for _ in range(iterations):
        # The plane covariance is smaller than the full sky covariance.
        _, vectors = np.linalg.eigh(filled @ filled.T)
        basis = vectors[:, -rank:]
        projection = basis @ (basis.T @ filled)
        filled = np.where(visible, observed, projection)
    prediction = np.maximum(level + noise * filled, 0.)
    return np.where(visible, data, prediction).reshape(counts.shape)
