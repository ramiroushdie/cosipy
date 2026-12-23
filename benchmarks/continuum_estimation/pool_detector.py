"""Pool noisy background margins across related energy and scatter-angle planes."""

import numpy as np

from mode_filter import sky_basis


VARIANTS = ("pooled", "wider", "graph", "both")


def build_margins(training, response, info, scale, variant):
    """Fit a map with training data and metadata only."""
    if variant not in VARIANTS:
        raise ValueError("Unknown margin model.")
    walks = (None, None)
    if variant in ("graph", "both"):
        from graph_pool import graph_walks

        if "keys" not in info or "nside" not in info:
            raise ValueError("Graph pooling needs pointing keys and NSIDE.")
        walks = graph_walks(info["keys"], info["seconds"], training.shape[-1], int(info["nside"]))
    return pooled_margins(training, response, info["seconds"], scale,
                          walks=walks, extended=variant in ("wider", "both"))


def _normalize(values):
    return values / values.sum(axis=-1, keepdims=True)


def nearby(histogram, axis):
    """Return the sum of adjacent planes, excluding the target and both wraparounds."""
    neighbor = np.zeros_like(histogram)
    groups = np.moveaxis(histogram, axis, 0)
    result = np.moveaxis(neighbor, axis, 0)
    result[1:] += groups[:-1]
    result[:-1] += groups[1:]
    return neighbor


def fit_mixture(hist, predictions, iterations=24):
    """Maximize the penalized predictive log likelihood on each simplex.

    The Newton direction is constrained to sum to zero. The half-unit
    log penalty keeps all candidates eligible in low-count planes.
    """
    shape = (*hist.shape[:2], predictions.shape[2], 1)
    weights = np.full(shape, 1./shape[2])
    eye = np.eye(shape[2])

    def objective(w):
        predicted = (w*predictions).sum(axis=2)
        return (hist*np.log(predicted)).sum(axis=-1) + .5*np.log(w).sum(axis=(-2, -1))

    current = objective(weights)
    for _ in range(iterations):
        prob = (weights * predictions).sum(axis=2)
        design = predictions * (np.sqrt(hist) / prob)[:, :, None, :]
        hessian = design @ design.swapaxes(-1, -2) + eye * (.5/weights**2)
        # H w equals the unconstrained score for this log-mixture model.
        v = np.linalg.solve(hessian, np.ones_like(weights))
        delta = weights - v / v.sum(axis=2, keepdims=True)
        if np.abs(delta).max() < 1.e-8:
            break
        step = np.minimum(1., .9 / np.maximum(1.e-30, (-delta/weights).max(axis=(2, 3))))
        for _ in range(20):
            trial = weights + step[:, :, None, None]*delta
            score = objective(trial)
            worse = score < current - 1.e-9
            if not worse.any():
                break
            step[worse] *= .5
        take = score >= current
        weights[take] = trial[take]
        current[take] = score[take]
    return weights


def pooled_distribution(histogram, prior, iterations=24, *, walk=None, extended=False):
    """Mix local and neighboring shapes by a leave-one-count-out log score.

    Each Em, Phi plane gets its own weights. On fractional source-subtracted
    margins the score uses a clipped one-count deletion as an approximation.
    Only the training split enters the histogram or any of the alternatives.
    """
    hist = np.asarray(histogram, dtype=float)
    prior = np.asarray(prior, dtype=float)
    if (hist.ndim != 3 or hist.shape[2:] != prior.shape or np.min(hist) < 0
            or not np.isfinite(hist).all() or not np.isfinite(prior).all()
            or np.min(prior) <= 0 or iterations < 1):
        raise ValueError("Expected nonnegative margins and a positive reference direction.")
    mass = hist.sum(axis=-1, keepdims=True)
    prior = _normalize(prior)
    self_shape = _normalize(hist + prior)
    # Exclude the entire target plane when building broader alternatives.
    neighbors = [nearby(hist, 0), nearby(hist, 1), hist.sum(axis=0, keepdims=True)-hist,
                 hist.sum(axis=(0, 1), keepdims=True)-hist]
    if extended:
        neighbors.extend([hist.sum(axis=1, keepdims=True)-hist, nearby(nearby(hist, 0), 1)])
    alternatives = [_normalize(np.maximum(0., h)+prior) for h in neighbors]
    alternatives.append(np.broadcast_to(prior, hist.shape))
    deleted = (np.maximum(hist-1., 0.) + prior) / (np.maximum(mass-np.minimum(hist, 1.), 0.) + 1.)
    local = [(deleted, self_shape)]
    if walk is not None:
        from graph_pool import walk_predictions

        local.extend(walk_predictions(hist, prior, walk))
    predictions = np.stack([*(pair[0] for pair in local), *alternatives], axis=-2)
    weights = fit_mixture(hist, predictions, iterations)
    for index, (_, complete) in enumerate(local):
        predictions[:, :, index] = complete
    return _normalize((weights * predictions).sum(axis=2)), weights[..., 0]


def pooled_margins(counts, template, seconds, scale, *, walks=(None, None), extended=False):
    """Estimate time and direction distributions without an external background."""
    seconds = np.asarray(seconds, dtype=float)
    if (counts.ndim != 4 or template.shape != counts.shape or seconds.shape != (len(counts),)
            or (seconds <= 0).any() or not np.isfinite(seconds).all() or not np.isfinite(scale)):
        raise ValueError("Invalid detector data or observation times.")
    rows = np.empty((counts.shape[1], counts.shape[2], len(counts)))
    cols = np.empty(counts.shape[1:])
    totals = np.empty(counts.shape[1:3])
    combined = np.zeros((len(counts), counts.shape[-1]))
    for e in range(counts.shape[1]):
        observed, model = counts[:, e], template[:, e]
        if (not np.isfinite(observed).all() or not np.isfinite(model).all()
                or (observed < 0).any() or (model < 0).any()):
            raise ValueError("Invalid counts or response.")
        residual = observed.astype(float) - max(0., scale)*model.astype(float)
        rows[e] = np.maximum(0., residual.sum(axis=-1).T)
        cols[e] = np.maximum(0., residual.sum(axis=0))
        totals[e] = np.maximum(0., residual.sum(axis=(0, 2)))
        combined += residual.sum(axis=1)
    pointing, row_weights = pooled_distribution(rows, seconds, walk=walks[0], extended=extended)
    direction, col_weights = pooled_distribution(
        cols, np.ones(cols.shape[-1]), walk=walks[1], extended=extended)
    return dict(totals=totals, pointing=pointing, direction=direction, combined=combined,
                row_weights=row_weights, col_weights=col_weights)


def shared_pattern(margins, degree, strength):
    """Learn a common change of detector shape at each pointing from all planes."""
    counts = margins["combined"]
    if degree == 0:
        return np.ones_like(counts)
    if not np.isfinite(strength) or strength <= 0:
        raise ValueError("Use a positive amount of shrinkage.")
    rates = margins["totals"][..., None]*margins["pointing"]
    expected = np.einsum("epg,epi->gi", rates, margins["direction"], optimize=True)
    modes = sky_basis(counts.shape[-1], degree)[:, 1:]
    base = _normalize(expected + 1.e-9)
    centered = modes[None, :, :] - (base @ modes)[:, None, :]
    gram = centered.transpose(0, 2, 1) @ (base[:, :, None]*centered)
    residual = np.einsum("gi,gim->gm", counts-expected, centered)
    fit = np.linalg.solve(gram, residual[..., None])[..., 0]
    fit /= expected.sum(axis=1, keepdims=True) + strength
    return np.maximum(1.e-6, 1.+np.einsum("gm,gim->gi", fit, centered))


def pooled_planes(margins, degree=2, strength=30000.):
    """Yield nonnegative predictions with the fitted total per pointing and plane."""
    change = shared_pattern(margins, degree, strength)
    for e, direction in enumerate(margins["direction"]):
        times = (margins["totals"][e, :, None] * margins["pointing"][e]).T
        distribution = _normalize(direction[None, :, :] * change[:, None, :])
        yield times[:, :, None] * distribution
