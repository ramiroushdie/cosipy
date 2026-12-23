"""Reversible HEALPix filters for detector direction and pointing margins."""

import healpy as hp
import numpy as np
from scipy import sparse


def transition(pixels, reference, nside, *, nested):
    """Return a column stochastic walk on the observed part of the sphere.

    Each undirected edge carries probability flow proportional to the smaller
    reference mass of its endpoints. Rejected moves stay at the origin.
    Pixel -1 denotes the separate, isolated group for occulted intervals.
    """
    pixels = np.asarray(pixels)
    mass = np.asarray(reference, dtype=float)
    if (not hp.isnsideok(nside, nest=nested) or pixels.ndim != 1 or not len(pixels)
            or not np.issubdtype(pixels.dtype, np.integer) or mass.shape != pixels.shape
            or np.unique(pixels).size != len(pixels) or not np.isfinite(mass).all()
            or (mass <= 0).any() or (pixels < -1).any() or (pixels >= hp.nside2npix(nside)).any()):
        raise ValueError("Use unique HEALPix pixels and a positive reference mass per group.")
    valid = np.flatnonzero(pixels >= 0)
    if len(valid) < 2:
        return sparse.eye(len(pixels), format="csr")
    lookup = np.full(hp.nside2npix(nside), -1, dtype=int)
    lookup[pixels[valid]] = valid
    neighbors = hp.get_all_neighbours(nside, pixels[valid], nest=nested)
    rows = np.where(neighbors < 0, -1, lookup[neighbors])
    cols = np.broadcast_to(valid, rows.shape)
    included = rows >= 0
    edges = sparse.coo_matrix((np.ones(included.sum()), (rows[included], cols[included])),
                               shape=(len(pixels), len(pixels))).tocsr()
    edges = edges.maximum(edges.T).tocoo()
    degree = max(1, np.max(edges.sum(axis=0)))
    edges.data = np.minimum(1., mass[edges.row]/mass[edges.col])/degree
    edges = edges.tocsr()
    staying = np.maximum(0., 1.-np.asarray(edges.sum(axis=0)).ravel())
    walk = edges+sparse.diags(staying)
    np.testing.assert_allclose(walk @ mass, mass, rtol=1.e-12)
    np.testing.assert_allclose(walk.sum(axis=0), 1., rtol=1.e-12)
    return walk


def graph_walks(keys, seconds, size, nside):
    """Use NESTED pointing IDs and RING detector pixels, with one azimuth sector."""
    keys = np.asarray(keys)
    if keys.shape != (len(seconds), 2) or np.any(keys[:, 0] != 0):
        raise ValueError("Expected a single sector and one pointing pixel per group.")
    pointing = transition(keys[:, 1], seconds, nside, nested=True)
    direction = transition(np.arange(size), np.ones(size), hp.npix2nside(size), nested=False)
    return pointing, direction


def walk_predictions(hist, prior, walk):
    """Yield deleted and complete estimates for 1, 2 and 4 steps.

    A count can return to the original pixel by more than one path. The
    diagonal of each power gives the full amount to remove from its score.
    Fractional margins use the same clipped deletion as the unsmoothed fit.
    """
    prior = np.asarray(prior, dtype=float)
    if (walk.shape != (len(prior), len(prior)) or hist.shape[-1] != len(prior)
            or not np.isfinite(walk.data).all() or (walk.data < 0.).any()
            or not np.allclose(walk.sum(axis=0), 1.) or not np.allclose(walk @ prior, prior)):
        raise ValueError("The graph must preserve mass and the specified reference.")
    flat = hist.reshape(-1, len(prior)).T
    deletion = np.minimum(hist, 1.)
    total = hist.sum(axis=-1, keepdims=True)
    for step in (1, 2, 4):
        if step > 1:
            walk = walk @ walk
        smoothed = (walk @ flat).T.reshape(hist.shape)
        removed = deletion * walk.diagonal()
        deleted = (np.maximum(smoothed-removed, 0.)+prior)/(total-deletion+1.)
        yield deleted, (smoothed+prior)/(total+1.)
