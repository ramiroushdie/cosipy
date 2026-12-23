"""Estimate the uncertainty in bright-source spillover using source-free contrasts."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from mock_fit import observations
from mock_variable import ALL
from neighbor_spectra import NEIGHBOR, TARGET, TRANSIENT, estimate
from response_sensitivity import weighted_blocks
from scatter_fit import OTHERS, expand, partition, sliced, split_matrix


PATTERNS = ("shared", "energy", "independent")


def error_modes(matrix, fraction, pattern):
    """Share response errors across the observation, within energy, or within a cell."""
    if (matrix.ndim != 3 or matrix.shape[1] <= len(OTHERS) or matrix.shape[2] != len(ALL)
            or not np.isfinite(matrix).all() or not 0. < fraction <= 1. or pattern not in PATTERNS):
        raise ValueError("Invalid expanded response, exposure or correlation pattern.")
    cross = fraction*matrix[:, :, [NEIGHBOR, TRANSIENT]]
    cross[:, :len(OTHERS)] = 0.
    if pattern == "shared":
        return cross.reshape(-1, 2)
    if pattern == "energy":
        n = len(cross)
        result = cross[:, :, None, :] * np.eye(n)[:, None, :, None]
        return result.reshape(-1, n*2)
    amplitude = np.linalg.norm(cross.reshape(-1, 2), axis=1)
    return np.diag(amplitude)[:, amplitude > 0.]


def restricted_profile(y, x, extra, grid):
    """Twice the change in Gaussian restricted negative log likelihood versus zero width."""
    if (x.ndim != 2 or y.shape != (len(x),) or extra.ndim != 2 or len(extra) != len(x)
            or len(x) <= x.shape[1] or np.linalg.matrix_rank(x) != x.shape[1]
            or grid.ndim != 1 or (grid < 0.).any() or not len(grid)
            or not all(np.isfinite(a).all() for a in (y, x, extra, grid))):
        raise ValueError("Need finite inputs and identifiable sources with residual degrees of freedom.")
    # The orthogonal complement removes every fitted source amplitude.
    q, _ = np.linalg.qr(x, mode="complete")
    null = q[:, x.shape[1]:]
    directions = null.T @ extra
    eigen, rotation = np.linalg.eigh(directions @ directions.T)
    scaled = grid[:, None]**2*np.maximum(eigen, 0.)
    residual = rotation.T @ (null.T @ y)
    return (np.log1p(scaled) - residual**2*scaled/(1.+scaled)).sum(axis=1)


def robust_target(x, extra, width, target):
    """Minimize variance in the whitened scores with exact unit response to the target."""
    if not 0 <= target < x.shape[1] or not np.isfinite(width) or width < 0.:
        raise ValueError("Invalid target or response width.")
    norms = np.linalg.norm(x, axis=0)
    if (norms <= 0.).any() or np.linalg.cond(x/norms) > 1.e7 or len(x) < len(norms):
        raise ValueError("Cannot identify the source responses.")
    normalized = x/norms
    profiles = width*extra
    precision = np.linalg.solve(np.eye(len(x)) + profiles @ profiles.T, normalized)
    weights = np.linalg.solve(normalized.T @ precision, precision.T)[target]/norms[target]
    np.testing.assert_allclose(weights @ x, np.eye(len(norms))[target], atol=1.e-9)
    return weights


def optimize(folder, cache, label):
    score, design, _, cov = observations(folder, "pointing", ALL)
    split, cross = sliced(cache, label)
    angular = np.load(cache/"project.npz")[label]
    fraction = .8 if label == "train" else 1.
    grid = np.linspace(0., 1., 101)
    results, profiles = [], []
    for sectors in (3, 6, 30):
        groups = partition(cross[:, :, TARGET], sectors)
        s, covariance = expand((score, cov), (split, cross), groups)
        matrix = split_matrix(design, angular, groups)
        y, x, transform, _ = weighted_blocks(s, matrix, covariance)
        models = []
        for pattern in PATTERNS:
            extra = transform @ error_modes(matrix, fraction, pattern)
            curve = restricted_profile(y, x, extra, grid)
            i = int(curve.argmin())
            profiles.extend(dict(sample=label, sectors=sectors, pattern=pattern, width=w, delta=d)
                            for w, d in zip(grid, curve))
            if pattern == PATTERNS[0]:
                models.append(("fixed", 0., 0., extra))
            models.append((pattern, grid[i], curve[i], extra))
        best = min(models, key=lambda row: row[2])[0]
        for name, width, delta, extra in models:
            weight = robust_target(x, extra, width, TARGET)
            mapping = (weight @ transform).reshape(1, *s.shape)
            scale, noise = estimate(mapping, s, covariance, fraction)
            response = width*np.linalg.norm(weight @ extra)/fraction
            np.testing.assert_allclose(noise, np.linalg.norm(weight)/fraction)
            row = dict(sample=label, sectors=sectors, pattern=name, selected=name == best, width=width,
                       delta=delta, scale=scale, noise=noise, response=response, combined=np.hypot(noise, response))
            results.append((row, groups, mapping))
    return results, profiles

def compare(full, train, cache):
    training, train_profile = optimize(train, cache, "train")
    complete, full_profile = optimize(full, cache, "full")
    test = sliced(train, "limited_unseen")
    held = sliced(cache, "test")
    rows = []
    for row, groups, mapping in training:
        s, v = expand(test, held, groups)
        scale, noise = estimate(mapping, s, v, .2)
        rows.append(dict(row, heldout=scale, heldout_noise=noise))
    catalog = np.load(full/"limited_catalog.npz")
    names = [k.split("_3months")[0] for k in catalog["names"]]
    components = catalog["scores"][:, :, [names.index(k) for k in ALL]]
    separate = np.load(cache/"components.npz")
    np.testing.assert_array_equal(separate["names"], ALL)
    for row, groups, mapping in complete:
        parts = split_matrix(components, separate["scores"], groups)
        values = np.einsum("et,etk->k", mapping[0], parts)
        rows.append(dict(row, x3=values[TARGET], x1=values[NEIGHBOR], maxi=values[TRANSIENT],
                         crab=values[0], source_off=row["scale"]-values[TARGET]))
    data = pd.DataFrame(rows)
    baseline = pd.read_csv(cache/"scatter.csv")
    check = baseline[(baseline.model == "fixed") & (baseline.sectors != 1)]
    for subset, col in (("full", "scale"), ("train", "train")):
        reference = data[(data.pattern == "fixed") & (data["sample"] == subset)]
        np.testing.assert_allclose(reference.scale, check[col])
    data.to_csv(cache/"response_variance.csv", index=False)
    pd.DataFrame(train_profile+full_profile).to_csv(cache/"variance_profiles.csv", index=False)
    print(data[data.selected | (data.pattern == "fixed")].round(4).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("full", "train", "cache"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    compare(args.full, args.train, args.cache)


if __name__ == "__main__":
    main()
