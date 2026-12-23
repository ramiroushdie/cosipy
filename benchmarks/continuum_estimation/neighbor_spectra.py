"""Separate spectral assumptions from a source's cross response in Cygnus."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from mock_fit import observations
from mock_project import METHODS
from mock_score import FIRST_ENERGY
from mock_unseen import apply_operator, operator
from mock_variable import ALL


TARGET = ALL.index("cygX3")
NEIGHBOR = ALL.index("cygX1_hard")
TRANSIENT = ALL.index("MAXIJ1820")
CASES = {
    "fixed": (),
    "X1": (NEIGHBOR,),
    "X1_MAXI": (NEIGHBOR, TRANSIENT),
    "all_neighbors": tuple(i for i in range(len(ALL)) if i != TARGET),
}


def free_neighbors(matrix, target, indices):
    """Replace selected columns by disjoint measured-energy blocks. Put the target first."""
    if (matrix.ndim != 3 or not np.isfinite(matrix).all() or not 0 <= target < matrix.shape[2]
            or target in indices or len(indices) != len(set(indices))
            or any(not 0 <= i < matrix.shape[2] for i in indices)):
        raise ValueError("Choose distinct neighbors and a separate target.")
    keep = [target] + [i for i in range(matrix.shape[2]) if i != target and i not in indices]
    columns = [matrix[:, :, keep]]
    for j in indices:
        for e in range(len(matrix)):
            if np.any(matrix[e, :, j]):
                block = np.zeros((*matrix.shape[:2], 1))
                block[e, :, 0] = matrix[e, :, j]
                columns.append(block)
    return np.concatenate(columns, axis=2)


def solve(score, matrix, covariance, first, target, indices):
    """Fit the target with one nominal spectral shape, keeping only the requested bins."""
    if not 0 <= first < len(score):
        raise ValueError("Measured-energy cut is outside the available bins.")
    design = free_neighbors(matrix[first:], target, indices)
    transform = operator(score[first:], design, covariance[first:])
    weight = np.zeros_like(score, dtype=float)
    weight[first:] = transform[0]
    response = np.einsum("et,etk->k", weight, matrix)
    np.testing.assert_allclose(response, np.eye(matrix.shape[-1])[target], atol=1.e-8)
    nuisance = np.einsum("et,etk->ek", weight, matrix)
    if indices:
        np.testing.assert_allclose(nuisance[:, list(indices)], 0., atol=1.e-8)
    return weight[None], design.shape[-1]


def estimate(transform, values, covariance, fraction):
    """Apply a frozen transform to an observation at the specified exposure."""
    result, cov = apply_operator(transform, values, covariance, fraction)
    return float(result[0]), float(np.sqrt(cov[0, 0]))


def measure(folder, method, fraction):
    """Complete the estimates before opening either the held-out or labeled events."""
    scores, matrix, _, covariance = observations(folder, method, ALL)
    rows, weights = [], []
    for first in (FIRST_ENERGY, 6):
        for name, indices in CASES.items():
            transform, size = solve(scores, matrix, covariance, first, TARGET, indices)
            scale, noise = estimate(transform, scores, covariance, fraction)
            if not indices:
                baseline = noise
                if first == FIRST_ENERGY:
                    old = np.load(folder/"fits"/f"{method}_10_fixed.npz")
                    np.testing.assert_allclose(old["fraction"], fraction)
                    np.testing.assert_allclose(scale*fraction, old["scale"][TARGET])
                    np.testing.assert_allclose(noise*fraction, np.sqrt(old["covariance"][TARGET, TARGET]))
            if noise < baseline*(1.-1.e-8):
                raise ValueError("Nested noise check failed.")
            weights.append(transform)
            rows.append(dict(method=method, first=first, model=name, coefficients=size,
                             scale=scale, noise=noise, inflation=noise/baseline))
    return rows, weights, matrix


def compare(full, training, output):
    results, diagnostics = [], []
    output.mkdir(parents=True, exist_ok=True)
    for method in METHODS:
        key = "frozen" if method == "frozen" else "limited"
        fits, full_weights, matrix = measure(full, method, 1.)
        train, train_weights, _ = measure(training, method, .8)
        test = np.load(training/f"{key}_unseen.npz")
        np.testing.assert_array_equal(test["names"], ALL)
        catalog = np.load(full/f"{key}_catalog.npz")
        labels = [n.split("_3months")[0] for n in catalog["names"]]
        parts = catalog["scores"][:, :, [labels.index(n) for n in ALL]]
        for e in range(FIRST_ENERGY, len(matrix)):
            for neighbor in (NEIGHBOR, TRANSIENT, 0, TARGET):
                diagnostics.append(dict(method=method, energy=e, source=ALL[neighbor],
                                        self_model=matrix[e, neighbor, neighbor],
                                        self_events=parts[e, neighbor, neighbor],
                                        cross_model=matrix[e, TARGET, neighbor],
                                        cross_events=parts[e, TARGET, neighbor]))
        for row, weight, subset, held in zip(fits, full_weights, train, train_weights):
            check, noise = estimate(held, test["scores"], test["covariance"], .2)
            contrib = np.einsum("et,etk->k", weight[0], parts)
            row.update(train=subset["scale"], train_noise=subset["noise"], heldout=check,
                       heldout_noise=noise, x3=contrib[TARGET], x1=contrib[NEIGHBOR],
                       maxi=contrib[TRANSIENT], crab=contrib[0], remaining=row["scale"]-contrib.sum(),
                       source_off=row["scale"]-contrib[TARGET])
            results.append(row)
    table = pd.DataFrame(results)
    table.to_csv(output/"neighbors.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(output/"cross_energy.csv", index=False)
    print(table[["method", "first", "model", "scale", "noise", "train", "heldout",
                 "heldout_noise", "x3", "x1", "maxi"]].round(3).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("full", "training", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    compare(args.full, args.training, args.output)


if __name__ == "__main__":
    main()
