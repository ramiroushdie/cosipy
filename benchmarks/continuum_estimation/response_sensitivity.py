"""Select a cross-response penalty by leaving out measured-energy score blocks."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from mock_fit import observations, whiten
from mock_project import METHODS
from mock_score import FIRST_ENERGY
from mock_unseen import apply_operator
from mock_variable import ALL


WIDTHS = (0., .03, .05, .1, .15, .2, .3, .5, 1.)
POWERS = (0., .5, 1., 1.5, 2.)
TARGET = ALL.index("cygX3")
BRIGHT = tuple(ALL.index(name) for name in ("cygX1_hard", "MAXIJ1820", "Crab"))


def cross_columns(matrix, edges, target, neighbors, first=FIRST_ENERGY):
    """Vary each selected contaminant only in the target's measured score."""
    if (matrix.ndim != 3 or not np.isfinite(matrix).all() or not 0 <= first < len(matrix)
            or edges.shape != (len(matrix)+1,) or not np.isfinite(edges).all()
            or np.any(edges <= 0.) or np.any(np.diff(edges) <= 0.)
            or not 0 <= target < matrix.shape[1] or target in neighbors or not len(neighbors)
            or len(set(neighbors)) != len(neighbors)
            or any(not 0 <= j < matrix.shape[2] for j in neighbors)):
        raise ValueError("Invalid energy grid or source indices.")
    energy = np.sqrt(edges[:-1]*edges[1:])
    shapes = (energy[first]/energy[:, None])**POWERS / np.sqrt(len(POWERS))
    cross = matrix[:, target][:, neighbors, None]*shapes[:, None]
    modes = np.zeros((*matrix.shape[:2], len(neighbors)*len(POWERS)))
    modes[:, target] = cross.reshape(len(matrix), -1)
    return modes


def ridge(x, extra, width):
    """Return the fitted design and data-to-coefficient map with unit Gaussian penalties."""
    if (x.ndim != 2 or extra.ndim != 2 or len(x) != len(extra) or len(x) < x.shape[1]
            or not np.isfinite(width) or width < 0. or not np.isfinite(x).all()
            or not np.isfinite(extra).all()):
        raise ValueError("Invalid design or assumed response width.")
    combined = np.column_stack([x, width*extra])
    penalty = np.eye(extra.shape[1], combined.shape[1], k=x.shape[1])
    system = np.vstack([combined, penalty])
    norms = np.linalg.norm(system, axis=0)
    if (norms <= 0.).any() or np.linalg.cond(system/norms) > 1.e7:
        raise ValueError("Unidentifiable unpenalized response.")
    inverse = np.linalg.pinv(system/norms)[:, :len(x)] / norms[:, None]
    return combined, inverse


def leave_one_energy(y, x, extra, block, width):
    """Fit each complement, then score the omitted block in counting-noise units."""
    if block.shape != y.shape or len(np.unique(block)) < 2 or len(y) != len(x):
        raise ValueError("Need multiple measured-energy blocks.")
    losses = []
    for energy in np.unique(block):
        fit = block != energy
        _, estimate = ridge(x[fit], extra[fit], width)
        test = np.column_stack([x[~fit], width*extra[~fit]])
        residual = y[~fit] - test @ (estimate @ y[fit])
        losses.append(float(residual @ residual))
    return np.array(losses)


def weighted_blocks(score, matrix, covariance):
    """Save the training whitening transform so it can be applied to other events."""
    basis = np.eye(score.size).reshape(*score.shape, score.size)
    basis[np.diagonal(covariance, axis1=1, axis2=2) == 0.] = 0.
    y, transform = whiten(score, basis, covariance)
    block = np.abs(transform).argmax(axis=1)//score.shape[1]
    np.testing.assert_array_equal(np.unique(block), np.arange(FIRST_ENERGY, len(score)))
    x = transform @ matrix.reshape(score.size, -1)
    np.testing.assert_allclose(transform @ score.ravel(), y, atol=1.e-9)
    return y, x, transform, block


def scan(score, matrix, covariance, edges, fraction):
    """Choose the smooth error term using the training scores alone."""
    if not 0. < fraction <= 1.:
        raise ValueError("Invalid exposure fraction.")
    y, x, transform, block = weighted_blocks(score, matrix, covariance)
    results, operators, losses = [], [], []
    for name, indices in (("X1", BRIGHT[:1]), ("X1_MAXI_Crab", BRIGHT)):
        modes = cross_columns(matrix, edges, TARGET, indices)
        extra = fraction * (transform @ modes.reshape(score.size, -1))
        for width in WIDTHS:
            if width == 0. and name != "X1":
                continue
            loss = leave_one_energy(y, x, extra, block, width)
            design, inverse = ridge(x, extra, width)
            weights = inverse[TARGET]
            np.testing.assert_allclose(weights @ x, np.eye(x.shape[1])[TARGET], atol=1.e-9)
            residual = y - design @ (inverse @ y)
            noise = np.linalg.norm(weights)/fraction
            systematic = np.linalg.norm(weights @ (width*extra))/fraction
            results.append(dict(scope=name if width else "none", width=width, cv=loss.sum(),
                                scale=weights @ y/fraction, noise=noise, response=systematic,
                                combined=np.hypot(noise, systematic), gap=residual @ residual))
            operators.append((weights @ transform).reshape(1, *score.shape))
            losses.append(loss)
    table = pd.DataFrame(results)
    table["selected"] = table.index == table.cv.idxmin()
    return table, np.array(operators), np.array(losses)

def run(cache, full, training, output):
    output.mkdir(parents=True, exist_ok=True)
    edges = np.load(cache/"rates"/"pointing.npz")["energy"]
    comparisons, errors = [], []
    for method in METHODS:
        for directory in (training, full):
            solution = np.load(directory/"fits"/f"{method}_10_fixed.npz")
            fraction = float(solution["fraction"])
            np.testing.assert_equal(fraction, .8 if directory == training else 1.)
            score, matrix, _, covariance = observations(directory, method, ALL)
            table, mappings, losses = scan(score, matrix, covariance, edges, fraction)
            table["method"], table["fraction"] = method, fraction
            np.testing.assert_allclose(table.scale.iloc[0]*fraction, solution["scale"][TARGET])
            np.testing.assert_allclose(table.noise.iloc[0]*fraction,
                                       np.sqrt(solution["covariance"][TARGET, TARGET]))
            if directory == training:
                # Selection and the entire transform are fixed before reading test events.
                key = "frozen" if method == "frozen" else "limited"
                test = np.load(training/f"{key}_unseen.npz")
                np.testing.assert_array_equal(test["names"], ALL)
                values = [apply_operator(t, test["scores"], test["covariance"], 1.-fraction)
                          for t in mappings]
                table["heldout"] = [s[0] for s, _ in values]
                table["heldout_noise"] = [np.sqrt(v[0, 0]) for _, v in values]
            comparisons.append(table)
            frame = table[["method", "fraction", "scope", "width"]].copy()
            frame[np.arange(FIRST_ENERGY, len(score))] = losses
            errors.append(frame)
    results = pd.concat(comparisons, ignore_index=True)
    results.to_csv(output/"sensitivity.csv", index=False)
    pd.concat(errors, ignore_index=True).to_csv(output/"omitted.csv", index=False)
    print(results[results.selected | (results.width == 0.)].round(4).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "full", "training", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.cache, args.full, args.training, args.output)


if __name__ == "__main__":
    main()
