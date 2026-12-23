"""Compare joint continuum fits on measured-energy scores with shared counting noise."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

from mock_inputs import SOURCES
from mock_project import METHODS
from motion_field import unmix
from prepare_recovery import write_rows


def whiten(score, design, covariance):
    """Remove identically zero scores and whiten each energy block on its support."""
    if (score.ndim != 2 or design.ndim != 3 or score.shape != design.shape[:2]
            or covariance.shape != (*score.shape, score.shape[1])
            or not all(np.isfinite(x).all() for x in (score, design, covariance))
            or not np.allclose(covariance, covariance.swapaxes(1, 2))):
        raise ValueError("Incompatible score, design or covariance.")
    y, matrix = [], []
    for values, block, cov in zip(score, design, covariance):
        variance = np.diag(cov)
        if (variance < 0).any():
            raise ValueError("Negative counting variance.")
        active = variance > 0
        if np.any(values[~active] != 0.) or np.any(block[~active] != 0.) or np.any(cov[~active] != 0.):
            raise ValueError("A nonzero score or response has zero variance.")
        if not active.any():
            continue
        sigma = np.sqrt(variance[active])
        corr = cov[np.ix_(active, active)]/np.outer(sigma, sigma)
        eigen, vectors = np.linalg.eigh(corr)
        if eigen.min() < -1.e-9*eigen.max():
            raise ValueError("Counting covariance must be positive semidefinite.")
        keep = eigen > 1.e-10*eigen.max()
        transform = (vectors[:, keep]/np.sqrt(eigen[keep])).T/sigma
        y.append(transform @ values[active])
        matrix.append(transform @ block[active])
    if not y:
        raise ValueError("No informative score blocks.")
    return np.concatenate(y), np.vstack(matrix)


def solve_energies(score, design, covariance):
    """Fit signed coefficients. Keep a separate nonnegative solution for maps."""
    y, x = whiten(score, design, covariance)
    norms = np.linalg.norm(x, axis=0)
    if (norms <= 0.).any():
        raise ValueError("A modeled component has no response.")
    matrix = x/norms
    left, singular, right = np.linalg.svd(matrix, full_matrices=False)
    if len(singular) != matrix.shape[1] or singular[-1] < singular[0]*1.e-7:
        raise ValueError("Energy responses are not identifiable.")
    inverse = (right.T / singular) @ left.T / norms[:, None]
    scale = inverse @ y
    positive = nnls(matrix, y)[0]/norms
    residual = y-x@scale
    return dict(scale=scale, covariance=inverse@inverse.T, positive=positive,
                gap=float(residual@residual), dof=len(y)-len(scale),
                condition=singular[0]/singular[-1])


def fit_designs(score, matrix, bands, covariance):
    """Change one assumption at a time, keeping the same observed scores."""
    np.testing.assert_allclose(bands.sum(axis=-1), matrix[:, :, 0], rtol=1.e-5, atol=1.e-6)
    scale, cov, cond = unmix(score.sum(axis=0), matrix.sum(axis=0), covariance.sum(axis=0))
    integrated = dict(scale=scale, covariance=cov, condition=cond)
    fixed = solve_energies(score, matrix, covariance)
    free = solve_energies(score, np.concatenate([bands, matrix[:, :, 1:]], axis=-1), covariance)
    if free["gap"] > fixed["gap"] + 1.e-5*max(1., fixed["gap"]):
        raise ValueError("The nested fit increased the weighted residual.")
    return {"integrated": integrated, "fixed": fixed, "free": free}


def observations(folder, method, sources=SOURCES):
    """Validate the independent event sums against the raw estimates and energy histogram."""
    index = METHODS.index(method)
    label = "frozen" if index == 0 else "limited"
    terms = np.load(folder/f"{label}_cov.npz")
    np.testing.assert_array_equal(terms["names"], sources)
    observation = json.loads((folder/"observation.json").read_text())
    np.testing.assert_array_equal(terms["used"], observation["energy_counts"])
    scores, covariance = terms["scores"], terms["covariance"]
    matrices, bands = [], []
    for i, name in enumerate(sources):
        data = np.load(folder/"projections"/f"{name}.npz")
        if str(data["target"]) != name:
            raise ValueError("Source projections are out of order.")
        np.testing.assert_array_equal(data["names"], sources)
        np.testing.assert_array_equal(data["methods"], METHODS)
        matrices.append(data["matrix"][index])
        bands.append(data["bands"][index])
        raw = np.load(folder/"scores"/f"{label}_{name}.npy")
        np.testing.assert_allclose(scores[:, i], raw[:, 0], rtol=1.e-5, atol=2.e-6)
        np.testing.assert_allclose(covariance[:, i, i], raw[:, 2], rtol=1.e-5, atol=1.e-14)
    return scores, np.stack(matrices, axis=1), np.stack(bands, axis=1), covariance


def compare(output, unit, band_unit, sources=SOURCES, sizes=(5, 8), fraction=1.):
    """Store all configurations, signed estimates, positive alternatives and covariance."""
    if not 0. < fraction <= 1.:
        raise ValueError("Expected a positive training fraction up to one.")
    np.testing.assert_allclose(unit[0], band_unit[1])
    results, runs = [], []
    fits = output/"fits"
    fits.mkdir(parents=True, exist_ok=True)
    for method in METHODS:
        scores, matrix, bands, cov = observations(output, method, sources)
        for n in sizes:
            variants = fit_designs(scores[:, :n], matrix[:, :n, :n], bands[:, :n], cov[:, :n, :n])
            for model, fit in variants.items():
                keys = list(sources[:n])
                normals = unit[:n]
                if model == "free":
                    keys = ["Crab_below", "Crab", "Crab_above", *keys[1:]]
                    normals = np.r_[band_unit, normals[1:]]
                np.savez(fits/f"{method}_{n}_{model}.npz", names=keys, units=normals, fraction=fraction, **fit)
                runs.append(dict(method=method, sources=n, model=model, condition=fit["condition"],
                                 residual=fit.get("gap"), dof=fit.get("dof")))
                for j, (name, scale, flux) in enumerate(zip(keys, fit["scale"], normals)):
                    energy = {"Crab_below": "100-300", "Crab_above": "1000-10000"}.get(name, "300-1000")
                    # Files preserve the coefficient relative to the full exposure
                    # for map synthesis. Tables report flux at the fitted exposure.
                    scale = scale/fraction
                    results.append(dict(method=method, sources=n, model=model, name=name, band_keV=energy,
                                        scale=scale, flux=scale*flux, unit=flux, offset=scale-1.,
                                        noise=np.sqrt(fit["covariance"][j, j])/fraction,
                                        positive=fit["positive"][j]/fraction if "positive" in fit else None))
                print(method, n, model, (fit["scale"]/fraction).round(4), flush=True)
    write_rows(output/"estimates.csv", results)
    write_rows(output/"fits.csv", runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rates = args.cache/"rates"
    unit = np.array([float(np.load(rates/f"{n}_path.npz")["flux"]) for n in SOURCES])
    band_unit = np.load(rates/"bands.npy").sum(axis=0)
    compare(args.output, unit, band_unit)


if __name__ == "__main__":
    main()
