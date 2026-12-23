"""Fold the detector contrast through true energy and release the source band amplitudes."""

import argparse
import csv
from pathlib import Path

import astropy.units as u
import numpy as np
from cosipy.response import FullDetectorResponse
from scipy.optimize import minimize_scalar

from continuum_sources import library_fluxes, power_integral
from detector_groups import grouped_exposure
from prepare_recovery import write_rows


def band_components(path, edges):
    """Split each true bin exactly at 300 and 1,000 keV under the library spectrum."""
    limits = [300., 1000.]
    split = np.unique(np.r_[edges, limits])
    rates, band = library_fluxes(path, split)
    parts = np.zeros((len(edges)-1, 3))
    bin_id = np.searchsorted(edges, split[:-1], side="right") - 1
    band_id = np.searchsorted(limits, split[:-1], side="right")
    np.add.at(parts, (bin_id, band_id), rates)
    expected, _ = library_fluxes(path, edges)
    np.testing.assert_allclose(parts.sum(axis=1), expected, rtol=1.e-9, atol=1.e-16)
    np.testing.assert_allclose(parts[:, 1].sum(), band)
    return parts


def fold_weights(detector, weighted_paths):
    """Contract pointing weights with the local response without storing a 5D response."""
    shape = tuple(map(int, detector.measurement_axes.nbins))
    true_bins = int(detector.axes["Ei"].nbins)
    output = np.zeros((len(weighted_paths), shape[0], true_bins))
    for exposure, weights in weighted_paths:
        if weights.shape != (len(exposure), *shape) or exposure.shape[1] != detector.npix:
            raise ValueError("Weights, exposure and response axes disagree.")
    for pixel in range(detector.npix):
        active, projected = [], []
        for j, (exposure, weights) in enumerate(weighted_paths):
            groups = np.flatnonzero(exposure[:, pixel])
            if len(groups):
                values = np.zeros(shape)
                for group in groups:
                    values += float(exposure[group, pixel])*weights[group].astype(float)
                active.append(j)
                projected.append(values)
        if not active:
            continue
        area = detector[pixel].contents.to_value(u.cm**2)
        output[active] += np.einsum("nepi,jepi->nej", np.stack(projected), area)
        if pixel % 64 == 0:
            print("Folded incident pixel", pixel, flush=True)
    return output


def prepare_response(detector_path, group_dir, paths, weights, fits, output):
    """Check the original fixed-shape projection before fitting any new parameters."""
    detector = FullDetectorResponse.open(str(detector_path))
    weighted_paths, labels, fluxes = [], [], []
    true_edges = detector.axes["Ei"].edges.to_value(u.keV)
    measured = detector.axes["Em"].edges.to_value(u.keV)
    for file in sorted(fits.glob("motion_*.csv")):
        with file.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        name = rows[0]["name"]
        meta = np.load(group_dir / name / "groups.npz")
        source = np.load(paths / f"{name}_path.npz")
        np.testing.assert_allclose(true_edges, source["edges"])
        np.testing.assert_allclose(measured, meta["energy"])
        exposure = grouped_exposure(meta["groups"], source, detector.npix)
        for row in rows:
            label = f"{name}_{float(row['injected']):g}"
            labels.append(label)
            fluxes.append(source["rates"])
            w = np.load(weights / f"{label}.npy", mmap_mode="r")
            weighted_paths.append((exposure, w))
    if not labels:
        raise ValueError("No motion weights found.")
    matrix = fold_weights(detector, weighted_paths)
    detector.close()
    output.mkdir(parents=True, exist_ok=True)
    for label, rates, kernel in zip(labels, fluxes, matrix):
        data = np.load(fits / f"{label}.npz")
        score, prediction, variance = data["terms"].sum(axis=1).T
        np.testing.assert_allclose(prediction, kernel @ rates, atol=2.e-7, rtol=1.e-5)
        np.testing.assert_allclose(prediction.sum(), 1., atol=1.e-7)
        np.savez(output / f"{label}_matrix.npz", score=score, variance=variance, matrix=kernel,
                 true_edges=true_edges, measured=measured, rates=rates)
        print(label, "maximum projection error", np.max(np.abs(prediction-kernel@rates)), flush=True)


def solve_bands(score, variance, response):
    """Weighted least squares with signed band amplitudes and conditional covariance."""
    if (response.ndim != 2 or score.ndim != 1 or score.shape != variance.shape
            or len(score) != len(response) or (variance < 0).any()
            or not all(np.isfinite(v).all() for v in (score, variance, response))):
        raise ValueError("Invalid measured scores, counting variances or projected response.")
    use = variance > 0
    if np.any(response[~use] != 0.) or np.any(score[~use] != 0.):
        raise ValueError("A nonzero measurement has no noise estimate.")
    y = score[use] / np.sqrt(variance[use])
    matrix = response[use] / np.sqrt(variance[use, None])
    fit, _, rank, singular = np.linalg.lstsq(matrix, y, rcond=None)
    if rank != response.shape[1] or singular[0] / singular[-1] > 1.e8:
        raise ValueError("The true energy bands cannot be separated.")
    cov = np.linalg.inv(matrix.T @ matrix)
    residual = y - matrix @ fit
    return fit, cov, float(residual @ residual), int(len(y)-rank)


def fit_power_law(score, variance, matrix, edges):
    """Profile the signed band flux over positive photon index Gamma for Cen A."""
    def objective(index, details=False):
        flux = edges[:-1]**(-index) * power_integral(edges[:-1], edges[1:], index)
        unit = 300.**(-index) * power_integral(300., 1000., index)
        design = (matrix @ (flux/unit))[:, None]
        scale, covariance, gap, dof = solve_bands(score, variance, design)
        if details:
            return dict(index=index, flux=scale[0], conditional_noise=np.sqrt(covariance[0, 0]),
                        gap=gap, dof=dof-1, at_bound=min(index-.5, 4.-index) < 1.e-4)
        return gap

    fit = minimize_scalar(objective, bounds=(.5, 4.), method="bounded")
    if not fit.success:
        raise RuntimeError("Could not profile the power law.")
    return objective(fit.x, details=True)


def compare(output, configs):
    rows = []
    for config in configs:
        name = config.stem
        for file in sorted(output.glob(f"{name}_*_matrix.npz")):
            fraction = float(file.stem[len(name)+1:-len("_matrix")])
            data = np.load(file)
            components = band_components(config, data["true_edges"])
            np.testing.assert_allclose(components.sum(axis=1), data["rates"])
            design = data["matrix"] @ components
            fit, cov, gap, dof = solve_bands(data["score"], data["variance"], design)
            unit = components[:, 1].sum()
            rows.append(dict(name=name, injected=fraction, nominal=fraction*unit,
                             below=fit[0], band=fit[1], above=fit[2], flux=fit[1]*unit,
                             band_noise=np.sqrt(cov[1, 1]), below_noise=np.sqrt(cov[0, 0]),
                             above_noise=np.sqrt(cov[2, 2]), gap=gap, dof=dof))
            np.save(output / file.name.replace("_matrix.npz", "_covariance.npy"), cov)
            if name == "CenA" and fraction == 1.:
                pl = fit_power_law(data["score"], data["variance"], data["matrix"], data["true_edges"])
                write_rows(output / "CenA_power_law.csv", [pl])
    if not rows:
        raise ValueError("No matching folded sources found.")
    write_rows(output / "bands.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("detector", type=Path)
    parser.add_argument("group_dir", type=Path)
    parser.add_argument("paths", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("fits", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("configs", type=Path, nargs="+")
    parser.add_argument("--reuse", action="store_true", help="Use the existing projected matrices")
    args = parser.parse_args()
    if not args.reuse:
        prepare_response(args.detector, args.group_dir, args.paths, args.weights, args.fits, args.output)
    compare(args.output, args.configs)


if __name__ == "__main__":
    main()
