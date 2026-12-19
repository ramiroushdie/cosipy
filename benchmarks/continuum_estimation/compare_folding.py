"""Separate the effects of freeing the slope, changing shape and switching response."""

import argparse
from pathlib import Path

import astromodels
import numpy as np
from cosipy.background_estimation import ContinuumEstimationInterp
from scipy.integrate import quad

from compare_crab_spectra import FLUX_BAND_KEV
from compare_recovery import fit_fill
from joint_recovery import power_law
from prepare_recovery import write_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--spectral-model", type=Path, required=True)
    parser.add_argument("--background", action="append", nargs=2, required=True)
    args = parser.parse_args()
    data = np.load(args.directory / "data.npz")
    matrix, edges = data["response"], data["edges"]
    shape = astromodels.load_model(str(args.spectral_model))["source"].spectrum.main.shape
    flux = quad(lambda energy: float(shape(energy)), *FLUX_BAND_KEV)[0]
    if not np.isclose(flux, float(data["flux"]), rtol=1e-8, atol=0):
        raise ValueError("Band flux differs from the frozen detector response run.")
    weights = [quad(lambda energy: float(shape(energy)), low, high)[0]
               for low, high in zip(edges[:-1], edges[1:])]
    band_psr = np.tensordot(weights, matrix, axes=1)
    templates = {"fixed_power_law": (power_law(matrix, edges, flux)(2.2)[0], flux),
                 "band_psr": (band_psr, flux), "band_detector": (data["band"], flux)}
    backgrounds = {"reference": np.load(args.directory / "reference.npy")}
    for method, path in args.background:
        _, backgrounds[method] = ContinuumEstimationInterp.load_projected_model(path)
    rows = []
    for method, estimate in backgrounds.items():
        fits = fit_fill(data["counts"], estimate, data["mask"], matrix, edges, templates)
        if method == "reference":
            control = fits
        for name, fit in fits.items():
            shift = fit["flux"] / control[name]["flux"] - 1
            rows.append(dict(method=method, fit=name, flux=fit["flux"], shift=shift,
                             index=fit["index"], seconds=fit["seconds"]))
    write_rows(args.directory / "folding.csv", rows)


if __name__ == "__main__":
    main()
