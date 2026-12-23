"""Split the frozen tutorial Band prediction into true-energy components."""

import argparse
import json
from pathlib import Path

import astromodels
import astropy.units as u
import numpy as np
from cosipy.background_estimation import ContinuumEstimationInterp
from cosipy.data_io import EmCDSBinnedData
from cosipy.response import BinnedInstrumentResponse, FullDetectorResponse, PointSourceResponse
from cosipy.response.functions import get_integrated_spectral_model
from cosipy.spacecraftfile import SpacecraftHistory
from scoords import SpacecraftFrame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    inputs = json.loads((args.directory / "inputs.json").read_text())["inputs"]
    paths = {key: value["path"] for key, value in inputs.items()}
    histogram, _ = ContinuumEstimationInterp().load_projected_data(paths["combined"])
    data = EmCDSBinnedData(histogram)
    detector = FullDetectorResponse.open(paths["detector_response"])
    history = SpacecraftHistory.open(paths["orientation"])
    source = astromodels.load_model(paths["spectral_model"])["source"]
    coord = source.position.sky_coord
    response = BinnedInstrumentResponse(detector, data)
    nside = 2 * detector.axes["PsiChi"].nside
    energy = detector.axes["Ei"]
    pol = detector.axes["Pol"] if "Pol" in detector.axes.labels else None
    if isinstance(data.axes["PsiChi"].coordsys, SpacecraftFrame):
        dwell = history.get_dwell_map(coord, nside=nside)
        psr = PointSourceResponse.from_dwell_time_map(data, response, dwell, energy, pol)
    else:
        attitudes = history.get_scatt_map(nside=nside, target_coord=coord, earth_occ=True)
        psr = PointSourceResponse.from_scatt_map(coord, data, response, attitudes, energy, pol)

    flux = get_integrated_spectral_model(source.spectrum.main.shape, energy)
    matrix = psr.project(["Ei", "Em", "Phi", "PsiChi"]).to_dense(copy=False)
    rates = flux.contents.to_value(1 / (u.cm**2 * u.s))
    components = matrix.contents.to_value(u.cm**2 * u.s) * rates[:, None, None, None]
    frozen = np.load(args.directory / "data.npz")["band"]
    np.testing.assert_allclose(components.sum(axis=0), frozen, rtol=1e-10, atol=1e-12)
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez(args.output / "components.npz", components=components, flux=rates,
             edges=energy.edges.to_value(u.keV))
    print("Counts by true energy", components.sum(axis=(1, 2, 3)))


if __name__ == "__main__":
    main()
