"""Split the frozen tutorial Band prediction into true-energy components."""

import argparse
import json
from pathlib import Path

import astromodels
import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from cosipy.background_estimation import ContinuumEstimationInterp
from cosipy.data_io import EmCDSBinnedData
from cosipy.response import BinnedInstrumentResponse, FullDetectorResponse, PointSourceResponse
from cosipy.response.functions import get_integrated_spectral_model
from cosipy.spacecraftfile import SpacecraftHistory
from scoords import SpacecraftFrame
from histpy import Histogram


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    position = parser.add_mutually_exclusive_group()
    position.add_argument("--separation", type=float, default=0., help="Degrees east of the Crab")
    position.add_argument("--galactic", nargs=2, type=float, metavar=("LONGITUDE", "LATITUDE"),
                          help="Fold at Galactic coordinates in degrees and save position.npz.")
    parser.add_argument("--detector", type=Path, help="Alternate continuum response with the same CDS axes")
    args = parser.parse_args()
    if not 0 <= args.separation <= 180:
        parser.error("Separation must be between 0 and 180 degrees.")
    if args.galactic and (not np.isfinite(args.galactic).all() or abs(args.galactic[1]) > 90):
        parser.error("Invalid Galactic coordinates.")
    inputs = json.loads((args.directory / "inputs.json").read_text())["inputs"]
    paths = {key: value["path"] for key, value in inputs.items()}
    histogram, _ = ContinuumEstimationInterp().load_projected_data(paths["combined"])
    detector = FullDetectorResponse.open(str(args.detector or paths["detector_response"]))
    if args.detector:
        if detector.axes["PsiChi"].nside != histogram.axes["PsiChi"].nside:
            raise ValueError("The response must match the Galactic grid resolution.")
        histogram = Histogram([detector.axes["Em"], histogram.axes["Phi"], histogram.axes["PsiChi"]])
    data = EmCDSBinnedData(histogram)
    history = SpacecraftHistory.open(paths["orientation"])
    source = astromodels.load_model(paths["spectral_model"])["source"]
    coord = source.position.sky_coord
    if args.galactic:
        coord = SkyCoord(*args.galactic, unit=u.deg, frame="galactic")
    elif args.separation:
        coord = coord.directional_offset_by(90 * u.deg, args.separation * u.deg)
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
    if not np.isfinite(components).all() or np.any(components < 0) or not components.any():
        raise ValueError("Invalid folded counts.")
    if not args.separation and not args.detector and not args.galactic:
        frozen = np.load(args.directory / "data.npz")["band"]
        np.testing.assert_allclose(components.sum(axis=0), frozen, rtol=1e-10, atol=1e-12)
    args.output.mkdir(parents=True, exist_ok=True)
    name = f"offset_{args.separation:g}.npz" if args.separation else "components.npz"
    if args.galactic:
        name = "position.npz"
    if args.detector:
        name = "alternate_" + name
    separation = coord.separation(source.position.sky_coord).deg if args.galactic else args.separation
    np.savez(args.output / name, components=components, flux=rates, separation=separation,
             measured=detector.axes["Em"].edges.to_value(u.keV),
             longitude=coord.galactic.l.deg, latitude=coord.galactic.b.deg,
             edges=energy.edges.to_value(u.keV))
    print("Counts by true energy", components.sum(axis=(1, 2, 3)))


if __name__ == "__main__":
    main()
