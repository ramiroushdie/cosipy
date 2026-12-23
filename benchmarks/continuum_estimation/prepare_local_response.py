"""Cache the fixed-shape instrument response and time-dependent source paths."""

import argparse
import json
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from cosipy.response import FullDetectorResponse
from cosipy.spacecraftfile import SpacecraftHistory

from continuum_sources import library_fluxes, source_position


def path_weights(history, detector, coord):
    """Keep the four incident-pixel weights for each historical interval."""
    direction = history.get_target_in_sc_frame(coord).spherical
    theta = np.pi/2 - direction.lat.rad[:-1]
    phi = direction.lon.rad[:-1]
    pixels, interpolation = detector.get_interp_weights(theta=theta, phi=phi, lonlat=False)
    visible = history.get_source_visibility(coord).to_value(u.s)
    exposure = interpolation * visible
    # The ungrouped sum must reproduce COSIPY's dwell map with occultation.
    expected = history.get_dwell_map(coord, base=detector, earth_occ=True)
    combined = np.bincount(pixels.ravel(), exposure.ravel(), minlength=detector.npix)
    np.testing.assert_allclose(combined, expected.data, rtol=1e-8, atol=1e-6)
    return dict(theta=theta, phi=phi, pixels=pixels.astype(np.int32),
                exposure=exposure, visible=visible)


def fold_local(detector, output, names, spectra):
    """Read each direction once and integrate all spectra before advancing."""
    if tuple(detector.axes.labels) != ("NuLambda", "Ei", "Em", "Phi", "PsiChi"):
        raise ValueError("Expected an unpolarized continuum response.")
    shape = (int(detector.npix), *map(int, detector.measurement_axes.nbins))
    arrays = [np.lib.format.open_memmap(output / f"{name}.partial.npy", mode="w+",
                                        dtype=np.float32, shape=shape) for name in names]
    for pixel in range(detector.npix):
        area = detector[pixel].contents.to_value(u.cm**2)
        rates = spectra @ area.reshape(len(spectra[0]), -1)
        if not np.isfinite(rates).all() or (rates < 0).any():
            raise ValueError("Invalid folded detector rates.")
        for array, rate in zip(arrays, rates):
            array[pixel] = rate.reshape(shape[1:])
        if pixel % 64 == 0:
            print("Incident direction", pixel, "of", detector.npix, flush=True)
    for name, array in zip(names, arrays):
        array.flush()
        (output / f"{name}.partial.npy").replace(output / f"{name}.npy")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recovery", type=Path)
    parser.add_argument("detector", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("sources", type=Path, nargs="+")
    parser.add_argument("--paths-only", action="store_true")
    args = parser.parse_args()
    inputs = json.loads((args.recovery / "inputs.json").read_text())["inputs"]
    orientation = inputs["orientation"]["path"]
    history = SpacecraftHistory.open(orientation)
    samples = fits.getdata(orientation)
    detector = FullDetectorResponse.open(str(args.detector))
    for label in ("NuLambda", "PsiChi"):
        if detector.axes[label].scheme != "RING":
            raise ValueError("Expected a RING-ordered response.")
    args.output.mkdir(parents=True, exist_ok=True)
    edges = detector.axes["Ei"].edges.to_value(u.keV)
    zenith = SkyCoord(*samples["EarthZenith"].T, unit=u.deg, frame=history.attitude.frame)
    local = history.attitude.rot.inv().apply(zenith.cartesian.xyz.value.T)
    np.savez(args.output / "pointing.npz", zenith=local[:-1], time=samples["TimeStamp"],
             livetime=history.livetime.to_value(u.s), energy=detector.axes["Em"].edges.to_value(u.keV),
             phi=detector.axes["Phi"].edges.to_value(u.deg), nside=detector.axes["PsiChi"].nside)
    spectra, names = [], []
    for path in args.sources:
        if path.stem in names:
            parser.error(f"Duplicate source {path.stem}.")
        rates, flux = library_fluxes(path, edges)
        position = source_position(path)
        coord = SkyCoord(*position, unit=u.deg, frame="galactic")
        weights = path_weights(history, detector, coord)
        np.savez(args.output / f"{path.stem}_path.npz", **weights, position=position, flux=flux,
                 rates=rates, edges=edges)
        print(path.stem, position, flux, "live seconds", weights["visible"].sum(), flush=True)
        spectra.append(rates)
        names.append(path.stem)
    if not args.paths_only:
        fold_local(detector, args.output, names, np.stack(spectra))
    detector.close()


if __name__ == "__main__":
    main()
