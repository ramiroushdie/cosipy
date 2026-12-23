"""Fold the three Crab bands once and check that their rates sum to the full response."""

import argparse
from pathlib import Path

import astropy.units as u
import numpy as np
from cosipy.response import FullDetectorResponse

from motion_spectrum import band_components
from prepare_local_response import fold_local


BANDS = ("below", "band", "above")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("detector", type=Path)
    parser.add_argument("crab", type=Path)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    rates = args.cache/"rates"
    detector = FullDetectorResponse.open(str(args.detector))
    path = np.load(rates/"Crab_path.npz")
    edges = detector.axes["Ei"].edges.to_value(u.keV)
    np.testing.assert_allclose(edges, path["edges"])
    components = band_components(args.crab, edges)
    np.testing.assert_allclose(components.sum(axis=1), path["rates"])
    np.testing.assert_allclose(components[:, 1].sum(), path["flux"])
    fold_local(detector, rates, BANDS, components.T)
    detector.close()
    unit = np.load(rates/"Crab.npy", mmap_mode="r")
    bands = [np.load(rates/f"{b}.npy", mmap_mode="r") for b in BANDS]
    for j in range(0, len(unit), 16):
        combined = sum(rate[j:j+16] for rate in bands)
        np.testing.assert_allclose(combined, unit[j:j+16], rtol=5.e-6, atol=1.e-13)
    np.save(rates/"bands.npy", components)
    print("Band fluxes", components.sum(axis=0), flush=True)


if __name__ == "__main__":
    main()
