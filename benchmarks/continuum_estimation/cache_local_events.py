"""Index the DC4 events by spacecraft time and detector coordinates for repeat fits."""

import argparse
import gzip
import json
from pathlib import Path

import healpy as hp
import numpy as np
from astropy.io import fits

from bin_dc4_background import event_chunks, event_layout


def local_cells(events, energy_edges, phi_edges, nside):
    """Return flattened Em, Phi, PsiChi indices. Local Psi is colatitude."""
    energy = np.searchsorted(energy_edges, events["Energies"], side="right") - 1
    phi = np.searchsorted(phi_edges, np.degrees(events["Phi"]), side="right") - 1
    theta, longitude = events["Psi local"], events["Chi local"]
    if (not np.isfinite(theta).all() or not np.isfinite(longitude).all()
            or (theta < 0).any() or (theta > np.pi).any()):
        raise ValueError("Invalid detector direction.")
    pixels = hp.ang2pix(nside, theta, longitude, nest=False)
    shape = (len(energy_edges)-1, len(phi_edges)-1, hp.nside2npix(nside))
    return np.ravel_multi_index((energy, phi, pixels), shape)


def time_indices(times, edges):
    """Use half-open spacecraft intervals. Never wrap an early event to the last bin."""
    bins = np.searchsorted(edges, times, side="right") - 1
    if (bins < 0).any() or (bins >= len(edges)-1).any():
        raise ValueError("Event outside the spacecraft history.")
    return bins


def cache_events(input_path, output, edges, livetime, em, phi, nside):
    units = {"Energies": "keV", "Phi": "rad", "Chi local": "rad",
             "Psi local": "rad", "TimeTags": "s"}
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(".partial.npy")
    inactive = 0
    with gzip.open(input_path, "rb") as stream:
        rows, dtype = event_layout(stream, units)
        indexed = np.lib.format.open_memmap(partial, mode="w+", dtype=np.int32, shape=(rows, 2))
        for start, events in event_chunks(stream, rows, dtype):
            times = time_indices(events["TimeTags"], edges)
            inactive += np.count_nonzero(livetime[times] <= 0)
            chunk = indexed[start:start+len(events)]
            chunk[:, 0] = times
            chunk[:, 1] = local_cells(events, em, phi, nside)
            if start % 20_000_000 == 0:
                print(start, rows, flush=True)
        indexed.flush()
    print(input_path.name, "events", rows, "outside live time", inactive, flush=True)
    partial.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recovery", type=Path)
    parser.add_argument("grid", type=Path, help="dc4.npz from bin_dc4_background.py")
    parser.add_argument("output", type=Path)
    parser.add_argument("events", type=Path, nargs="+")
    args = parser.parse_args()
    inputs = json.loads((args.recovery / "inputs.json").read_text())["inputs"]
    history = fits.getdata(inputs["orientation"]["path"])
    edges = history["TimeStamp"].astype(float)
    if not np.all(np.diff(edges) > 0):
        raise ValueError("Unordered spacecraft times.")
    grid = np.load(args.grid)
    em, phi = grid["alternate_edges"], grid["phi"]
    nside = hp.npix2nside(grid["alternate"].shape[-1])
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez(args.output / "axes.npz", times=edges, energy=em, phi=phi, nside=nside)
    for path in args.events:
        if not path.name.endswith(".fits.gz"):
            parser.error("Use the gzipped DC4 event lists.")
        output = args.output / path.name.replace(".fits.gz", ".npy")
        cache_events(path, output, edges, history["LiveTime"], em, phi, nside)


if __name__ == "__main__":
    main()
