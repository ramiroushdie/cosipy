"""Stream the DC4 total background into the tutorial and alternate response grids."""

import argparse
import gzip
from pathlib import Path

import h5py
import healpy as hp
import numpy as np
from astropy.io import fits


def bin_chunk(events, energy_edges, phi_edges):
    """Bin Galactic longitude and latitude in RING order. Use half-open edges."""
    energy, phi = events["Energies"], np.degrees(events["Phi"])
    em = np.searchsorted(energy_edges, energy, side="right") - 1
    angle = np.searchsorted(phi_edges, phi, side="right") - 1
    ne, na = len(energy_edges) - 1, len(phi_edges) - 1
    use = (em >= 0) & (em < ne) & (angle >= 0) & (angle < na)
    direction = hp.ang2pix(8, events["Chi galactic"][use], events["Psi galactic"][use],
                           lonlat=True, nest=False)
    cell = (em[use] * na + angle[use]) * 768 + direction
    return np.bincount(cell, minlength=ne * na * 768).reshape(ne, na, 768)


def event_layout(stream, units):
    """Read the two DC4 FITS headers and check the unscaled columns we use."""
    primary = fits.Header.fromfile(stream)
    header = fits.Header.fromfile(stream)
    columns = fits.ColDefs([
        fits.Column(name=header[f"TTYPE{i}"], format=header[f"TFORM{i}"],
                    unit=header.get(f"TUNIT{i}"), bscale=header.get(f"TSCAL{i}"),
                    bzero=header.get(f"TZERO{i}"))
        for i in range(1, header["TFIELDS"] + 1)
    ])
    dtype = columns.dtype.newbyteorder(">")
    if primary["NAXIS"] or dtype.itemsize != header["NAXIS1"]:
        raise ValueError("Unexpected FITS layout.")
    for key, unit in units.items():
        if (columns[key].unit != unit or columns[key].bscale not in (None, 1)
                or columns[key].bzero not in (None, 0)):
            raise ValueError(f"Unexpected units or scaling in {key}")
    return header["NAXIS2"], dtype


def event_chunks(stream, rows, dtype, chunk_size=500_000):
    """Read whole FITS rows without unpacking the entire gzipped event list."""
    for start in range(0, rows, chunk_size):
        count = min(chunk_size, rows - start)
        data = stream.read(count * dtype.itemsize)
        if len(data) != count * dtype.itemsize:
            raise ValueError(f"Truncated event list at row {start}.")
        yield start, np.frombuffer(data, dtype=dtype, count=count)
    # Reading the trailer verifies the gzip checksum.
    while stream.read(1024 * 1024):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("events", type=Path)
    parser.add_argument("tutorial", type=Path)
    parser.add_argument("alternate", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--smooth", type=Path, help="Project the DC4 smoothed background for comparison")
    args = parser.parse_args()
    grids = []
    for path in (args.tutorial, args.alternate):
        with h5py.File(path) as response:
            axes = response["DRM/AXES"]
            edges = [axes[key][:] for key in ("2", "3")]
            if (axes["2"].attrs["unit"], axes["3"].attrs["unit"]) != ("keV", "deg"):
                raise ValueError("Expected keV and degrees.")
            grids.append(edges)
    np.testing.assert_array_equal(grids[0][1], grids[1][1])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.smooth:
        from cosipy.background_estimation import ContinuumEstimationInterp
        histogram, smooth = ContinuumEstimationInterp.load_projected_model(str(args.smooth))
        for name, edges in zip(("Em", "Phi"), grids[0]):
            np.testing.assert_allclose(histogram.axes[name].edges.value, edges)
        np.save(args.output.with_name("smooth.npy"), smooth)
    totals = [np.zeros((len(em)-1, len(phi)-1, 768), dtype=np.int64) for em, phi in grids]
    with gzip.open(args.events, "rb") as stream:
        units = {"Energies": "keV", "Phi": "rad", "Chi galactic": "deg",
                 "Psi galactic": "deg", "TimeTags": "s"}
        rows, dtype = event_layout(stream, units)
        times = np.zeros(93 * 5760, dtype=np.int64)
        for start, events in event_chunks(stream, rows, dtype):
            for total, grid in zip(totals, grids):
                total += bin_chunk(events, *grid)
            interval = np.floor((events["TimeTags"] - 1835487300.) / 15).astype(int)
            times += np.bincount(interval, minlength=len(times))
            if start % 10_000_000 == 0:
                print(start, rows, flush=True)
    if not np.array_equal(totals[0].sum(0), totals[1].sum(0)) or times.sum() != rows:
        raise ValueError("Counts do not reconcile between grids.")
    print("Rows, accepted, outside grids", rows, totals[0].sum(), rows - totals[0].sum())
    np.savez(args.output, tutorial=totals[0], alternate=totals[1], time_counts=times,
             tutorial_edges=grids[0][0], alternate_edges=grids[1][0], phi=grids[0][1])


if __name__ == "__main__":
    main()
