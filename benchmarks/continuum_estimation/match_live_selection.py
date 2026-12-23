"""Apply the spacecraft live-time cut to the DC4 Galactic-coordinate comparison."""

import argparse
import gzip
from pathlib import Path

import numpy as np

from bin_dc4_background import bin_chunk, event_chunks, event_layout
from cache_local_events import time_indices


def check_projections(events, sky, times, shape, chunk_size=2_000_000):
    """Check event-time and Em–Phi counts independently of the direction frame."""
    time_hist = np.zeros(len(times)-1, dtype=np.int64)
    plane_hist = np.zeros(shape[0]*shape[1], dtype=np.int64)
    for start in range(0, len(events), chunk_size):
        indices, pixels = events[start:start+chunk_size].T
        time_hist += np.bincount(indices, minlength=len(time_hist))
        plane_hist += np.bincount(pixels // shape[-1], minlength=len(plane_hist))
    np.testing.assert_array_equal(plane_hist, sky["alternate"].sum(axis=-1).ravel())
    np.testing.assert_array_equal(time_hist, sky["time_counts"][:len(time_hist)])
    if sky["time_counts"][len(time_hist):].sum():
        raise ValueError("Nonzero sky counts after the final interval.")
    return time_hist


def filter_sky(raw, sky, times, live, indices):
    """Remove the same inactive intervals in both Galactic energy grids."""
    units = {"Energies": "keV", "Phi": "rad", "Chi galactic": "deg",
             "Psi galactic": "deg", "TimeTags": "s"}
    selected = {name: sky[name].copy() for name in sky}
    active = live > 0
    selected["time_counts"][:len(live)] *= active
    with gzip.open(raw, "rb") as stream:
        rows, dtype = event_layout(stream, units)
        if rows != len(indices):
            raise ValueError("The cached events have a different length.")
        for start, events in event_chunks(stream, rows, dtype):
            interval = time_indices(events["TimeTags"], times)
            np.testing.assert_array_equal(interval, indices[start:start+len(events), 0])
            removed = events[~active[interval]]
            if len(removed):
                for grid in ("alternate", "tutorial"):
                    selected[grid] -= bin_chunk(removed, selected[grid+"_edges"], selected["phi"])
            if start % 20_000_000 == 0:
                print(start, rows, flush=True)
    for grid in ("alternate", "tutorial"):
        if selected[grid].min() < 0 or selected[grid].sum() != selected["time_counts"].sum():
            raise ValueError("Live counts do not reconcile.")
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("raw", type=Path)
    parser.add_argument("sky", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    point = np.load(args.cache / "rates" / "pointing.npz")
    indices = np.load(args.cache / "local" / args.raw.name.replace(".fits.gz", ".npy"), mmap_mode="r")
    sky = np.load(args.sky)
    times, live = point["time"], point["livetime"]
    np.testing.assert_array_equal(point["energy"], sky["alternate_edges"])
    np.testing.assert_allclose(point["phi"], sky["phi"], atol=1.e-8)
    hist = check_projections(indices, sky, times, sky["alternate"].shape)
    print(args.raw.name, "inactive", hist[live <= 0].sum(), flush=True)
    selected = filter_sky(args.raw, sky, times, live, indices) if hist[live <= 0].any() else dict(sky)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **selected)
    print("Retained", selected["alternate"].sum(), flush=True)


if __name__ == "__main__":
    main()
