"""Bin the DC4 week-one mock events on the tutorial's 15-second livetime grid."""

import argparse
from pathlib import Path

import numpy as np
from astropy.io import fits


DAY_BINS = 24 * 60 * 4


def bin_events(time, energy, edges):
    """Use half-open time and measured-energy bins, including the last bin."""
    channel = np.searchsorted([100., 300., 1000., 10000.], energy, side="right") - 1
    interval = np.searchsorted(edges, time, side="right") - 1
    bins = len(edges) - 1
    valid = (channel >= 0) & (channel < 3) & (interval >= 0) & (interval < bins)
    flat = 3 * interval[valid] + channel[valid]
    return np.bincount(flat, minlength=bins * 3).reshape(bins, 3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=Path, required=True)
    parser.add_argument("--orientation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    bins = 7 * DAY_BINS
    with fits.open(args.orientation) as hdus:
        history = hdus[1].data
        edges = history["TimeStamp"][:bins + 1].astype(float)
        exposure = history["LiveTime"][:bins].astype(float)
    if len(edges) != bins + 1 or not np.allclose(np.diff(edges), 15, rtol=0, atol=1e-6):
        raise ValueError("Expected a complete week of 15-second intervals.")
    with fits.open(args.events) as hdus:
        events = hdus[1].data
        times = events["TimeTags"].astype(float)
        energies = events["Energies"].astype(float)
        if times.min() < edges[0] or times.max() >= edges[-1]:
            raise ValueError("Week-one event times do not match the spacecraft history.")
        counts = bin_events(times, energies, edges)
    live = np.isclose(exposure, 15, rtol=0, atol=1e-6)
    print("Events, fully live bins, counts during zero livetime:",
          len(times), live.sum(), counts[exposure == 0].sum())
    print("Counts per band:", counts.sum(axis=0))
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez(args.output / "week.npz", counts=counts, live=live, edges=edges, exposure=exposure)


if __name__ == "__main__":
    main()
