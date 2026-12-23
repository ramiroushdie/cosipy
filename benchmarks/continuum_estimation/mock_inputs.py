"""Prepare an observed DC4 event table and the response-only inputs for the mock fit."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


STATIONARY = ("Crab", "CenA", "cygX3", "NGC_4151", "NGC_1068", "4C71p07")
STATES = ("3C454p3_low", "3C454p3_high")
SOURCES = STATIONARY + STATES


def verify_weeks(table):
    """Require every week, ordered timestamps and matching retained counts."""
    if list(table.week) != list(range(1, 15)):
        raise ValueError("Expected one copy of weeks 1 through 14 in order.")
    if ((table.tmin > table.tmax).any() or (table.rows <= 0).any()
            or (table.tmin.to_numpy()[1:] <= table.tmax.to_numpy()[:-1]).any()
            or (table.excluded < 0).any() or (table.retained < 0).any()
            or (table.backward_steps != 0).any()
            or not np.isfinite(table[["tmin", "tmax", "rows", "excluded"]]).all().all()
            or (table.retained != table.rows-table.excluded).any()):
        raise ValueError("Overlapping, unsorted or inconsistent weekly event lists.")


def join_weeks(cache, output, pointing):
    table = pd.concat([pd.read_csv(output/"weeks"/f"week_{i}.csv") for i in range(1, 15)],
                      ignore_index=True)
    verify_weeks(table)
    partial = cache/"events.partial.npy"
    events = np.lib.format.open_memmap(partial, mode="w+", shape=(int(table.rows.sum()), 2), dtype=np.int32)
    shape = (len(pointing["energy"])-1, len(pointing["phi"])-1, 12*int(pointing["nside"])**2)
    cells = np.prod(shape)
    hist = np.zeros(shape[0], dtype=np.int64)
    start = 0
    for row in table.itertuples():
        block = np.load(cache/"weeks"/f"week_{row.week}.npy", mmap_mode="r")
        if block.shape != (row.rows, 2) or block.dtype != np.int32:
            raise ValueError("Event layout differs from the weekly count.")
        for offset in range(0, row.rows, 1_000_000):
            data = block[offset:offset+1_000_000]
            time, index = data.T
            if (time.min() < 0 or time.max() >= len(pointing["livetime"])
                    or index.min() < 0 or index.max() >= cells):
                raise ValueError("Invalid detector cell or spacecraft interval.")
            live = pointing["livetime"][time] > 0
            hist += np.bincount(index[live]//np.prod(shape[1:]), minlength=len(hist))
            events[start:start+len(data)] = data
            start += len(data)
    if hist.sum() != table.retained.sum() or start != len(events):
        raise ValueError("The combined live time selection changed the event total.")
    events.flush()
    if np.load(partial, mmap_mode="r").shape != (start, 2):
        raise ValueError("The combined cache cannot be reopened.")
    partial.replace(cache/"events.npy")
    table.to_csv(output/"weeks.csv", index=False)
    summary = dict(rows=int(len(events)), excluded=int(table.excluded.sum()), retained=int(hist.sum()),
                   energy_counts=hist.tolist(), fitted=int(hist[3:].sum()),
                   seconds=float(pointing["livetime"].sum()), first=float(table.tmin.min()),
                   last=float(table.tmax.max()))
    (output/"observation.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(summary)


def link(source, destination):
    if not destination.exists():
        destination.symlink_to(source.resolve(strict=True))
    if not destination.samefile(source):
        raise ValueError("A cached response points to another input.")


def prepare_rates(initial, extra, cache):
    """Expose only rates and pointing metadata to the mock-data fit."""
    rates = cache/"rates"
    rates.mkdir(exist_ok=True)
    point = dict(np.load(initial/"rates"/"pointing.npz"))
    other = np.load(extra/"rates"/"pointing.npz")
    for key in point:
        np.testing.assert_array_equal(point[key], other[key])
    link(initial/"rates"/"pointing.npz", rates/"pointing.npz")
    size = 12*int(point["nside"])**2
    shape = (size, len(point["energy"])-1, len(point["phi"])-1, size)
    for name in SOURCES:
        root = extra/"states" if name in STATES else extra if name == "4C71p07" else initial
        for suffix in (".npy", "_path.npz"):
            link(root/"rates"/f"{name}{suffix}", rates/f"{name}{suffix}")
        path = np.load(rates/f"{name}_path.npz")
        if path["visible"].shape != point["livetime"].shape or (path["visible"] > point["livetime"]).any():
            raise ValueError("The source and observation use different times.")
        if np.load(rates/f"{name}.npy", mmap_mode="r").shape != shape:
            raise ValueError("Mismatched detector axes.")
    return point


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("initial", type=Path)
    parser.add_argument("extra", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    pointing = prepare_rates(args.initial, args.extra, args.cache)
    join_weeks(args.cache, args.output, pointing)


if __name__ == "__main__":
    main()
