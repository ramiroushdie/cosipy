"""Index the DC4 weekly mock observation without reading the simulated components."""

import argparse
import gzip
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np

from bin_dc4_background import event_chunks, event_layout
from cache_local_events import local_cells, time_indices
from prepare_recovery import write_rows


def index_week(file, output, pointing):
    """Keep only detector cell and pointing interval. Read the FITS data by chunk."""
    expected = {"Energies": "keV", "TimeTags": "s", "Phi": "rad", "Chi local": "rad", "Psi local": "rad"}
    inactive = 0
    partial = output.with_suffix(".partial.npy")
    tmin = np.inf
    tmax = -np.inf
    unordered = 0
    with gzip.open(file, "rb") as stream:
        n, dtype = event_layout(stream, expected)
        indexed = np.lib.format.open_memmap(partial, mode="w+", dtype=np.int32, shape=(n, 2))
        for first, events in event_chunks(stream, n, dtype):
            times = events["TimeTags"]
            if not np.isfinite(times).all():
                raise ValueError("Nonfinite event time.")
            unordered += int(times[0] < tmax) + int(np.sum(np.diff(times) < 0))
            tmin = min(tmin, times.min())
            tmax = max(tmax, times.max())
            interval = time_indices(times, pointing["time"])
            inactive += int(np.sum(pointing["livetime"][interval] <= 0))
            chunk = indexed[first:first+len(events)]
            chunk[:, 0] = interval
            chunk[:, 1] = local_cells(events, pointing["energy"], pointing["phi"], int(pointing["nside"]))
        indexed.flush()
    if not n:
        raise ValueError("Empty weekly observation.")
    partial.replace(output)
    return dict(file=file.name, rows=n, excluded=inactive, retained=n-inactive, tmin=tmin, tmax=tmax,
                backward_steps=unordered)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("pointing", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weeks", type=int, nargs="+", default=list(range(1, 15)))
    args = parser.parse_args()
    if len(set(args.weeks)) != len(args.weeks) or not set(args.weeks) <= set(range(1, 15)):
        parser.error("Choose unique weeks in 1 through 14.")
    args.cache.mkdir(exist_ok=True, parents=True)
    args.output.mkdir(exist_ok=True, parents=True)
    pointing = dict(np.load(args.pointing))
    for week in args.weeks:
        start = perf_counter()
        file = args.raw/f"dc4_mock_dataset_week_{week}_unbinned_data_filtered_with_SAAcut.fits.gz"
        result = index_week(file, args.cache/f"week_{week}.npy", pointing)
        with file.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        row = dict(week=week, **result, sha256=checksum, seconds=perf_counter()-start)
        write_rows(args.output/f"week_{week}.csv", [row])
        print(week, result["rows"], result["excluded"], result["backward_steps"], row["seconds"], flush=True)


if __name__ == "__main__":
    main()
