"""Check the DC4 mock composition at the estimator's time and detector resolution."""

import argparse
import json
from pathlib import Path

import numpy as np

from mock_attribution import locate
from mock_cygnus import EXTENDED
from motion_field import event_file
from prepare_recovery import write_rows


def event_keys(arrays, intervals, cells):
    """Pack each interval and cell into one index. Preserve repeated events."""
    if intervals < 1 or cells < 1 or int(intervals)*int(cells) > np.iinfo(np.int64).max:
        raise ValueError("Invalid event dimensions.")
    packed = np.empty(sum(map(len, arrays)), dtype=np.int64)
    start = 0
    for array in arrays:
        if array.ndim != 2 or array.shape[1] != 2 or not np.issubdtype(array.dtype, np.integer):
            raise ValueError("Expected integer interval and cell pairs.")
        for offset in range(0, len(array), 1_000_000):
            time, cell = array[offset:offset+1_000_000].T
            if ((time < 0).any() or (time >= intervals).any()
                    or (cell < 0).any() or (cell >= cells).any()):
                raise ValueError("Invalid event outside detector grid.")
            packed[start:start+len(time)] = time.astype(np.int64)*cells+cell
            start += len(time)
    packed.sort()
    return packed


def check_subset(observed, included, chunk=1_000_000):
    """Check the multiset sum, including duplicates at chunk boundaries."""
    if chunk <= 0 or any(a.ndim != 1 or np.any(a[1:] < a[:-1]) for a in (observed, included)):
        raise ValueError("Use sorted event keys and a positive chunk size.")
    start = 0
    while start < len(included):
        stop = min(len(included), start+chunk)
        if stop < len(included):
            stop = np.searchsorted(included, included[stop-1], side="right")
        keys, counts = np.unique(included[start:stop], return_counts=True)
        first = np.searchsorted(observed, keys[0])
        last = np.searchsorted(observed, keys[-1], side="right")
        subset = observed[first:last]
        available = subset.searchsorted(keys, side="right")-subset.searchsorted(keys)
        if (counts > available).any():
            raise ValueError("The component sum exceeds the mock count in a detector cell.")
        start = stop
    return len(observed)-len(included)


def other_events(observed, included, cells, chunk=1_000_000):
    """Recover the remaining event bins after checking the joint multiplicities."""
    if cells <= 0 or chunk < 1 or len(observed) < len(included):
        raise ValueError("Invalid component counts or grid size.")
    result = np.empty((len(observed)-len(included), 2), dtype=np.int32)
    start = offset = 0
    while start < len(observed):
        stop = min(len(observed), start+chunk)
        if stop < len(observed):
            stop = observed.searchsorted(observed[stop-1], side="right")
        keys, counts = np.unique(observed[start:stop], return_counts=True)
        first = included.searchsorted(keys[0])
        last = included.searchsorted(keys[-1], side="right")
        subset = included[first:last]
        counts -= subset.searchsorted(keys, side="right")-subset.searchsorted(keys)
        if (counts < 0).any():
            raise ValueError("Source multiplicity exceeds the observation.")
        keep = np.repeat(keys, counts)
        if len(keep)+offset > len(result):
            raise ValueError("Unexpected component event.")
        result[offset:offset+len(keep), 0] = keep//cells
        result[offset:offset+len(keep), 1] = keep%cells
        offset += len(keep)
        start = stop
    if offset != len(result):
        raise ValueError("Unmatched events failed the count check.")
    return result


def verify(transfer, pointing, cache, output, save_other=False):
    point = np.load(cache/"rates"/"pointing.npz")
    shape = (len(point["energy"])-1, len(point["phi"])-1, 12*int(point["nside"])**2)
    groups = np.load(cache/"targets"/"Crab"/"pointing.npz")["groups"]
    live = point["livetime"] > 0
    np.testing.assert_array_equal(live, groups >= 0)
    all_events = np.load(cache/"events.npy", mmap_mode="r")
    components = [event_file(transfer, "Total_DC4_BG")]
    components.extend(locate(n, transfer, pointing, cache) for n in EXTENDED)
    rows = []
    for name, array in zip(("mock", "background", *EXTENDED), [all_events, *components]):
        retained = int(np.sum(live[array[:, 0]]))
        rows.append(dict(name=name, events=len(array), live=retained, excluded=len(array)-retained))
    observed = event_keys([all_events], len(live), int(np.prod(shape)))
    included = event_keys(components, len(live), int(np.prod(shape)))
    unmatched = check_subset(observed, included)
    if save_other:
        remaining = other_events(observed, included, int(np.prod(shape)))
        np.save(cache/"other_events.npy", remaining)
    del observed, included
    remainder = rows[0]["live"]-sum(r["live"] for r in rows[1:])
    if remainder < 0 or remainder > unmatched:
        raise ValueError("Inconsistent active event selection.")
    rows.append(dict(name="other", events=unmatched, live=remainder, excluded=unmatched-remainder))
    reference = json.loads((output/"observation.json").read_text())
    if reference["retained"] != rows[0]["live"] or reference["rows"] != len(all_events):
        raise ValueError("Observation totals changed.")
    write_rows(output/"composition.csv", rows)
    print(rows, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("transfer", type=Path)
    parser.add_argument("pointing", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--save-other", action="store_true")
    args = parser.parse_args()
    verify(args.transfer, args.pointing, args.cache, args.output, args.save_other)


if __name__ == "__main__":
    main()
