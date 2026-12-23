"""Remove the documented DC3 components from the DC4 total in both grids."""

import argparse
from pathlib import Path

import numpy as np


SHARED = ("CosmicPhotons", "GalTotal_SA100_F98", "SecondaryElectrons")
AXES = ("tutorial_edges", "alternate_edges", "phi")
COUNTS = ("tutorial", "alternate", "time_counts")


def remove_shared(total, components):
    """Check every energy, direction and time bin before accepting the remainder."""
    result = {name: total[name].copy() for name in AXES}
    for part in components:
        for axis in AXES:
            np.testing.assert_array_equal(part[axis], total[axis])
    for key in COUNTS:
        values = total[key].astype(np.int64)
        for part in components:
            counts = part[key].astype(np.int64)
            if counts.shape != values.shape or np.any(counts < 0):
                raise ValueError(f"Invalid component for {key}.")
            values = values - counts
        if np.any(values < 0):
            raise ValueError(f"Shared components exceed total in {(values < 0).sum()} {key} cells.")
        result[key] = values
    if len({result[key].sum() for key in COUNTS}) != 1:
        raise ValueError("Time and response grids disagree.")
    np.testing.assert_array_equal(result["tutorial"].sum(0), result["alternate"].sum(0))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("total", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    total = np.load(args.total)
    components = [np.load(args.directory / f"{name}.npz") for name in SHARED]
    result = remove_shared(total, components)
    crab = np.load(args.directory / "Crab_DC4.npz")
    for axis in AXES:
        np.testing.assert_array_equal(crab[axis], total[axis])
    for name, data in zip(("total", *SHARED, "exclusive", "Crab_DC4"), (total, *components, result, crab)):
        counts = [int(data[key].sum()) for key in COUNTS]
        if len(set(counts)) != 1:
            raise ValueError(f"Count mismatch for {name}")
        print(name, *counts)
    np.savez(args.directory / "exclusive.npz", **result)
    np.savez(args.directory / "full.npz", **{k: total[k] for k in (*AXES, *COUNTS)})


if __name__ == "__main__":
    main()
