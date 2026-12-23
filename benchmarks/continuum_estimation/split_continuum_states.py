"""Check the two DC4 continuum states of 3C 454.3 in disjoint constant-rate intervals."""

import argparse
from pathlib import Path

import numpy as np

from detector_groups import fold_groups, group_counts, grouping
from motion_field import event_file
from prepare_recovery import write_rows


def read_curve(file, times):
    """Read a DC4 light curve tabulated at the spacecraft time edges."""
    with file.open() as stream:
        if stream.readline().split() != ["IP", "LINLIN"]:
            raise ValueError("Expected linear interpolation between time samples.")

        def points():
            for line in stream:
                values = line.split()
                if not values:
                    continue
                if values == ["EN"]:
                    return
                if values[0] != "DP" or len(values) != 3:
                    raise ValueError("Invalid light curve point.")
                yield float(values[1]), float(values[2])
            raise ValueError("Unterminated light curve.")

        table = np.array(list(points()))
    if (table.shape != (len(times), 2) or not np.array_equal(table[:, 0], times)
            or not np.all(np.diff(times) > 0) or not np.isin(table[:, 1], [0., 1.]).all()):
        raise ValueError("State indicators must be binary and match the spacecraft times.")
    return table[:, 1].astype(bool)


def state_masks(low, high):
    """Exclude a bin if either endpoint is changing or both sources are off."""
    if low.ndim != 1 or low.shape != high.shape or np.any(low & high):
        raise ValueError("Expected disjoint low and high states.")
    use = [x[1:] & x[:-1] for x in (low, high)]
    if not all(x.any() for x in use):
        raise ValueError("Both states need at least one complete interval.")
    return use


def restricted_path(path, use):
    """Apply the same time cut to source visibility and the interpolation weights."""
    if use.shape != path["visible"].shape or use.dtype != bool:
        raise ValueError("One time selection is required per interval.")
    return dict(path, visible=path["visible"]*use, exposure=path["exposure"]*use[None, :])


def prepare(cache, output, configs):
    pointing = dict(np.load(cache/"rates"/"pointing.npz"))
    states = [read_curve(p.parent/f"{p.stem}_lightcurve.dat", pointing["time"]) for p in configs]
    selected = state_masks(*states)
    source_sets = [event_file(cache, p.stem) for p in configs]
    background = event_file(cache, "Total_DC4_BG")
    names = [p.stem for p in configs]
    paths = [dict(np.load(cache/"rates"/f"{n}_path.npz")) for n in names]
    np.testing.assert_allclose(paths[0]["position"], paths[1]["position"], atol=1.e-9)
    for key in ("energy", "phi", "nside"):
        np.testing.assert_allclose(pointing[key], np.load(cache/"local"/"axes.npz")[key])
    np.testing.assert_array_equal(pointing["time"], np.load(cache/"local"/"axes.npz")["times"])
    stats = []
    (output/"rates").mkdir(parents=True, exist_ok=True)
    for k, (name, use, original) in enumerate(zip(names, selected, paths)):
        if use[source_sets[1-k][:, 0]].any():
            raise ValueError("An event from the other source state entered an active interval.")
        cut = dict(pointing, livetime=pointing["livetime"]*use)
        path = restricted_path(original, use)
        groups, keys, seconds = grouping(cut, path, nside=8, sectors=1)
        directory = output/"groups8"/name
        directory.mkdir(parents=True, exist_ok=True)
        rates = np.load(cache/"rates"/f"{name}.npy", mmap_mode="r")
        rate_path = output/"rates"/f"{name}.npy"
        if not rate_path.exists():
            rate_path.symlink_to((cache/"rates"/f"{name}.npy").resolve())
        if not rate_path.samefile(cache/"rates"/f"{name}.npy"):
            raise ValueError("Existing rate cache points to a different input.")
        np.savez(output/"rates"/f"{name}_path.npz", **path)
        total = []
        for label, events in [(name, source_sets[k]), ("background", background)]:
            counts, outside = group_counts(events, groups, rates.shape[1:])
            total.append(int(counts.sum()))
            if total[-1]+outside != len(events):
                raise ValueError("State selection lost events.")
            np.save(directory/f"{label}_counts.npy", counts)
            del counts
        folded = fold_groups(groups, path, rates)
        np.save(directory/f"{name}_model.npy", folded)
        np.savez(directory/"groups.npz", keys=keys, seconds=seconds, groups=groups, flux=path["flux"],
                 energy=pointing["energy"], phi=pointing["phi"], nside=8, sectors=1)
        stats.append(dict(name=name, intervals=use.sum(), live=seconds.sum(), visible=path["visible"].sum(),
                          unit=float(path["flux"]), events=total[0], excluded=len(source_sets[k])-total[0],
                          predicted=folded.sum(dtype=float), background=total[1], groups=len(seconds)))
        print(stats[-1], flush=True)
        del folded
    write_rows(output/"selection.csv", stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("configs", type=Path, nargs=2, help="Low and high state source files in that order")
    args = parser.parse_args()
    prepare(args.cache, args.output, args.configs)


if __name__ == "__main__":
    main()
