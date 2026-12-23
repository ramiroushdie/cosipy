"""Measure background count error and its Crab projection after saving all mock maps."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from check_graph import project
from mock_attribution import locate
from mock_cygnus import EXTENDED
from mock_project import METHODS
from mock_variable import VARIABLE
from prepare_recovery import write_rows


def subtract_events(observation, event_lists, groups, chunk=1_000_000):
    """Remove labeled source events from a copy for scoring at the detector resolution."""
    if (not np.issubdtype(observation.dtype, np.integer) or observation.ndim != 4
            or (observation < 0).any() or chunk <= 0):
        raise ValueError("Expected nonnegative integer detector counts.")
    result = observation.astype(np.int64)
    flat = result.reshape(len(result), -1)
    for events in event_lists:
        for start in range(0, len(events), chunk):
            times, cells = events[start:start+chunk].T
            if ((times < 0).any() or (times >= len(groups)).any()
                    or (cells < 0).any() or (cells >= flat.shape[1]).any()):
                raise ValueError("Source event outside the detector layout.")
            row = groups[times]
            live = row >= 0
            np.add.at(flat, (row[live], cells[live]), -1)
    if result.min() < 0:
        raise ValueError("The labeled sources exceed the observation.")
    return result


def verify(transfer, pointing, cache, output, original_results=None):
    maps = cache/"maps"
    info = np.load(maps/"axes.npz")
    original = transfer/"groups8"/"Crab"
    prior = np.load(original/"groups.npz")
    for key in ("groups", "seconds", "energy", "phi"):
        np.testing.assert_array_equal(info[key], prior[key])
    measured = np.load(maps/"counts.npy", mmap_mode="r")
    files = [locate(name, transfer, pointing, cache) for name in EXTENDED]
    prefix = ""
    other_count = 0
    if original_results is not None:
        candidate, = (cache/"extra").glob(f"{VARIABLE}_*.npy")
        events = np.load(candidate, mmap_mode="r")
        files.append(events)
        prefix = "variable_"
        other_count = int((info["groups"][events[:, 0]] >= 0).sum())
    truth = subtract_events(measured, files, info["groups"])
    background = np.load(original/"background_counts.npy", mmap_mode="r")
    composition = pd.read_csv((original_results or output)/"composition.csv").set_index("name")
    if (np.any(background > truth) or truth.sum()-background.sum()+other_count != composition.loc["other", "live"]
            or background.sum() != composition.loc["background", "live"]):
        raise ValueError("The detector counts do not reproduce the component totals.")
    # Use one fixed signed Crab score for every map. It measures overlap with
    # the Crab response, not the change in a joint fit with a free spectrum.
    weight = np.load(cache/"targets"/"Crab"/"frozen.npy", mmap_mode="r")
    unit = sum(np.load(maps/f"{name}.npy", mmap_mode="r")
               for name in ("Crab_below", "Crab", "Crab_above"))
    np.testing.assert_allclose(project(weight, unit), 1., atol=1.e-6)
    del unit
    rows = []
    for method in METHODS:
        for variant in ("pooled", "both"):
            saved = np.load(maps/f"{prefix}{method}_{variant}.npy", mmap_mode="r")
            if saved.shape != truth.shape or np.min(saved) < 0 or not np.isfinite(saved).all():
                raise ValueError("Invalid predicted map.")
            for e in range(truth.shape[1]):
                pred = saved[:, e].astype(float)
                target = truth[:, e]
                base = background[:, e]
                w = weight[:, e]
                rows.append(dict(method=method, variant=variant, energy=e, lower=info["energy"][e],
                                 upper=info["energy"][e+1], simulated=base.sum(), other=(target-base).sum(),
                                 estimate=pred.sum(), count_error=(pred-target).sum(),
                                 l1=np.abs(pred-target).sum(), projection=project(w, pred-target),
                                 against_background=project(w, pred-base), other_projection=project(w, target-base)))
            del saved
    data = pd.DataFrame(rows)
    np.testing.assert_allclose(data.projection+data.other_projection, data.against_background, atol=1.e-10)
    write_rows(output/"map_energy.csv", rows)
    columns = ["simulated", "other", "estimate", "count_error", "l1", "projection",
               "against_background", "other_projection"]
    summary = data.groupby(["method", "variant"])[columns].sum()
    summary.to_csv(output/"map_summary.csv")
    print(summary[["estimate", "count_error", "projection", "against_background"]].to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("transfer", type=Path)
    parser.add_argument("pointing", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--original-results", type=Path, help="Pass the original composition for the ten-template check")
    args = parser.parse_args()
    verify(args.transfer, args.pointing, args.cache, args.output, args.original_results)


if __name__ == "__main__":
    main()
