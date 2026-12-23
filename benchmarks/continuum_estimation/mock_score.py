"""Measure source contrasts in a combined observation with no event labels."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from detector_groups import fold_groups, group_counts, grouping
from mock_inputs import SOURCES
from motion_fit import motion_score
from prepare_recovery import write_rows


FIRST_ENERGY = 3


def selected_count(template):
    """Sum over all pointing groups, selecting measured energy on axis one."""
    if template.ndim != 4 or template.shape[1] <= FIRST_ENERGY:
        raise ValueError("Expected groups, energy, scatter angle and direction.")
    return template[:, FIRST_ENERGY:].sum(dtype=float)


def solve_one(cache, output, name):
    """Group by target pointing, including all inactive source states as a control."""
    start = perf_counter()
    rates = cache/"rates"
    pointing = dict(np.load(rates/"pointing.npz"))
    path = dict(np.load(rates/f"{name}_path.npz"))
    events = np.load(cache/"events.npy", mmap_mode="r")
    groups, keys, seconds = grouping(pointing, path, nside=8, sectors=1)
    response = np.load(rates/f"{name}.npy", mmap_mode="r")
    counts, excluded = group_counts(events, groups, response.shape[1:])
    del events
    reference = json.loads((output/"observation.json").read_text())
    np.testing.assert_array_equal(counts.sum(axis=(0, 2, 3)), reference["energy_counts"])
    if excluded != reference["excluded"]:
        raise ValueError("Inconsistent live-time cuts.")
    template = fold_groups(groups, path, response)
    del response
    predicted = selected_count(template)
    storage = cache/"targets"/name
    storage.mkdir(parents=True, exist_ok=True)
    (output/"scores").mkdir(parents=True, exist_ok=True)
    np.savez(storage/"pointing.npz", groups=groups, keys=keys, seconds=seconds)
    rows = []
    prep = perf_counter()-start
    for method, degrees in [("frozen", (6, 8)), ("limited", (6, 12))]:
        start = perf_counter()
        result = motion_score(counts, template, seconds, degree=degrees, start=FIRST_ENERGY,
                              window=method == "limited", return_weights=True)
        weights = result.pop("weights").astype(np.float32)
        terms = result["terms"].sum(axis=1)
        np.testing.assert_allclose(terms[:, 0].sum(), result["scale"], atol=1.e-9)
        np.testing.assert_allclose(terms[:, 1].sum(), 1., atol=1.e-9)
        np.testing.assert_allclose(terms[:, 2].sum(), result["noise"]**2, atol=1.e-9)
        np.save(storage/f"{method}.npy", weights)
        np.save(output/"scores"/f"{method}_{name}.npy", terms)
        rows.append(dict(name=name, method=method, scale=result["scale"], noise=result["noise"],
                         unit=float(path["flux"]), groups=len(seconds), used=reference["fitted"],
                         predicted=predicted, preparation_s=prep,
                         fit_s=perf_counter()-start))
        print(name, method, result["scale"], result["noise"], flush=True)
        del weights
    write_rows(output/"scores"/f"raw_{name}.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--targets", choices=SOURCES, nargs="+", default=SOURCES)
    args = parser.parse_args()
    for name in args.targets:
        solve_one(args.cache, args.output, name)


if __name__ == "__main__":
    main()
