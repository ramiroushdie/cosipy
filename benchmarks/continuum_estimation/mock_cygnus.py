"""Measure confusion with the hard state of Cyg X-1 in the DC4 mock observation."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from detector_groups import grouped_exposure
from harmonic_pointing import harmonic_exposure
from mock_covariance import measure_covariance
from mock_fit import compare
from mock_inputs import SOURCES, link
from mock_project import METHODS, project_pair, project_target
from mock_score import solve_one


EXTRA = "cygX1_hard"
EXTENDED = (*SOURCES, EXTRA)


def prepare(initial, results, cache, output, sources=SOURCES, extra=EXTRA):
    """Only the added source needs a new score on the same events."""
    output.mkdir(parents=True, exist_ok=True)
    (output/"scores").mkdir(exist_ok=True)
    (cache/"targets").mkdir(exist_ok=True)
    point = np.load(initial/"rates"/"pointing.npz")
    current = np.load(cache/"rates"/"pointing.npz")
    for key in point:
        np.testing.assert_array_equal(point[key], current[key])
    link(initial/"events.npy", cache/"events.npy")
    link(results/"observation.json", output/"observation.json")
    for file in (initial/"rates").glob("*.np*"):
        if file.name != "pointing.npz":
            link(file, cache/"rates"/file.name)
    for name in sources:
        link(initial/"targets"/name, cache/"targets"/name)
        for label in METHODS[:2]:
            file = f"{label}_{name}.npy"
            link(results/"scores"/file, output/"scores"/file)
    solve_one(cache, output, extra)


def extend_target(original, cache, output, name, sources=SOURCES, extra=EXTRA):
    """Append a single source column without refitting the other scores."""
    start = perf_counter()
    if name == extra:
        project_target(cache, output, name, (*sources, extra))
        return
    prior = np.load(original/"projections"/f"{name}.npz")
    np.testing.assert_array_equal(prior["names"], sources)
    np.testing.assert_array_equal(prior["methods"], METHODS)
    if str(prior["target"]) != name:
        raise ValueError("Unexpected score order.")
    folder = cache/"targets"/name
    groups = np.load(folder/"pointing.npz")["groups"]
    weights = [np.load(folder/f"{key}.npy", mmap_mode="r") for key in METHODS[:2]]
    path = dict(np.load(cache/"rates"/f"{extra}_path.npz"))
    rates = np.load(cache/"rates"/f"{extra}.npy", mmap_mode="r")
    raw = grouped_exposure(groups, path, len(rates))
    angular = harmonic_exposure(groups, path, len(rates), 12)
    added = project_pair(raw, angular, rates, weights)
    matrix = np.concatenate([prior["matrix"], added[..., None]], axis=-1)
    (output/"projections").mkdir(exist_ok=True)
    np.savez(output/"projections"/f"{name}.npz", matrix=matrix, bands=prior["bands"],
             target=name, names=(*sources, extra), methods=METHODS, seconds=perf_counter()-start)
    print(name, added.sum(axis=1), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "project", "covariance", "fit"])
    parser.add_argument("initial", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--targets", nargs="+", choices=EXTENDED, default=EXTENDED)
    parser.add_argument("--methods", nargs="+", choices=METHODS[:2], default=METHODS[:2])
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.initial, args.results, args.cache, args.output)
    elif args.stage == "project":
        for name in args.targets:
            extend_target(args.results, args.cache, args.output, name)
    elif args.stage == "covariance":
        for method in args.methods:
            measure_covariance(args.cache, args.output, method, EXTENDED)
            old = np.load(args.results/f"{method}_cov.npz")
            new = np.load(args.output/f"{method}_cov.npz")
            np.testing.assert_allclose(new["scores"][:, :-1], old["scores"], atol=1.e-12)
            np.testing.assert_allclose(new["covariance"][:, :-1, :-1], old["covariance"], atol=1.e-12)
    else:
        rates = args.cache/"rates"
        unit = np.array([float(np.load(rates/f"{n}_path.npz")["flux"]) for n in EXTENDED])
        compare(args.output, unit, np.load(rates/"bands.npy").sum(axis=0), EXTENDED, sizes=(9,))


if __name__ == "__main__":
    main()
