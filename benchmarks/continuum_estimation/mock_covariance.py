"""Propagate counting noise between source scores that share a mock observation."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from mock_inputs import SOURCES


def sum_covariance(events, groups, weights, chunk=250_000):
    """Accumulate one outer product per live event within each measured energy."""
    if not len(groups) or len(weights) != len(groups) or chunk < 1:
        raise ValueError("Need matching pointing groups and weights.")
    shape = weights[0].shape[1:]
    if (len(shape) != 3 or any(w.shape[1:] != shape for w in weights)
            or any(g.shape != groups[0].shape or (g < -1).any() or (g >= len(w)).any()
                   for g, w in zip(groups, weights))):
        raise ValueError("Incompatible pointing and detector axes.")
    flat = [w.reshape(len(w), -1) for w in weights]
    variables = len(flat)
    cov = np.zeros((shape[0], variables, variables))
    scores = np.zeros((shape[0], variables))
    used = np.zeros(shape[0], dtype=np.int64)
    for start in range(0, len(events), chunk):
        time, cell = events[start:start+chunk].T
        if ((time < 0).any() or (time >= len(groups[0])).any()
                or (cell < 0).any() or (cell >= flat[0].shape[1]).any()):
            raise ValueError("Invalid event index.")
        active = groups[0][time] >= 0
        data = np.empty((variables, int(active.sum())))
        for i, (index, matrix) in enumerate(zip(groups, flat)):
            row = index[time]
            if not np.array_equal(row >= 0, active):
                raise ValueError("The scores must share a live-time selection.")
            data[i] = matrix[row[active], cell[active]]
        energy = cell[active]//(shape[1]*shape[2])
        lengths = np.bincount(energy, minlength=shape[0])
        used += lengths
        order = np.argsort(energy, kind="stable")
        ordered = np.ascontiguousarray(data[:, order])
        left = 0
        for e, length in enumerate(lengths):
            right = left+length
            block = ordered[:, left:right]
            scores[e] += block.sum(axis=1)
            cov[e] += block @ block.T
            left = right
    return cov, scores, used


def measure_covariance(cache, output, method, sources=SOURCES):
    start = perf_counter()
    events = np.load(cache/"events.npy", mmap_mode="r")
    targets = [cache/"targets"/n for n in sources]
    groups = [np.load(p/"pointing.npz")["groups"] for p in targets]
    weights = [np.load(p/f"{method}.npy", mmap_mode="r") for p in targets]
    cov, scores, used = sum_covariance(events, groups, weights)
    for j, name in enumerate(sources):
        reference = np.load(output/"scores"/f"{method}_{name}.npy")
        np.testing.assert_allclose(reference[:, 0], scores[:, j], rtol=1.e-5, atol=2.e-6)
        np.testing.assert_allclose(reference[:, 2], cov[:, j, j], rtol=1.e-5, atol=1.e-14)
    elapsed = perf_counter()-start
    np.savez(output/f"{method}_cov.npz", names=sources, covariance=cov,
             scores=scores, used=used, seconds=elapsed)
    print(method, "events", used.sum(), "seconds", elapsed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--method", choices=["frozen", "limited"], required=True)
    args = parser.parse_args()
    measure_covariance(args.cache, args.output, args.method)


if __name__ == "__main__":
    main()
