"""Fold every modeled source through each detector score in the mock observation."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from detector_groups import grouped_exposure
from harmonic_pointing import harmonic_exposure
from mock_bands import BANDS
from mock_inputs import SOURCES


METHODS = ("frozen", "limited", "pointing")


def project_pair(exposure, angular, rates, weights):
    """Apply physical interpolation to both contrasts and quadrature to the second."""
    shape = (len(exposure), *rates.shape[1:])
    if (exposure.shape != angular.shape or exposure.shape[1] != len(rates)
            or len(weights) != 2 or any(w.shape != shape for w in weights)):
        raise ValueError("Inconsistent response, weights or pointing partitions.")
    output = np.zeros((3, shape[1]))
    raw, signed = (x.astype(np.float32) for x in (exposure, angular))
    for e in range(shape[1]):
        block = [w[:, e] for w in weights]
        if not any(np.any(w) for w in block):
            continue
        area = np.ascontiguousarray(rates[:, e].reshape(len(rates), -1))
        predicted = (raw @ area).reshape(block[0].shape)
        for i, weight in enumerate(block):
            output[i, e] = np.einsum("gpi,gpi->", weight, predicted, dtype=float)
        projected = (signed @ area).reshape(block[0].shape)
        output[2, e] = np.einsum("gpi,gpi->", block[1], projected, dtype=float)
    return output


def project_target(cache, output, target, sources=SOURCES):
    begin = perf_counter()
    storage = cache/"targets"/target
    groups = np.load(storage/"pointing.npz")["groups"]
    weights = [np.load(storage/f"{key}.npy", mmap_mode="r") for key in METHODS[:2]]
    predictions = []
    for source in sources:
        path = dict(np.load(cache/"rates"/f"{source}_path.npz"))
        rates = np.load(cache/"rates"/f"{source}.npy", mmap_mode="r")
        exposure = grouped_exposure(groups, path, len(rates))
        angular = harmonic_exposure(groups, path, len(rates), 12)
        predicted = project_pair(exposure, angular, rates, weights)
        predictions.append(predicted)
        if source == target:
            for i, method in enumerate(METHODS[:2]):
                terms = np.load(output/"scores"/f"{method}_{target}.npy")
                np.testing.assert_allclose(predicted[i], terms[:, 1], rtol=1.e-5, atol=2.e-7)
            if (predicted.sum(axis=1) <= 0.).any():
                raise ValueError("Nonpositive diagonal source response.")
        if source == "Crab":
            estimates = []
            for band in BANDS:
                part = np.load(cache/"rates"/f"{band}.npy", mmap_mode="r")
                estimates.append(project_pair(exposure, angular, part, weights))
                del part
            bands = np.stack(estimates, axis=-1)
            np.testing.assert_allclose(bands.sum(axis=-1), predicted, rtol=1.e-5, atol=1.e-6)
        del rates
        print(target, source, perf_counter()-begin, flush=True)
    folder = output/"projections"
    folder.mkdir(exist_ok=True, parents=True)
    np.savez(folder/f"{target}.npz", matrix=np.stack(predictions, axis=-1), bands=bands,
             target=target, names=sources, methods=METHODS, seconds=perf_counter()-begin)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--targets", nargs="+", choices=SOURCES, default=SOURCES)
    args = parser.parse_args()
    for target in args.targets:
        project_target(args.cache, args.output, target)


if __name__ == "__main__":
    main()
