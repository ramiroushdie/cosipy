"""Project detector weights into true energy with two incident-angle interpolation rules."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import astropy.units as u
import numpy as np
from cosipy.response import FullDetectorResponse

from detector_groups import grouped_exposure
from harmonic_pointing import harmonic_exposure, projected_terms
from motion_spectrum import compare
from prepare_recovery import write_rows


def block_fold(detector, paths, block=8):
    """Read the response in contiguous incident blocks. Return one kernel per score."""
    shape = tuple(map(int, detector.measurement_axes.nbins))
    true_bins = int(detector.axes["Ei"].nbins)
    output = np.zeros((len(paths), shape[0], true_bins))
    if not paths or block < 1:
        raise ValueError("Provide at least one projection and a positive block size.")
    for exposure, weight in paths:
        if weight.shape != (len(exposure), *shape) or exposure.shape[1] != detector.npix:
            raise ValueError("Weights, exposure and response axes disagree.")
    for first in range(0, detector.npix, block):
        stop = min(first+block, detector.npix)
        area = np.empty((stop-first, true_bins, *shape), dtype=np.float32)
        for j, incident in enumerate(range(first, stop)):
            area[j] = detector[incident].contents.to_value(u.cm**2)
        for i, (exposure, weight) in enumerate(paths):
            local = exposure[:, first:stop].T
            if not np.any(local):
                continue
            projected = local.astype(np.float32) @ weight.reshape(len(weight), -1)
            output[i] += np.einsum("rjepi,repi->ej", area, projected.reshape(len(local), *shape),
                                   dtype=float)
        if first % 64 == 0:
            print("Integrated", first, "of", detector.npix, flush=True)
    return output


def integrate(detector_path, jobs, output, block):
    """Check each projected kernel independently against the fixed-shape fold."""
    detector = FullDetectorResponse.open(str(detector_path))
    true_edges = detector.axes["Ei"].edges.to_value(u.keV)
    measured = detector.axes["Em"].edges.to_value(u.keV)
    paths, metadata = [], []
    start = perf_counter()
    for cache, weights, fits, name, reference in jobs:
        info = np.load(cache/"groups8"/name/"groups.npz")
        source = np.load(cache/"rates"/f"{name}_path.npz")
        rates = np.load(cache/"rates"/f"{name}.npy", mmap_mode="r")
        np.testing.assert_allclose(info["energy"], measured)
        np.testing.assert_allclose(source["edges"], true_edges)
        groups = info["groups"]
        modes = [("frozen" if reference else "limited", grouped_exposure(groups, source, detector.npix))]
        if not reference:
            modes.append(("pointing", harmonic_exposure(groups, source, detector.npix, 12)))
        with (fits/f"motion_{name}.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        for row in rows:
            level = float(row["injected"])
            if row["degree"] != ("6+8" if reference else "6-12") or int(row["first_bin"]) != 3:
                raise ValueError("Unexpected detector settings.")
            label = f"{name}_{level:g}"
            weight = np.load(weights/f"{label}.npy", mmap_mode="r")
            counts, prediction, variance = np.load(fits/f"{label}.npz")["terms"].sum(axis=1).T
            for method, exposure in modes:
                check = projected_terms(weight, exposure, rates) if method == "pointing" else prediction
                paths.append((exposure, weight))
                metadata.append((method, name, level, counts, variance, check, source["rates"], source["flux"]))
        print("Prepared", name, "reference", reference, "seconds", perf_counter()-start, flush=True)
    kernels = block_fold(detector, paths, block)
    detector.close()
    results = []
    for kernel, (method, name, level, score, variance, check, spectrum, flux) in zip(kernels, metadata):
        predicted = kernel @ spectrum
        np.testing.assert_allclose(check, predicted, rtol=1.e-5, atol=2.e-7)
        normalization = predicted.sum()
        if not np.isfinite(normalization) or normalization <= 1.e-6:
            raise ValueError("No positive response after projection.")
        subdir = output / method
        subdir.mkdir(parents=True, exist_ok=True)
        np.savez(subdir/f"{name}_{level:g}_matrix.npz", score=score, variance=variance,
                 matrix=kernel, true_edges=true_edges, measured=measured, rates=spectrum)
        scale = score.sum()/normalization
        results.append(dict(name=name, method=method, injected=level, normalization=normalization,
                            scale=scale, noise=np.sqrt(variance.sum())/normalization,
                            unit=float(flux), flux=scale*flux, projection_error=np.max(np.abs(check-predicted))))
    write_rows(output/"fixed.csv", results)
    print("Seconds", perf_counter()-start, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("detector", type=Path)
    parser.add_argument("cache", type=Path, help="Rates and pointing groups")
    parser.add_argument("weights", type=Path)
    parser.add_argument("fits", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("configs", type=Path, nargs="+")
    parser.add_argument("--block", type=int, default=8)
    parser.add_argument("--reference", action="store_true")
    args = parser.parse_args()
    jobs = [(args.cache, args.weights, args.fits, config.stem, args.reference) for config in args.configs]
    integrate(args.detector, jobs, args.output, args.block)
    for method in (["frozen"] if args.reference else ["limited", "pointing"]):
        compare(args.output/method, args.configs)


if __name__ == "__main__":
    main()
