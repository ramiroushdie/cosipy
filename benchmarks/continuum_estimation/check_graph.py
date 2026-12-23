"""Project simulation errors after fitting on the combined observation."""

import argparse
from pathlib import Path

import numpy as np

from pool_detector import VARIANTS, build_margins, pooled_planes
from prepare_recovery import write_rows
from score_motion import load_grouped


def project(weights, counts):
    """Dot product in nominal source units with double-precision accumulation."""
    axes = list(range(weights.ndim))
    return np.einsum(weights, axes, counts, axes, [], dtype=float)


def evaluate(directory, weights, output):
    info, background, source, response = load_grouped(directory)
    w = np.load(weights/f"{directory.name}_1.npy", mmap_mode="r")
    counts = background+source
    if counts.shape != w.shape or np.any(w[:, :3]):
        raise ValueError("Need the corresponding signed weights with the matched energy selection.")
    np.testing.assert_allclose(project(w, response), 1., atol=1.e-6)
    scale = project(w, counts)
    rows = []
    for variant in VARIANTS:
        margins = build_margins(counts, response, info, scale, variant)
        for e, predicted in enumerate(pooled_planes(margins)):
            if e < 3:
                continue
            truth = background[:, e]
            error = predicted-truth
            rows.append(dict(name=directory.name, variant=variant, energy=e, scale=scale,
                             unit=float(info["flux"]), estimate=predicted.sum(), simulated=truth.sum(),
                             projection=project(w[:, e], error), l1=np.abs(error).sum(),
                             null_term=project(w[:, e], truth), source_term=project(w[:, e], source[:, e]),
                             residual=project(w[:, e], counts[:, e]-predicted)))
    output.mkdir(exist_ok=True, parents=True)
    write_rows(output/f"{directory.name}.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    evaluate(args.directory, args.weights, args.output)


if __name__ == "__main__":
    main()
