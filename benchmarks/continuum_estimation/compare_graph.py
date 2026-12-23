"""Compare graph smoothing and wider energy and scatter-angle pooling on the same split."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from motion_fit import motion_score
from pool_detector import VARIANTS, build_margins, pooled_planes
from prepare_recovery import write_rows
from score_motion import load_grouped
from validate_motion import heldout_deviance, thin


def average_weight(margins, key):
    """Average the sum of weights on the three graph walks, by predicted counts."""
    mass = margins["totals"][3:]
    return np.average(margins[key][3:, :, 1:4].sum(axis=2), weights=mass)


def compare(directory, output, seed):
    start = perf_counter()
    info, base, source, unit = load_grouped(directory)
    fraction = .8
    train, test = thin(base+source, fraction, seed)
    response = fraction*unit
    scale = motion_score(train, response, info["seconds"], degree=(6, 8), start=3)["scale"]
    prep = perf_counter()-start
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for variant in VARIANTS:
        start = perf_counter()
        margins = build_margins(train, response, info, scale, variant)
        elapsed = perf_counter()-start
        summary = heldout_deviance(pooled_planes(margins), test, response, scale,
                                   fraction, 3, info["seconds"])
        graph = variant in ("graph", "both")
        row = dict(name=directory.name, seed=seed, variant=variant, fraction=fraction,
                   scale=scale, first_bin=3, prep_s=prep, margins_s=elapsed,
                   prediction_and_score_s=perf_counter()-start-elapsed,
                   pointing_weight=average_weight(margins, "row_weights") if graph else 0.,
                   direction_weight=average_weight(margins, "col_weights") if graph else 0.,
                   **summary)
        rows.append(row)
        print(directory.name, seed, variant, summary["deviance"], flush=True)
    write_rows(output/f"{directory.name}_{seed}.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    compare(args.directory, args.output, args.seed)


if __name__ == "__main__":
    main()
