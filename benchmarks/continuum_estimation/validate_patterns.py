"""Compare ranks on rotated source-shaped holdouts without a truth map."""

import argparse
from pathlib import Path

import numpy as np
from scipy.special import xlogy

from masked_patterns import complete_patterns
from prepare_recovery import write_rows
from residual_recovery import rotated_holdouts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data = np.load(args.directory / "data.npz")
    counts, mask = data["counts"], data["mask"]
    rows = []
    for turns in (1, 2, 3):
        holdout = rotated_holdouts(mask, turns)
        target = counts[holdout]
        for rank in (2, 4, 6, 8):
            background = complete_patterns(counts, mask | holdout, rank)
            prediction = background[holdout].clip(min=1e-8)
            deviance = 2 * (prediction - target + xlogy(target, target / prediction))
            rows.append(dict(turns=turns, rank=rank, cells=holdout.sum(),
                             mean_deviance=deviance.mean(), mae=np.abs(target - prediction).mean()))
    write_rows(args.output / "pattern_validation.csv", rows)


if __name__ == "__main__":
    main()
