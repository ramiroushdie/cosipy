"""Check nominal profile gaps and a DC3 error envelope on fresh paired draws."""

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from calibrate_continuum import LEVELS, MODELS


CASES = ("folded", "dc3", "exclusive", "full")
CALIBRATION = range(1101, 1111)
TEST = range(1201, 1206)


def envelope_factor(calibration, probability=0.9):
    """Use one maximum error per draw since the brightness levels share counts."""
    scores = (calibration.recovered - calibration.target).abs() / (0.005 + 0.1 * calibration.target)
    maxima = scores.groupby(calibration.seed).max()
    order = math.ceil((len(maxima)+1) * probability)
    if not 1 <= order <= len(maxima) or not np.isfinite(scores).all():
        raise ValueError("Insufficient valid calibration draws for this probability.")
    return np.sort(maxima)[order-1]


def limits(recovered, factor):
    """Invert |recovered − target| ≤ factor × (0.005 + 0.1 × target)."""
    if not 0 <= factor < 10:
        raise ValueError("A finite upper limit requires a factor below ten.")
    low = np.maximum(0., (recovered - 0.005*factor) / (1 + 0.1*factor))
    high = (recovered + 0.005*factor) / (1 - 0.1*factor)
    return low, high


def load_trials(directory, case, model, seeds):
    frames = []
    for seed in seeds:
        data = pd.read_csv(directory / f"trial_{case}_{model}_{seed}.csv")
        if (list(data.fraction) != list(LEVELS) or not (data.seed == seed).all()
                or not (data.model == model).all() or not (data.case == case).all()):
            raise ValueError(f"Unexpected trials for {case} {model} {seed}.")
        columns = ["recovered", "target"] + (["gap"] if model == "dipole" else [])
        if not np.isfinite(data[columns]).all().all() or (data[columns] < 0).any().any():
            raise ValueError("Incomplete or invalid fit results.")
        frames.append(data)
    return pd.concat(frames, ignore_index=True)


def plot_errors(data, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    fig.subplots_adjust(left=.09, bottom=.24, right=.98, top=.8, wspace=.26)
    for ax, case, title in zip(axes, ["exclusive", "full"], ["DC4 components only", "Full DC4 background"]):
        ax.axhline(0., ls="--", lw=1, color="#655e57")
        for i, (model, label, color) in enumerate([
                ("rank12", "Rank 12", "#676879"), ("rank8", "Rank 8", "#c05515"),
                ("dipole", "Rank 8 + dipole", "#006b85")]):
            group = data[(data.model == model) & (data.case == case)].groupby("fraction").error
            x = np.arange(len(LEVELS)) + (i-1)*.09
            ax.vlines(x, group.min(), group.max(), color=color, lw=1.7)
            ax.plot(x, group.median(), "o-", label=label, color=color, markersize=4)
        ax.set_xticks(range(len(LEVELS)), ["0", "3", "10", "30", "100"])
        ax.set_xlabel("Injected DC4 Crab map (%)")
        ax.set_title(title, loc="left", weight="bold", fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Band amplitude error (tutorial units)")
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.text(.09, .93, "How the background changes source recovery", weight="bold", fontsize=14)
    fig.text(.09, .04, "Dots show medians. Bars span five draws. Zero error matches the expected fit with the known background.", fontsize=9)
    fig.savefig(path, dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    root = args.directory
    calibration = load_trials(root, "dc3", "dipole", CALIBRATION)
    factor = envelope_factor(calibration)
    print("DC3 factor", factor)
    tests = pd.concat([load_trials(root, case, model, TEST) for case in CASES for model in MODELS],
                      ignore_index=True)
    for _, group in tests.groupby(["case", "seed", "fraction"]):
        np.testing.assert_allclose(group.target, group.target.iloc[0], rtol=1e-9)
    tests["error"] = tests.recovered - tests.target
    summary = tests.groupby(["case", "model", "fraction"]).agg(
        target=("target", "first"), median=("recovered", "median"), minimum=("recovered", "min"),
        maximum=("recovered", "max"), mae=("error", lambda values: values.abs().mean()),
        seconds=("seconds", "median")).reset_index()
    summary["shift"] = summary["median"] / summary.target.replace(0, np.nan) - 1
    dipole = tests[tests.model == "dipole"].copy()
    dipole["low"], dipole["high"] = limits(dipole.recovered, factor)
    dipole["covered"] = dipole.target.between(dipole.low, dipole.high)
    dipole["nominal"] = dipole.gap <= 1.
    dipole["factor"] = factor
    for case, rows in dipole.groupby("case"):
        positive = rows[rows.fraction > 0]
        print(case, "positive nominal", positive.nominal.sum(), "envelope", positive.covered.sum(),
              "all levels", rows.groupby("seed").covered.all().sum())
    for name, data in (("calibration", calibration), ("trials", tests), ("summary", summary),
                       ("coverage", dipole)):
        data.to_csv(root / f"{name}.csv", index=False)
    plot_errors(tests, root / "transfer.png")


if __name__ == "__main__":
    main()
