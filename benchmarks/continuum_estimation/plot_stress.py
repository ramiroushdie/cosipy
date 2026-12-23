"""Plot paired recovery errors and the effect of including the companion."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def read(directory, pattern):
    return pd.concat([pd.read_csv(path) for path in sorted(directory.glob(pattern))])


def draw(axis, frame, x, y, label, color, offset):
    group = frame.groupby(x)[y]
    if len(group) == 0 or not (group.size() == 3).all():
        raise ValueError(f"Expected three trials per point for {label}")
    center = group.median()
    pos = np.arange(len(center)) + offset
    axis.vlines(pos, group.min(), group.max(), color=color, lw=2)
    axis.plot(pos, center, "o-", color=color, label=label, lw=1.7, markersize=5)
    axis.set_xticks(np.arange(len(center)), [f"{value:g}" for value in center.index])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    leakage = read(args.directory, "leakage_*_0.4_*.csv")
    fields = read(args.directory, "field_*.csv")
    fields = fields[fields.flux_ratio == 1]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.4))
    fig.subplots_adjust(left=0.065, right=0.99, top=0.79, bottom=0.23, wspace=0.31)
    fig.text(.065, .925, "Crab recovery across backgrounds and source separations",
             fontsize=15, weight="bold", color="#172b40")
    colors = ["#096991", "#cb5120", "#168269"]
    titles = ["40% mask, before and after refilling", "After refilling, by background", "Two equal sources"]
    for ax, title in zip(axes, titles):
        ax.set_title(title, loc="left", fontsize=10.5, pad=10, weight="bold")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.grid(axis="y", color="#dbe2ea", lw=.7)
        ax.tick_params(axis="y", length=0)
        ax.set_axisbelow(True)
        ax.axhline(0 if ax != axes[2] else 1, color="#68778b", ls="--", lw=1)
    for ax in axes[:2]:
        ax.set_xlabel("Injected brightness (Crab)")
        ax.set_ylabel("Recovered − injected (Crab)")
    dc3 = leakage[leakage.case == "dc3"].copy()
    for i, (key, label) in enumerate([("uncorrected", "DC3 before"), ("recovered", "DC3 after")]):
        dc3["error"] = dc3[key] - dc3.injected
        draw(axes[0], dc3, "injected", "error", label, colors[i], (i-.5)*.1)
    leakage["error"] = leakage.recovered - leakage.injected
    for i, (case, label) in enumerate([("dc3", "DC3"), ("dc4", "DC4"), ("alternate", "DC4, NF response")]):
        draw(axes[1], leakage[leakage.case == case], "injected", "error", label,
             [colors[1], colors[0], colors[2]][i], (i-1)*.09)
    axes[1].set_ylim(-.018, .077)
    for i, label in enumerate(["Primary alone", "Both fitted"]):
        draw(axes[2], fields[fields.modeled == bool(i)], "separation_deg", "primary",
             label, colors[i], (i-.5)*.08)
    axes[2].set_ylabel("Fitted primary (Crab)")
    axes[2].set_xlabel("Sky separation (degrees)")
    for ax, location in zip(axes, ["lower left", "upper left", "upper right"]):
        ax.legend(loc=location, frameon=False, fontsize=8.5, ncol=3 if ax == axes[1] else 1,
                  columnspacing=.65, handlelength=1.3)
    fig.text(.065, .045, "Dots show medians. Bars span three paired draws per setting. "
             "The NF run changes the response, energy bins and mask together.", fontsize=9)
    fig.savefig(args.directory / "stress.png", dpi=145)


if __name__ == "__main__":
    main()
