"""Show the difference between predicting counts and preserving source-shaped residuals."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from plot_motion import GRID, INK, ORANGE, SOFT, TEAL, heading, plt, save, style


FIELDS = [("Crab", "Crab"), ("CenA", "Centaurus A"), ("cygX3", "Cygnus X-3"),
          ("NGC_4151", "NGC 4151"), ("NGC_1068", "NGC 1068"), ("4C71p07", "4C +71.07"),
          ("3C454p3_low", "3C 454.3 low"), ("3C454p3_high", "3C 454.3 high")]


def comparison(root, output):
    scores = pd.read_csv(root/"paired.csv")
    projections = pd.read_csv(root/"errors.csv").pivot(index="name", columns="variant",
                                                       values="absolute_projection")
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.4, 6.4))
    fig.subplots_adjust(left=.195, right=.946, top=.732, bottom=.238, wspace=.31)
    heading(fig, "Did better count predictions help every source?",
            "COSI DC4 simulations    /    Graph smoothing and wider averaging vs. the original pooled map")
    for ax, title in [(left, "Held-out counts"), (right, "Error shaped like the source")]:
        style(ax)
        ax.set_title(title, color=INK, weight="bold", loc="left", pad=13, size=12)
        ax.set_ylim(7.6, -.6)
        ax.grid(axis="x", color=GRID, lw=.7)
        ax.axvline(0., lw=1., color=INK)
    left.set_yticks(np.arange(len(FIELDS)), [name for _, name in FIELDS])
    right.set_yticks([])
    for i, (key, _) in enumerate(FIELDS):
        gains = scores.loc[scores.name == key, "both_vs_pooled"].to_numpy()*100
        left.scatter(gains, i+np.linspace(-.15, .15, len(gains)), s=27., color=TEAL,
                     edgecolors="white", linewidths=.35)
        row = projections.loc[key]
        change = 100.*(row.pooled-row.both)
        color = TEAL if change > 0 else ORANGE
        right.hlines(i, 0., change, lw=2., color=color)
        right.plot(change, i, "o" if change >= 0 else "D", color=color, ms=6.4, mec="white", mew=.5)
        right.text(change+(.12 if change >= 0 else -.12), i, f"{change:+.2f}",
                   va="center", ha="left" if change >= 0 else "right", fontsize=9.8, color=color)
    left.set(xlim=(-.001, .047), xticks=[0., .01, .02, .03, .04])
    right.set(xlim=(-1.65, 2.51), xticks=[-1, 0, 1, 2])
    left.set_xlabel("Decrease in Poisson deviance (%)", labelpad=8, size=10.5)
    right.set_xlabel("Decrease in error (% of nominal flux)", labelpad=8, size=10.5)
    wins = int((scores.both_vs_pooled > 0).sum())
    count = int((projections.pooled > projections.both).sum())
    fig.text(.05, .098, f"The map predicted counts better on {wins} of {len(scores)} splits. "
             f"The absolute error along the source fell in {count} of {len(FIELDS)} cases.",
             size=10.4, color=INK)
    fig.text(.05, .045, "Left, three 80/20 splits per field. Right, the full simulated counts. "
             "I held the source fit fixed in each pair.", size=9.85, color=SOFT)
    save(fig, output, "graph_comparison")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    comparison(args.root, args.output)


if __name__ == "__main__":
    main()
