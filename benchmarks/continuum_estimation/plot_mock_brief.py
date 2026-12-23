"""Make a one-page discussion figure from the three saved mock tables."""

import argparse
from pathlib import Path

from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from plot_motion import GRID, INK, ORANGE, SOFT, TEAL, plt, save, style


def brief(root, output):
    estimates = pd.read_csv(root/"review"/"estimates.csv")
    spectra = estimates[(estimates.sources == 10) & (estimates.model == "free")
                        & (estimates.fraction == 1.)].set_index(["method", "name"])
    parts = pd.read_csv(root/"parts.csv")
    fit = parts[(parts.model == "fixed") & (parts.name == "cygX3")
                & (parts.method == "pointing")].set_index("sources").loc[[9, 10]]
    pairs = pd.read_csv(root/"review"/"added_source.csv")
    if len(pairs) != 15 or len(fit) != 2 or len(spectra) != 36:
        raise ValueError("Expected all 15 comparisons, both fits and the 10-template Crab spectra.")
    fig = plt.figure(figsize=(8.5, 11))
    def label(x, y, text, size=10., color=INK, bold=False, align="left"):
        fig.text(x, y, text, color=color, weight="bold" if bold else "normal", ha=align, size=size)
    def rule(y):
        fig.add_artist(Line2D([.064, .936], [y, y], transform=fig.transFigure, lw=.8, color=GRID))
    label(.064, .951, "COSI    /    CONTINUUM BACKGROUND", 9.2, TEAL, True)
    label(.936, .951, "DC4 SIMULATION     •     14 WEEKS", 9.2, SOFT, True, "right")
    label(.064, .902, "The Crab and a crowded Cygnus field", 21.8, INK, True)
    label(.064, .869, "I used the detector response and pointing history to fit the combined observation.", 11.)
    label(.064, .848, "I then checked how much each simulated source contributed to the result.", 11.)
    rule(.826)
    label(.064, .793, "01    How close was the Crab spectrum?", 14.6, INK, True)
    label(.064, .768, "Three free bands, ten templates. Bars show counting noise with the weights held fixed.", 9.9, SOFT)
    left = fig.add_axes([.16, .576, .735, .135])
    style(left)
    left.grid(axis="y", color=GRID, lw=.65)
    left.axhline(0., color=INK, lw=1., dashes=(3, 2))
    left.set_ylim(-.043, .27)
    left.set_xticks(range(3), ["100–300 keV", "300–1,000 keV", "1,000–10,000 keV"])
    left.set_xlim(-.49, 2.49)
    left.set_yticks([0., .1, .2])
    left.yaxis.set_major_formatter(PercentFormatter(1., 0))
    left.set_ylabel("Flux error", color=SOFT, size=9.8, labelpad=5)
    for n, (key, caption, color, marker) in enumerate([
            ("frozen", "Original detector weights", TEAL, "o"),
            ("pointing", "Degrees 7–12 with pointing integral", ORANGE, "^")]):
        data = spectra.loc[[(key, j) for j in ("Crab_below", "Crab", "Crab_above")]]
        pos = np.arange(3)+(n-.5)*.355
        left.errorbar(pos, data.offset, yerr=data.noise, fmt=marker, ms=6.2, color=color,
                      capsize=2.8, lw=1.35, label=caption)
        for x, row in zip(pos, data.itertuples()):
            left.text(x, row.offset+row.noise+.007, f"{row.offset:+.2%}", color=color,
                      va="bottom", ha="center", weight="bold", size=8.8,
                      bbox=dict(facecolor="white", edgecolor="none", pad=1.))
    left.legend(ncol=2, loc="lower center", bbox_to_anchor=(.5, 1.01), frameon=False,
                fontsize=9.1, columnspacing=2., handletextpad=.25)
    rule(.526)
    label(.064, .489, "02    Why did Cygnus X-3 go negative?", 14.6, INK, True)
    label(.064, .463, "I used the pointing integral with fixed spectra and added the light curve of MAXI J1820+070.", 9.9, SOFT)
    ax = fig.add_axes([.255, .258, .651, .15])
    style(ax)
    ax.set_xlim(-5.3, 7.5)
    ax.set_ylim(3.69, -.6)
    ax.set_yticks([0, 1, 2, 3.22], ["X-3 events", "X-1 events", "MAXI events", "Fitted X-3"])
    ax.set_xticks([-4, -2, 0, 2, 4, 6])
    ax.axhline(2.61, color=GRID, lw=.8)
    ax.axvline(0, color=INK, lw=1.)
    ax.grid(axis="x", color=GRID, lw=.65)
    for i, (text, color) in enumerate([("9 templates", TEAL), ("10 templates with MAXI", ORANGE)]):
        y = np.array([0, 1, 2, 3.22])+(i-.5)*.39
        values = fit[["cygX3", "cygX1_hard", "MAXIJ1820", "sum"]].iloc[i]
        ax.barh(y, values, height=.305, label=text, color=color)
        for pos, val in zip(y, values):
            ax.text(val+np.sign(val)*.11, pos, f"{val:+.2f}".replace("-", "−"), va="center",
                    color=color, size=8.3, weight="bold", ha="left" if val >= 0 else "right")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(.46, .99), fontsize=9.3, ncol=2)
    ax.set_xlabel("Contribution / nominal X-3 flux at 300–1,000 keV", labelpad=6, size=9.6, color=SOFT)
    label(.064, .187, "I’ve shown three contributors. The fitted total includes all other sources and the background.", 9.15, SOFT)
    rule(.166)
    wins = int((pairs["drop"] > 0.).sum())
    label(.064, .133, f"Adding MAXI improved count prediction in {wins} of 15 paired comparisons.", 11.6, INK, True)
    label(.064, .105, "The X-3 events contributed nearly the same flux in both fits. The change came mostly", 10., INK)
    label(.064, .084, "from the MAXI correction. I’d check the bright-source responses before changing the map.", 10., INK)
    label(.064, .038, "COSI Data Challenge 4    /    One mock observation    /    All 15 comparisons use the same 80/20 split.", 8.6, SOFT)
    save(fig, output, "mock_brief")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    brief(args.root, args.output)


if __name__ == "__main__":
    main()
