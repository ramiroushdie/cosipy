"""Rebuild the full mock figures from the small review tables."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from plot_motion import GRID, INK, ORANGE, SOFT, TEAL, heading, plt, save, style
from plot_pointing import OPTIONS, legend


def spectrum(root, output):
    """Show all three fitted Crab bands and the change with the source list."""
    data = pd.read_csv(root/"review"/"estimates.csv")
    data = data[(data.model == "free") & (data.fraction == 1.)]
    keys = ["Crab_below", "Crab", "Crab_above"]
    fig, axes = plt.subplots(1, 2, figsize=(10.7, 6.1), gridspec_kw={"width_ratios": [1.27, 1.]})
    fig.subplots_adjust(left=.102, right=.962, top=.709, bottom=.227, wspace=.23)
    heading(fig, "How much of the Crab did I recover in the full mock sky?",
            "COSI DC4 simulation    /    14 weeks    /    Three fluxes fit together with the other sources")
    legend(fig, .844)
    bands, sizes = axes
    for ax, title in zip(axes, ["Crab spectrum with 10 templates", "300–1,000 keV band"]):
        style(ax)
        ax.set_title(title, loc="left", pad=10, color=INK, weight="bold", size=11.6)
        ax.axhline(1., color=INK, lw=1., dashes=(3., 3.))
        ax.grid(axis="y", lw=.6, color=GRID)
    bands.set_xticks([0, 1, 2], ["100–300", "300–1,000", "1,000–10,000"])
    bands.set_xlim(-.48, 2.53)
    bands.set_ylim(.96, 1.25)
    bands.set_ylabel("Recovered flux / nominal input", labelpad=9, color=SOFT)
    bands.set_xlabel("True energy (keV)", color=SOFT, labelpad=8)
    sizes.set_xticks(range(4), ["5", "8", "9", "10"])
    sizes.set_xlim(-.35, 3.34)
    sizes.set_ylim(.976, 1.148)
    sizes.set_xlabel("Source templates in fit", color=SOFT, labelpad=8)
    for k, (method, _, color, marker) in enumerate(OPTIONS):
        subset = data[data.method == method]
        triplet = subset[subset.sources == 10].set_index("name").loc[keys]
        middle = subset[subset.name == "Crab"].set_index("sources").loc[[5, 8, 9, 10]]
        bands.errorbar(np.arange(3)+.19*(k-1), triplet.scale, yerr=triplet.noise,
                       fmt=marker, color=color, ms=7., mec="white", mew=.7, capsize=2.5, lw=1.4)
        sizes.plot(range(4), middle.scale, color=color, marker=marker, lw=1.5, ms=7.,
                   mec="white", mew=.7)
    fig.text(.05, .089, "The dashed line marks the simulated input. Error bars show counting noise with the fit weights held fixed.",
             color=INK, size=9.7)
    fig.text(.05, .048, "The ninth template adds Cygnus X-1. The tenth adds MAXI J1820+070 and its light curve. All fits use the same events.",
             color=SOFT, size=9.4)
    save(fig, output, "mock_crab")


def cygnus(root, output):
    """Decompose each signed estimate after fixing its own source weights."""
    data = pd.read_csv(root/"parts.csv")
    data = data[(data.method == "pointing") & (data.model == "fixed") & (data.name == "cygX3")]
    data = data.set_index("sources").loc[[9, 10]]
    keys = ["cygX3", "cygX1_hard", "MAXIJ1820", "Crab", "other", "background", "sum"]
    np.testing.assert_allclose(data[keys[:-1]].sum(axis=1), data["sum"], atol=1.e-9)
    labels = ["Cygnus X-3", "Cygnus X-1", "MAXI J1820+070", "Crab", "Other sources",
              "Background", "Fitted X-3"]
    fig, ax = plt.subplots(figsize=(9.65, 6.5))
    fig.subplots_adjust(left=.202, right=.951, top=.748, bottom=.196)
    heading(fig, "What moved the Cygnus X-3 estimate below zero?",
            "COSI DC4 simulation    /    Fixed spectra    /    Pointing integral    /    300–1,000 keV")
    style(ax)
    y = np.r_[np.arange(6), 6.47]
    ax.set_yticks(y, labels)
    ax.set_xlim(-5.35, 7.38)
    ax.set_ylim(7.08, -.56)
    ax.set_xticks(range(-4, 7, 2))
    ax.grid(axis="x", lw=.6, color=GRID)
    ax.axvline(0., color=INK, lw=1.)
    ax.axhline(5.74, color=GRID, lw=1.)
    ax.set_xlabel("Signed contribution / nominal Cygnus X-3 flux", labelpad=7, color=SOFT)
    ax.get_yticklabels()[-1].set_weight("bold")
    for i, (caption, color) in enumerate([("9 templates", TEAL), ("10 templates including MAXI", ORANGE)]):
        values = data[keys].iloc[i].to_numpy()
        rows = y + (i-.5)*.384
        ax.barh(rows, values, .305, color=color, label=caption)
        for j, (pos, value) in enumerate(zip(rows, values)):
            right = value >= 0.
            text = f"{value:+.2f}".replace("-", "−")
            ax.text(value+(.11 if right else -.11), pos, text, color=color, size=9.,
                    weight="bold" if j in (2, 6) else "normal", ha="left" if right else "right", va="center")
    ax.legend(loc="lower center", bbox_to_anchor=(.465, 1.01), ncol=2, frameon=False, fontsize=10.2)
    fig.text(.05, .078, "I fit the combined observation first. Then I applied each fit’s weights to the individual simulated components.",
             size=9.5, color=INK)
    fig.text(.05, .039, "Negative values show how much the fit subtracts. The X-3 events themselves contributed about 0.92 in both fits.",
             size=9.3, color=SOFT)
    save(fig, output, "cygnus_components")

def leakage(root, output):
    """Contrast the response at each bright source with its contribution to X-3."""
    frame = pd.read_csv(root/"review"/"cross_energy.csv")
    grid = np.geomspace(100., 10000., 20)
    bins = np.arange(3, 9)
    labels = [f"{grid[e]:.0f}–{grid[e+1]:.0f}" for e in bins]
    fig, axes = plt.subplots(2, 1, figsize=(9.65, 6.8), sharex=True, sharey=True)
    fig.subplots_adjust(left=.118, right=.963, top=.72, bottom=.207, hspace=.44)
    heading(fig, "Does a bright source spill into X-3 as predicted?",
            "COSI DC4 simulation    /    Pointing integral    /    First six measured-energy bins used in the fit")
    for i, (ax, name, title) in enumerate(zip(axes, ("cygX1_hard", "MAXIJ1820"),
                                              ("Cygnus X-1", "MAXI J1820+070"))):
        data = frame[(frame.method == "pointing") & (frame.source == name)].set_index("energy").loc[bins]
        style(ax)
        ax.axhline(1., lw=1., color=INK, dashes=(3, 3))
        ax.grid(axis="y", lw=.6, color=GRID)
        ax.set_ylim(.76, 1.076)
        ax.set_yticks([.8, .9, 1.], ["80%", "90%", "100%"])
        ax.set_title(title, loc="left", size=11.6, pad=6., weight="bold", color=INK)
        for key, label, color, marker in (("self", "At its own position", TEAL, "o"),
                                           ("cross", "In the X-3 measurement", ORANGE, "^")):
            ratio = data[key+"_events"]/data[key+"_model"]
            ax.plot(bins, ratio, marker=marker, color=color, lw=1.75, ms=7., mec="white", mew=.6, label=label)
        if i == 0:
            fig.legend(*ax.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5, .841),
                       ncol=2, frameon=False, fontsize=10.4)
    axes[1].set_xticks(bins, labels)
    axes[1].set_xlabel("Measured energy (keV)", labelpad=7, color=SOFT)
    fig.text(.026, .464, "Simulated / predicted contribution", rotation=90, va="center", size=10, color=SOFT)
    fig.text(.05, .079, "I compared each simulated component with the predicted score for its nominal spectrum. The dashed line marks agreement.",
             size=9.25, color=INK)
    fig.text(.05, .042, "These are contributions before the joint source fit. The linked table includes all 16 measured-energy bins.",
             size=9.3, color=SOFT)
    save(fig, output, "cygnus_response")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    for figure in (spectrum, cygnus, leakage):
        figure(args.root, args.output)


if __name__ == "__main__":
    main()
