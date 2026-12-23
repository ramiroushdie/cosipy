"""Plot the controlled mixtures and the independent choice of source positions."""

import argparse
from pathlib import Path

from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from plot_motion import GRID, INK, ORANGE, SOFT, TEAL, heading, plt, save, style


OPTIONS = [
    ("frozen", "Original", "#5c618c", "D"),
    ("limited", "Degrees 7–12", TEAL, "o"),
    ("pointing", "Degrees 7–12 with pointing integral", ORANGE, "^"),
]


def legend(fig, location):
    artists = [Line2D([], [], marker=marker, color=color, linestyle="none", ms=7., label=caption)
               for _, caption, color, marker in OPTIONS]
    fig.legend(handles=artists, loc="upper center", bbox_to_anchor=(.5, location),
               ncol=3, frameon=False, handletextpad=.25, columnspacing=2., fontsize=10.5)


def field_plot(root, output):
    data = pd.read_csv(root/"fields.csv")
    fig, ax = plt.subplots(figsize=(9.7, 6.8))
    fig.subplots_adjust(left=.208, right=.96, top=.779, bottom=.19)
    heading(fig, "What happens when I fit the sources together?",
            "COSI DC4 simulations    /    300–1,000 keV    /    Same events and spectra in each comparison")
    legend(fig, .838)
    style(ax)
    ax.axvline(1., lw=1.3, color=INK, ls=(0, (3, 3)))
    labels = ["Crab", "Centaurus A", "Cygnus X-3", "NGC 4151", "NGC 1068", "Crab", "4C +71.07"]
    names = ["Crab", "CenA", "cygX3", "NGC_4151", "NGC_1068", "Crab", "4C71p07"]
    fields = ["five"]*5 + ["pair"]*2
    positions = np.array([0, 1, 2, 3, 4, 5.6, 6.6])
    ax.set_yticks(positions, labels)
    ax.set_xlim(-.3, 3.19)
    ax.set_ylim(7.1, -.55)
    ax.grid(axis="x", color=GRID, lw=.6)
    ax.set_xlabel("Recovered flux / nominal input flux", labelpad=7)
    ax.axhline(4.8, color=GRID, lw=.9)
    for y, label in [(1.95, "5 sources"), (6.1, "2 sources")]:
        ax.text(-.169, y, label, rotation=90, va="center", ha="center", weight="bold",
                color=INK, transform=ax.get_yaxis_transform())
    for row, (method, _, color, marker) in enumerate(OPTIONS):
        table = data[data.method == method].set_index(["field", "name"]).loc[list(zip(fields, names))]
        ax.errorbar(table.joint, positions+.21*(row-1), xerr=table.joint_noise, ms=6.4,
                    fmt=marker, color=color, capsize=2., elinewidth=1.2, mec="white", mew=.5)
    fig.text(.05, .09, "I used the five-source mixture to develop the change. I tested the Crab with 4C +71.07 separately.",
             color=INK, size=9.6)
    fig.text(.05, .052, "Lines show one unit of counting noise. The dashed line marks the input. All fields share one background.",
             color=SOFT, size=9.6)
    save(fig, output, "joint_sources")


def control_plot(root, output):
    data = pd.read_csv(root/"controls.csv")
    fig, axes = plt.subplots(3, 1, figsize=(9.6, 6.45), sharex=True, sharey=True)
    fig.subplots_adjust(left=.167, right=.962, top=.76, bottom=.185, hspace=.28)
    heading(fig, "How much flux did I get with no source added?",
            "COSI DC4 simulations    /    36 new positions    /    Crab spectral shape    /    300–1,000 keV")
    legend(fig, .842)
    for ax, lat in zip(axes, [20, 0, -20]):
        style(ax)
        ax.axhline(0, color=INK, lw=.85)
        ax.set_yticks([-4, 0, 4])
        ax.set_ylim(-5.5, 5.5)
        ax.grid(axis="y", color=GRID, lw=.6)
        ax.set_xlim(-5., 352.)
        ax.set_ylabel(f"b = {lat:+d}°" if lat else "b = 0°", labelpad=15, rotation=0,
                      va="center", ha="right", color=INK, weight="bold")
        for j, (method, _, color, marker) in enumerate(OPTIONS):
            table = data[(data.latitude == lat) & (data.method == method)].sort_values("longitude")
            ax.scatter(table.longitude+4.6*(j-1), 1.e4*table.flux, color=color, marker=marker, s=41,
                       zorder=3, edgecolor="white", linewidth=.55)
    axes[-1].set_xticks(np.arange(12)*30+7.5)
    axes[-1].set_xlabel("Galactic longitude (degrees)", labelpad=7)
    fig.text(.05, .075, "Vertical values give signed flux in units of 10⁻⁴ photons cm⁻² s⁻¹. I offset each group horizontally for clarity.",
             color=INK, size=9.6)
    fig.text(.05, .037, "The RMS offset increased from 1.06 to 1.65 with degrees 7–12. The pointing integral brought it to 1.52.",
             color=SOFT, size=9.6)
    save(fig, output, "new_controls")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plt.rcParams.update({"text.color": INK, "axes.labelcolor": SOFT, "axes.titlecolor": INK,
                         "font.family": "DejaVu Sans", "font.size": 10., "pdf.fonttype": 42})
    field_plot(args.review, args.output)
    control_plot(args.review, args.output)


if __name__ == "__main__":
    main()
