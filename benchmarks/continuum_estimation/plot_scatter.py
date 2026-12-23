"""Show where bright neighbors affect the signed Cygnus X-3 measurement."""

import argparse
from pathlib import Path

from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np
import pandas as pd

from plot_motion import INK, ORANGE, SOFT, TEAL, heading, plt, save, style


def angle_plot(root, output):
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 6.1))
    fig.subplots_adjust(left=.115, right=.96, bottom=.255, top=.734, wspace=.17)
    heading(fig, "Where did the Cygnus X-3 fit lose flux?",
            "COSI DC4 simulation    /    Fixed pointing weights    /    Contribution to X-3 from the difference in each bright source’s response")
    colors = LinearSegmentedColormap.from_list("signed", [ORANGE, "#f5f7f8", TEAL])
    limits = TwoSlopeNorm(vmin=-.7, vcenter=0., vmax=.2)
    for ax, key, title in zip(axes, ["cygX1_hard", "MAXIJ1820"], ["Cygnus X-1", "MAXI J1820+070"]):
        data = pd.read_csv(root/f"{key}_angle.csv")
        data = data[(data.score == "cygX3") & (data.energy < 9)]
        block = data.pivot_table(index=data.phi//30, columns="energy", values="x3_change", aggfunc="sum")
        if len(data) != 180 or block.shape != (6, 6) or not np.isfinite(block).all().all():
            raise ValueError("Expected six complete scatter sectors and six energy bins.")
        style(ax)
        ax.imshow(block, cmap=colors, norm=limits, aspect="auto", interpolation="nearest")
        ax.set_title(title, color=INK, weight="bold", loc="left", pad=12, fontsize=12.2)
        ax.set_yticks(range(6), [f"{j}–{j+30}°" if key == "cygX1_hard" else "" for j in range(0, 180, 30)])
        bins = data.drop_duplicates("energy").sort_values("energy")
        ax.set_xticks(range(6), [f"{r.low:.0f}–{r.high:.0f}" for r in bins.itertuples()])
        ax.tick_params(axis="x", labelsize=8.1)
        for (j, k), val in np.ndenumerate(block.to_numpy()):
            text = f"{val:+.2f}".replace("-", "−") if abs(val) >= .005 else "0.00"
            ax.text(k, j, text, ha="center", va="center", fontsize=9.4,
                    weight="bold" if abs(val) >= .20 else "normal", color="white" if val < -.43 else INK)
    axes[0].set_ylabel("Scatter angle", color=SOFT, labelpad=6.)
    fig.text(.54, .162, "Measured energy (keV)", color=SOFT, ha="center", size=10.)
    fig.text(.05, .091, "Each cell gives the change in the fitted X-3 amplitude from that neighbor in the X-3 measurement, in units of the input flux.",
             color=INK, size=9.2)
    fig.text(.05, .048, "Orange lowers the estimate. Green raises it. I show the first six fitted bins. The other nine source measurements also enter the fit.",
             color=SOFT, size=9.)
    save(fig, output, "scatter_residuals")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    angle_plot(args.root, args.output)
