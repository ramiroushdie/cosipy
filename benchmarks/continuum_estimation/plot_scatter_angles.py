"""Plot the signed contribution to the false Band amplitude by scatter angle."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[407, 408, 409])
    args = parser.parse_args()
    all_rows = []
    for seed in args.seeds:
        with (args.directory / f"planes_{seed}.csv").open() as stream:
            all_rows.extend(csv.DictReader(stream))
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.6), sharex=True, layout="constrained")
    methods = [("spiking", "Spiking GCN", "#b23f18"), ("patterns", "Four patterns", "#17699a"),
               ("hybrid", "Combined fill", "#00816c")]
    for method, label, color in methods:
        rows = [row for row in all_rows if row["method"] == method]
        values = np.array([float(row["contribution"]) for row in rows])
        planes = values.reshape(len(args.seeds), 10, 30)
        centers = np.array([(float(r["phi_low_deg"]) + float(r["phi_high_deg"])) / 2
                            for r in rows[:30]])
        summed = planes.sum(axis=1)
        axes[0].plot(centers, np.median(summed, axis=0), color=color, lw=2, label=label)
        axes[0].fill_between(centers, summed.min(0), summed.max(0), color=color, alpha=0.2)
        if method == "spiking":
            for i, shade in enumerate(("#b23f18", "#17699a", "#00816c")):
                row = rows[i * 30]
                band = f'{float(row["em_low_keV"]):.0f}–{float(row["em_high_keV"]):.0f} keV'
                axes[1].plot(centers, np.median(planes[:, i], axis=0), color=shade, lw=2, label=band)

    axes[0].set_title("Background only   /   100–398 keV true energy", loc="left")
    axes[1].set_title("Spiking GCN   /   first three measured energy bins", loc="left")
    for ax in axes:
        ax.axvspan(78, 102, color="#87939d", alpha=0.14, zorder=-1)
        ax.axhline(0, color="#657481", linewidth=0.8)
        ax.spines[["right", "top"]].set_visible(False)
        ax.legend(frameon=False, loc="upper right", fontsize=9)
        ax.set_xlim(0, 180)
    axes[1].set_xticks(np.arange(0, 181, 15))
    axes[1].set_xlabel("Compton scatter angle (degrees)")
    fig.supylabel("Contribution to fitted amplitude (Crab units)", fontsize=11)
    fig.savefig(args.directory / "angles.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    main()
