"""Compare spectral shifts and trace the masked errors by energy and graph depth."""

import argparse
import csv
from pathlib import Path

import healpy as hp
import matplotlib.pyplot as plt
import numpy as np

from analyze_mask_geometry import distance_to_visible
from prepare_recovery import write_rows
from residual_recovery import make_features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--tables", nargs="+", default=["comparison.csv"])
    args = parser.parse_args()
    folder = args.directory
    results = {}
    for name in args.tables:
        with (folder / name).open() as stream:
            for row in csv.DictReader(stream):
                if row["method"] != "reference":
                    results.setdefault(row["method"], {})[row["fit"]] = row

    data = np.load(folder / "data.npz")
    counts, mask, band = data["counts"], data["mask"], data["band"]
    truth = np.load(folder / "reference.npy")
    pixels = mask.shape[-1]
    neighbors = hp.get_all_neighbours(hp.npix2nside(pixels), np.arange(pixels)).T
    distance = np.array([distance_to_visible(~plane, neighbors)
                         for plane in mask.reshape(-1, pixels)]).reshape(mask.shape)
    shape = (-1, pixels)
    baseline, _ = make_features(counts.reshape(shape), mask.reshape(shape))
    rows = []
    methods = sorted(results, key=lambda method: (method.startswith("joint"), method))
    for method in methods:
        if method == "interpolation":
            estimate = baseline.numpy().reshape(counts.shape)
        else:
            estimate = np.load(folder / f"{method}.npy")
        error = estimate - truth
        for energy in range(mask.shape[0]):
            for depth in np.unique(distance[energy][mask[energy]]):
                selected = distance[energy] == depth
                residual = error[energy][selected]
                rows.append(dict(method=method, Em_bin=energy, hops=depth, cells=residual.size,
                                 signed_counts=residual.sum(), mae=np.abs(residual).mean(),
                                 band_counts=band[energy][selected].sum()))
    write_rows(folder / "masked_residuals.csv", rows)

    figure, axes = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained")
    for column, color, label in (("all_power_law", "#087e83", "Free power law"),
                                 ("band", "#b45309", "Fixed Band")):
        shifts = [100 * float(results[m][column]["shift"]) for m in methods]
        axes[0].scatter(shifts, range(len(methods)), label=label, color=color)
    axes[0].axvline(0, color="0.6", lw=1)
    axes[0].set_yticks(range(len(methods)), [m.replace("_", " ") for m in methods])
    axes[0].invert_yaxis()
    axes[0].set(xlabel="Flux shift from matched reference (%)", title="All-cell fits")
    axes[0].legend(frameon=False)
    for method in ("interpolation", "residual_0", "joint_8"):
        sample = [row for row in rows if row["method"] == method]
        if sample:
            residuals = [sum(r["signed_counts"] for r in sample if r["Em_bin"] == energy)
                         for energy in range(len(mask))]
            axes[1].plot(np.arange(len(mask)), np.array(residuals) / 1000, marker="o",
                         label=method.replace("_", " "))
    axes[1].axhline(0, color="0.6", lw=1)
    axes[1].set(xlabel="Measured energy bin", ylabel="Excess counts (thousands)",
                title="Estimated minus simulated background inside mask")
    axes[1].legend(frameon=False)
    figure.suptitle("DC3 Crab at 60% response containment")
    figure.savefig(folder / "recovery.png", dpi=160)
    plt.close(figure)


if __name__ == "__main__":
    main()
