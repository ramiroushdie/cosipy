"""Rebuild the DC4 figures from the compact review tables alone."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd


INK = "#142d41"
SOFT = "#485d6b"
GRID = "#d8e1e6"
TEAL = "#006c69"
ORANGE = "#b7481b"
FIELDS = [("Crab", 1., "Crab"), ("Crab", .03, "3% Crab"), ("CenA", 1., "Centaurus A"),
          ("cygX3", 1., "Cygnus X-3"), ("NGC_4151", 1., "NGC 4151"), ("NGC_1068", 1., "NGC 1068")]


def style(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7, labelsize=10, colors=SOFT)
    ax.set_axisbelow(True)


def save(fig, output, name):
    output.mkdir(exist_ok=True, parents=True)
    fig.savefig(output/f"{name}.png", dpi=180)
    fig.savefig(output/f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def heading(fig, title, subtitle):
    fig.text(.05, .921, title, color=INK, size=18, weight="bold")
    fig.text(.05, .86, subtitle, color=SOFT, size=10.6)


def recovery(root, output):
    """Compare the signed amplitudes with the same background draws before injection."""
    data = pd.read_csv(root/"draws.csv", keep_default_na=False)
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 5.7))
    fig.subplots_adjust(left=.177, right=.95, top=.72, bottom=.2, wspace=.22)
    heading(fig, "How much of each source did I recover?",
            "COSI DC4 simulations    /    300–1,000 keV    /    32 paired Poisson draws per position")
    for i, (ax, kind, title, ideal, color) in enumerate(zip(
            axes, ["events", "null"], ["With the source", "Background alone"], [1., 0.], [TEAL, ORANGE])):
        style(ax)
        ax.set_title(title, loc="left", weight="bold", pad=12, size=12)
        ax.set_ylim(5.57, -.57)
        ax.set_xlim(ideal-.98, ideal+.98)
        ax.set_xticks(ideal+np.array([-.8, -.4, 0, .4, .8]))
        ax.set_yticks(range(6), [f[2] if i == 0 else "" for f in FIELDS])
        ax.axvline(ideal, color=INK, ls=(0, (3, 3)), lw=1.1)
        ax.grid(axis="x", color=GRID, lw=.65)
        for j, (name, level, _) in enumerate(FIELDS):
            group = data[(data.name == name) & (data.method == kind)
                         & (data.injected == (level if kind == "events" else 0.))]
            values = group["scale"].to_numpy()/level
            if len(values) != 32 or not np.isfinite(values).all():
                raise ValueError("The plot needs all 32 draws for each field.")
            lo, middle, hi = np.quantile(values, [.16, .5, .84])
            ax.hlines(j, lo, hi, color=color, lw=3.)
            ax.scatter(middle, j, s=72, color=color, zorder=3, edgecolor="white", lw=1.1)
            ax.text(hi+.055, j, format(middle, ".3f" if abs(middle) < .005 else ".2f").replace("-", "−"), color=color,
                    size=9.4, va="center", weight="bold")
        ax.set_xlabel("Fraction of the input flux", color=SOFT, labelpad=8, size=10)
    fig.text(.05, .067, "Dots show the median. Lines span the 16th to 84th percentiles. Dashed lines mark the inputs.",
             color=INK, size=9.6)
    fig.text(.05, .03, "Each null uses the same scale as its injection. Both Crab rows share a null. All fields share one simulated background.",
             color=SOFT, size=9.)
    save(fig, output, "recovery")


def tradeoff(root, output):
    """Compare the apparent spectral improvement with the second grid of empty fields."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.65), gridspec_kw={"width_ratios": [1., 1.35]})
    fig.subplots_adjust(left=.105, right=.962, top=.712, bottom=.265, wspace=.32)
    heading(fig, "A closer Crab spectrum came with larger false signals",
            "COSI DC4 simulations    /    One bright source and 36 positions with no injected point source")
    left, right = axes
    for ax in axes:
        style(ax)
        ax.grid(axis="y", lw=.65, color=GRID)
    left.set_title("Crab spectrum", loc="left", pad=12, size=12, weight="bold")
    left.axhline(1., lw=1.1, color=INK, ls=(0, (4, 3)))
    left.set_xticks([0, 1, 2], ["100–300", "300–1,000", "1,000–10,000"])
    left.tick_params(axis="x", labelsize=9)
    left.set_xlabel("True energy (keV)", labelpad=9)
    left.set_ylabel("Recovered / injected flux", labelpad=8)
    left.set_ylim(.8, 1.26)
    left.set_xlim(-.45, 2.48)
    right.set_title("Background alone", loc="left", pad=12, size=12, weight="bold")
    right.axhspan(-1.96, 1.96, color="#e3eee9", lw=0, zorder=0)
    right.axhline(0, color=SOFT, lw=.65)
    right.set_ylim(-14, 14)
    right.set_yticks([-12, -6, 0, 6, 12])
    right.set_xticks([5.5, 17.5, 29.5], ["−30°", "0°", "+30°"])
    right.set_xlim(-1., 36.)
    right.set_xlabel("Galactic latitude", labelpad=9)
    right.set_ylabel("Signed flux / counting noise", labelpad=8)
    for x in [11.5, 23.5]:
        right.axvline(x, color=GRID, lw=.9)
    handles = []
    for prefix, color, marker, label, dx in [
            ("", TEAL, "o", "Original detector fit", -.085),
            ("window_", ORANGE, "^", "Degrees 5 and 6 only", .085)]:
        data = pd.read_csv(root/f"{prefix}bands.csv")
        row = data[(data.name == "Crab") & (data.injected == 1)].iloc[0]
        left.errorbar(np.arange(3)+dx, [row.below, row.band, row.above],
                      [row.below_noise, row.band_noise, row.above_noise],
                      color=color, ms=7.7, fmt=marker,
                      linestyle="none", capsize=3, lw=1.35)
        control = pd.read_csv(root/f"{prefix}positions.csv").sort_values(["latitude", "longitude"])
        values = control.standardized.to_numpy()
        right.scatter(np.arange(len(values))+2*dx, values, marker=marker, s=28, color=color,
                      edgecolor="white", linewidth=.35, zorder=3)
        outside = int((np.abs(values)>1.96).sum())
        handles.append(Line2D([], [], marker=marker, color=color, linestyle="none", ms=7.,
                              label=f"{label}  ·  {outside}/{len(values)} outside the shaded range"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .16),
               ncol=2, frameon=False, handletextpad=.25, columnspacing=2., fontsize=9.6)
    fig.text(.05, .064, "Error bars show one unit of counting noise. Shading marks ±1.96 units. Each group covers 12 Galactic longitudes.",
             color=SOFT, size=9.4)
    fig.text(.05, .029, "I chose the narrower angular range after inspecting the Crab. These comparisons use the same observation.",
             color=SOFT, size=9.4)
    save(fig, output, "spectrum_and_controls")


def residuals(root, output):
    """Show two different projections of exactly the same signed background error."""
    data = pd.read_csv(root/"Crab_residuals.csv").sort_values("bin")
    edges = np.r_[data.lower_keV.to_numpy(), data.upper_keV.iloc[-1]]
    fig, axes = plt.subplots(2, 1, figsize=(9.4, 6.2), sharex=True)
    fig.subplots_adjust(left=.15, right=.955, bottom=.196, top=.759, hspace=.50)
    heading(fig, "Which background errors look like the Crab?",
            "COSI DC4 simulations    /    Estimated background minus simulated background    /    19 measured energy bins")
    for i, (ax, values, title, unit) in enumerate(zip(axes,
            [data.difference/1000., data.background_projection*100.],
            ["Background count error", "Contribution to the source projection"],
            ["Thousands of counts", "% of Crab flux"])):
        style(ax)
        ax.grid(axis="y", color=GRID, linewidth=.6)
        ax.axvspan(edges[0], edges[3], color="#eef1f4", zorder=0)
        ax.set_xscale("log")
        ax.set_xlim(edges[0], edges[-1])
        ax.set_title(title, loc="left", weight="bold", size=11, pad=7)
        ax.set_ylabel(unit, size=9.75, labelpad=8)
        ax.bar(edges[:-1], values, width=np.diff(edges), align="edge", color=np.where(values<0, ORANGE, TEAL),
               linewidth=.8, edgecolor="white", zorder=2)
        ax.axhline(0., color=INK, lw=.9, zorder=3)
        ax.minorticks_off()
        if i == 1:
            ax.set_xticks([100, 207, 500, 1000, 2000, 5000, 10000],
                          ["100", "207", "500", "1,000", "2,000", "5,000", "10,000"])
            ax.set_xlabel("Measured energy (keV)", labelpad=8)
    fig.text(.05, .068, "The gray bins enter the map. I excluded them from the source fit. A positive projection means the background error resembles the source.",
             size=8.85, color=SOFT)
    fig.text(.05, .033, "I summed the count error across all directions and pointings. I weighted the same error by the source contrast in the second panel.",
             size=8.85, color=SOFT)
    save(fig, output, "background_residuals")


def map_scores(root, output):
    data = pd.read_csv(root/"map_scores.csv")
    fig, ax = plt.subplots(figsize=(8.6, 4.75))
    fig.subplots_adjust(left=.205, right=.942, bottom=.231, top=.77)
    heading(fig, "How much did pooling improve count prediction?",
            "COSI DC4 simulations    /    80% for fitting and 20% for scoring    /    Three splits per field")
    style(ax)
    ax.set_xlim(0., .00625)
    ax.set_ylim(4.5, -.5)
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1., decimals=1))
    ax.grid(axis="x", color=GRID, lw=.7)
    fields = [f for f in FIELDS if f[1] == 1.]
    ax.set_yticks(range(len(fields)), [f[2] for f in fields])
    for i, (name, _, _) in enumerate(fields):
        values = data[data.name == name].sort_values("seed").improvement.to_numpy()
        ax.hlines(i, 0, np.median(values), color="#b4d9d1", lw=5)
        ax.scatter(values, i+np.linspace(-.18, .18, 3), color=TEAL, s=38, edgecolor="white", lw=.6, zorder=3)
        ax.text(values.max()+.00009, i, f"{np.median(values):.3%}", va="center", size=9, color=TEAL)
    ax.set_xlabel("Reduction in held-out Poisson deviance", labelpad=9)
    fig.text(.05, .060, "Each dot compares the same held-out events. Labels give the median drop relative to fitting each plane separately.",
             color=SOFT, size=8.9)
    fig.text(.05, .023, "Both maps use the same source fit. This check measures total-count prediction.", color=SOFT, size=8.9)
    save(fig, output, "map_prediction")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plt.rcParams.update({"text.color": INK, "axes.labelcolor": SOFT, "axes.titlecolor": INK,
                         "font.family": "DejaVu Sans", "font.size": 10., "pdf.fonttype": 42})
    for plot in (recovery, tradeoff, residuals, map_scores):
        plot(args.review, args.output)


if __name__ == "__main__":
    main()
