"""Locate the low-energy Band excess and refit selected parts of the DC3 mask."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from energy_fit import band_cell_weights


def select_masked_angles(mask, edges, low, high):
    """Select whole scatter-angle bins inside [low, high) under the source mask."""
    if (len(edges) != mask.shape[1] + 1 or low not in edges or high not in edges
            or low >= high or np.any(np.diff(edges) <= 0)):
        raise ValueError("Choose an increasing interval on the scatter-angle edges.")
    keep = (edges[:-1] >= low) & (edges[1:] <= high)
    return mask & keep[None, :, None]


def read_axes(directory, data):
    import astropy.units as u
    from cosipy.background_estimation import ContinuumEstimationInterp

    metadata = json.loads((directory / "inputs.json").read_text())
    path = metadata["inputs"]["combined"]["path"]
    histogram, observed = ContinuumEstimationInterp.load_projected_data(path)
    np.testing.assert_array_equal(observed, data["counts"])
    return histogram.axes["Em"].edges.to_value(u.keV), histogram.axes["Phi"].edges.to_value(u.deg)


def compare_original(directory, data, truth, window):
    """Refit the three saved ring GCN maps after swapping the selected masked cells."""
    from compare_recovery import fit_fill

    counts, mask = data["counts"], data["mask"]
    templates = {"band": (data["band"], float(data["flux"]))}

    def evaluate(background):
        return fit_fill(counts, background, mask, data["response"], data["edges"], templates)

    reference = evaluate(truth)
    patterns = np.load(directory / "patterns_4_None.npy")
    rows = []
    for seed in range(3):
        spiking = np.load(directory / f"ring_spiking_{seed}.npy")
        hybrid = np.where(window, patterns, spiking)
        for method, estimate in (("spiking", spiking), ("hybrid", hybrid)):
            np.testing.assert_array_equal(estimate[~mask], counts[~mask])
            for model, result in evaluate(estimate).items():
                control = reference[model]
                index = result["index"]
                rows.append(dict(method=method, seed=seed, fit=model, flux=result["flux"],
                                 flux_shift=result["flux"] / control["flux"] - 1,
                                 index=index, index_shift=None if index is None else index - control["index"],
                                 at_bound=result["at_bound"], seconds=result["seconds"]))
    return rows


def main():
    from check_injections import paired_counts
    from compare_tutorial_fits import fit_template_amplitudes
    from prepare_recovery import write_rows

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Frozen DC3 inputs")
    parser.add_argument("energy", type=Path, help="Output from energy_trials.py")
    parser.add_argument("output", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=[307, 308, 309])
    parser.add_argument("--original-maps", type=Path, help="Saved ring spiking and rank 4 maps")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data = np.load(args.directory / "data.npz")
    mask, band = data["mask"], data["band"]
    truth = np.load(args.directory / "reference.npy")
    measured, phi = read_axes(args.directory, data)
    parts = np.load(args.energy / "components.npz")
    components = parts["components"]
    np.testing.assert_allclose(components.sum(0), band, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(parts["edges"][[0, 3]], [100., 398.107])
    low_energy = components[:3].sum(0)
    # Chosen on the background-only spiking fit for seed 307.
    peak = select_masked_angles(mask, phi, 84, 90)
    window = select_masked_angles(mask, phi, 78, 102)

    np.testing.assert_allclose(measured[[0, 2]], [100., 251.189])
    low_window = window.copy()
    low_window[2:] = False

    if args.original_maps:
        original = compare_original(args.original_maps, data, truth, window)
        write_rows(args.output / "original.csv", original)

    def fit(observed, background):
        return fit_template_amplitudes(observed, band, background)[0]

    for seed in args.seeds:
        with (args.energy / f"energy_{seed}.csv").open() as stream:
            previous = list(csv.DictReader(stream))
        planes, results = [], []
        for level, counts in paired_counts(truth, band, seed):
            patterns = np.load(args.energy / f"patterns_{seed}_{level}.npy")
            spiking = np.load(args.energy / f"spiking_{seed}_{level}.npy")
            maps = {"spiking": spiking, "patterns": patterns,
                    "hybrid": np.where(window, patterns, spiking)}
            if level == 0:
                for method in ("continuous", "fill"):
                    maps[method] = np.load(args.energy / f"{method}_{seed}_{level}.npy")

            for method, background in maps.items():
                start = perf_counter()
                np.testing.assert_array_equal(background[~mask], counts[~mask])
                scale, norm = fit(counts, background)
                weights = band_cell_weights(counts, band, background, scale, norm)
                np.testing.assert_allclose((band * weights).sum(), scale, atol=1e-5)
                low = (low_energy * weights).sum(axis=-1)
                by_phi = low.sum(axis=0)
                if method != "hybrid":
                    rows = [r for r in previous if r["method"] == method and float(r["injected"]) == level]
                    if len(rows) != len(components):
                        raise ValueError("Incomplete true-energy comparison.")
                    previous_edges = [float(row["high_keV"]) for row in rows]
                    np.testing.assert_allclose(previous_edges, parts["edges"][1:])
                    expected = sum(float(row["band_contribution"]) for row in rows[:3])
                    np.testing.assert_allclose(scale, float(rows[0]["band_scale"]), atol=1e-7)
                    np.testing.assert_allclose(low.sum(), expected, atol=1e-6)
                if level == 0:
                    for i, j in np.ndindex(low.shape):
                        planes.append(dict(seed=seed, method=method,
                                           em_low_keV=measured[i], em_high_keV=measured[i + 1],
                                           phi_low_deg=phi[j], phi_high_deg=phi[j + 1],
                                           contribution=low[i, j]))
                # Only these diagnostic refits have access to the simulated mean.
                restored_peak = fit(counts, np.where(peak, truth, background))[0]
                restored_window = fit(counts, np.where(window, truth, background))[0]
                restored_low = fit(counts, np.where(low_window, truth, background))[0]
                results.append(dict(seed=seed, method=method, injected=level,
                                    band_scale=scale, background_norm=norm,
                                    low_energy=low.sum(), max_phi_low_deg=phi[by_phi.argmax()],
                                    peak=by_phi[phi[:-1] == 84].item(),
                                    window=by_phi[(phi[:-1] >= 78) & (phi[:-1] < 102)].sum(),
                                    restored_peak=restored_peak, restored_window=restored_window,
                                    restored_low_window=restored_low, seconds=perf_counter() - start))
        write_rows(args.output / f"planes_{seed}.csv", planes)
        write_rows(args.output / f"refits_{seed}.csv", results)
        print("Finished", seed, flush=True)


if __name__ == "__main__":
    main()
