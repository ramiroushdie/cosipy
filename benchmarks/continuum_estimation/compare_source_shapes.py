"""Compare the tutorial Band fold with the DC3 and DC4 source-library spectra."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.integrate import trapezoid

from calibrate_continuum import inputs
from compare_tutorial_fits import fit_template_amplitudes
from energy_fit import fit_bins
from joint_recovery import fit_joint
from joint_spectra import bin_fluxes
from prepare_recovery import write_rows


def integrate_table(path, edges):
    """Integrate the piecewise linear spectrum exactly at all bin boundaries."""
    tokens = [line.split() for line in path.read_text().splitlines() if line.strip()]
    if ["IP", "LINLIN"] not in tokens:
        raise ValueError("Expected a linearly interpolated spectrum.")
    x, y = np.array([row[1:] for row in tokens if row[0] == "DP"], dtype=float).T
    if (not np.all(np.diff(x) > 0) or not np.all(np.diff(edges) > 0)
            or not np.isfinite(y).all() or (y < 0).any() or not y.any()
            or edges[0] < x[0] or edges[-1] > x[-1]):
        raise ValueError("Invalid spectrum or requested energy range.")
    areas = []
    for low, high in zip(edges[:-1], edges[1:]):
        grid = np.r_[low, x[(x > low) & (x < high)], high]
        areas.append(trapezoid(np.interp(grid, x, y), grid))
    return np.array(areas)


def library_fluxes(path, edges):
    """Combine spectral shapes at the listed fluxes as a time-averaged control."""
    fields = {}
    for line in path.read_text().splitlines():
        row = line.split()
        if row and row[0].endswith((".Flux", ".Spectrum")):
            fields[row[0]] = row[-1]
    fluxes = np.zeros(len(edges)-1)
    band = 0.
    for key in fields:
        if key.endswith(".Spectrum"):
            table = path.parent / fields[key]
            areas = integrate_table(table, edges)
            scale = float(fields[key.removesuffix(".Spectrum")+".Flux"]) / areas.sum()
            fluxes += areas * scale
            band += integrate_table(table, [300., 1000.])[0] * scale
    if not band > 0:
        raise ValueError("No positive continuum spectrum found.")
    return fluxes, band


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("energy", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--case", choices=["dc3", "full", "exclusive"], required=True)
    parser.add_argument("--alternate", action="store_true")
    parser.add_argument("--degree", type=int, choices=[0, 1], default=1)
    args = parser.parse_args()
    if args.alternate and args.case == "dc3":
        parser.error("The alternate response needs DC4 event lists.")
    grid = "alternate" if args.alternate else "tutorial"
    filename = "alternate_components.npz" if args.alternate else "components.npz"
    parts = np.load(args.energy / filename)
    components = parts["components"]
    if args.alternate:
        background_file = np.load(args.output / f"{args.case}.npz")
        np.testing.assert_allclose(parts["measured"], background_file["alternate_edges"])
        background = background_file["alternate"].astype(float)
        crab = np.load(args.output / "Crab_DC4.npz")["alternate"]
        source = components.sum(0)
    else:
        background, crab, source = inputs(args.directory, args.output, args.case)
    counts = background + crab
    np.testing.assert_allclose(source, components.sum(0), rtol=1e-10, atol=1e-12)
    pieces = bin_fluxes(args.directory, parts["edges"])
    config = "crab_baseline.source" if args.case == "dc3" else "Crab.source"
    rates, flux = library_fluxes(args.output / config, parts["edges"])
    # Keep the same exposure, direction, response and energy bins for both folds.
    library = np.tensordot(rates / parts["flux"], components, axes=1)
    rows = []
    for name, template, unit in (("band", source, pieces.sum()), ("library", library, flux),
                                 ("bins", components, pieces)):
        if name == "bins":
            (scale, norm), _ = fit_template_amplitudes(counts, source, background)
            reference = fit_bins(counts, components, background, scale, norm)["scales"] @ pieces
        else:
            reference = fit_template_amplitudes(counts, template, background)[0][0] * unit
        start = perf_counter()
        fit = fit_joint(counts, template, 8, sky_degree=args.degree, maxiter=2000)
        recovered = np.dot(fit["scale"], unit)
        rows.append(dict(case=args.case, grid=grid, degree=args.degree, shape=name, reference=reference, flux=recovered,
                         shift=recovered/reference-1, library_flux=flux,
                         predicted_counts=template.sum(), source_counts=crab.sum(),
                         seconds=perf_counter()-start))
        print(rows[-1], flush=True)
        write_rows(args.output / f"spectrum_{args.case}_{grid}_{args.degree}.csv", rows)


if __name__ == "__main__":
    main()
