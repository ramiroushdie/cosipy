"""Compare the tutorial Band fold with the DC3 and DC4 source-library spectra."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from calibrate_continuum import inputs
from compare_tutorial_fits import fit_template_amplitudes
from continuum_sources import library_fluxes
from energy_fit import fit_bins
from joint_recovery import fit_joint
from joint_spectra import bin_fluxes
from prepare_recovery import write_rows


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
