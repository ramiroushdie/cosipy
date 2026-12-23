"""Test the DC4 library spectrum on fresh brightness draws in one response grid."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from calibrate_continuum import LEVELS
from check_injections import paired_counts
from compare_source_shapes import library_fluxes
from compare_tutorial_fits import fit_template_amplitudes
from joint_recovery import fit_joint
from prepare_recovery import write_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("energy", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--case", choices=["exclusive", "full"], required=True)
    parser.add_argument("--grid", choices=["tutorial", "alternate"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--faint-dipole", action="store_true",
                        help="Test the dipole on the null and the 3 percent source only.")
    args = parser.parse_args()
    file = "alternate_components.npz" if args.grid == "alternate" else "components.npz"
    parts = np.load(args.energy / file)
    rates, unit = library_fluxes(args.output / "Crab.source", parts["edges"])
    model = np.tensordot(rates / parts["flux"], parts["components"], axes=1)
    total = np.load(args.output / f"{args.case}.npz")
    if "measured" in parts:
        np.testing.assert_allclose(parts["measured"], total[args.grid+"_edges"])
    mean = total[args.grid].astype(float)
    source = np.load(args.output / "Crab_DC4.npz")[args.grid]
    prefix = "faint" if args.faint_dipole else "response"
    path = args.output / f"{prefix}_{args.case}_{args.grid}_{args.seed}.csv"
    rows = []
    for level, counts in paired_counts(mean, source, args.seed, levels=LEVELS):
        if args.faint_dipole and level > 0.03:
            break
        start = perf_counter()
        fit = fit_joint(counts, model, 8, sky_degree=int(args.faint_dipole), maxiter=2000)
        seconds = perf_counter()-start
        target = 0.
        if level:
            target = fit_template_amplitudes(mean + level * source, model, mean)[0][0]
        rows.append(dict(case=args.case, grid=args.grid, seed=args.seed, fraction=level, target=target,
                         recovered=fit["scale"], error=fit["scale"]-target, flux=fit["scale"]*unit,
                         reference=target*unit, nominal_flux=level*unit, seconds=seconds))
        print(rows[-1], flush=True)
        write_rows(path, rows)


if __name__ == "__main__":
    main()
