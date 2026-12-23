"""Inject the saved DC3 Crab and score fits that assume the folded Band shape."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from cosipy.background_estimation import ContinuumEstimationInterp

from check_injections import paired_counts
from compare_tutorial_fits import fit_template_amplitudes
from energy_fit import fit_bins
from joint_recovery import fit_joint
from joint_spectra import bin_fluxes
from leakage_recovery import solve_leakage
from prepare_recovery import write_rows
from stress_recovery import LEVELS, load_case, response_mask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("energy", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--case", choices=["dc3", "dc4"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    inputs = json.loads((args.directory / "inputs.json").read_text())["inputs"]
    _, psr = ContinuumEstimationInterp.load_projected_psr(inputs["psr"]["path"])
    mask = response_mask(psr, 0.4)
    truth, template, _ = load_case(args.directory, args.output, args.case)
    parts = np.load(args.energy / "components.npz")
    components = parts["components"]
    np.testing.assert_allclose(components.sum(0), template, rtol=1e-10, atol=1e-12)
    pieces = bin_fluxes(args.directory, parts["edges"])
    np.testing.assert_allclose(pieces.sum(), np.load(args.directory / "data.npz")["flux"], rtol=1e-6)
    # The frozen inputs verify that the combined counts equal background plus Crab.
    crab = np.load(args.directory / "data.npz")["counts"] - np.load(args.directory / "reference.npy")
    if np.any(crab < 0) or not np.array_equal(crab, crab.astype(int)):
        raise ValueError("The empirical source must contain whole nonnegative counts.")
    rows = []
    for level, counts in paired_counts(truth, crab, args.seed, levels=LEVELS):
        start = perf_counter()
        joint = fit_joint(counts, template, 12)["scale"]
        mid = perf_counter()
        corrected, initial, _ = solve_leakage(counts, template, mask)
        end = perf_counter()
        bins = fit_joint(counts, components, 12)["scale"]
        bin_seconds = perf_counter() - end
        # The map fraction and the best-fit Band amplitude have different units.
        (control, norm), _ = fit_template_amplitudes(counts, template, truth)
        known = fit_bins(counts, components, truth, control, norm)["scales"]
        expectation = fit_template_amplitudes(truth + level * crab, template, truth)[0][0]
        if control < 1e-8:
            control = 0.
        rows.append(dict(case=args.case, seed=args.seed, map_fraction=level, reference=control,
                         expected_band=expectation, joint=joint, initial=initial, corrected=corrected,
                         joint_error=joint-control, corrected_error=corrected-control,
                         bin_flux=bins @ pieces, bin_reference=known @ pieces, bin_seconds=bin_seconds,
                         bin_error_crab=((bins-known) @ pieces)/pieces.sum(),
                         joint_seconds=mid-start, correction_seconds=end-mid))
        write_rows(args.output / f"shape_{args.case}_{args.seed}.csv", rows)
        print(rows[-1], flush=True)


if __name__ == "__main__":
    main()
