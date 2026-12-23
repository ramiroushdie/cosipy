"""Check the 42–54 degree residual and repeat mask choices on different backgrounds."""

import argparse
import json
from pathlib import Path

import numpy as np
from cosipy.background_estimation import ContinuumEstimationInterp

from check_injections import paired_counts
from compare_spiking import predict_band_shift
from compare_tutorial_fits import fit_template_amplitudes
from energy_fit import band_cell_weights
from masked_patterns import complete_patterns
from prepare_recovery import write_rows
from scatter_angles import select_masked_angles
from stress_recovery import load_case, response_mask, LEVELS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("energy", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--case", choices=["dc3", "dc4", "smooth", "alternate"], required=True)
    args = parser.parse_args()
    truth, source, default = load_case(args.directory, args.output, args.case)
    if args.case == "alternate":
        folded = np.load(args.output / "alternate_components.npz")
        mask_source = source
    else:
        folded = np.load(args.energy / "components.npz")
        inputs = json.loads((args.directory / "inputs.json").read_text())["inputs"]
        _, mask_source = ContinuumEstimationInterp.load_projected_psr(inputs["psr"]["path"])
    np.testing.assert_allclose(folded["components"].sum(0), source, rtol=1e-10, atol=1e-12)
    upper = np.argmin(abs(folded["edges"] - 398.107))
    low = folded["components"][:upper].sum(0)
    phi = np.load(args.output / "dc4.npz")["phi"]
    rows = []
    for seed in (501, 502, 503):
        for level, counts in paired_counts(truth, source, seed, levels=LEVELS):
            if level not in (0., 1.):
                continue
            for fraction in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
                mask = response_mask(mask_source, fraction)
                if fraction == 0.6:
                    np.testing.assert_array_equal(mask, default)
                estimate = complete_patterns(counts, mask, 4)
                (scale, norm), _ = fit_template_amplitudes(counts, source, estimate)
                contribution = peak = None
                if scale > 1e-8:
                    weights = band_cell_weights(counts, source, estimate, scale, norm)
                    signed = (weights * low).sum(axis=(0, 2))
                    contribution = signed[(phi[:-1] >= 42) & (phi[:-1] < 54)].sum()
                    peak = phi[signed.argmax()]
                region = select_masked_angles(mask, phi, 42, 54)
                restored = np.where(region, truth, estimate)
                diagnostic = fit_template_amplitudes(counts, source, restored)[0][0]
                rows.append(dict(case=args.case, seed=seed, injected=level,
                                 containment=fraction, masked_cells=mask.sum(),
                                 folded_fraction=source[mask].sum()/source.sum(), recovered=scale,
                                 masked_bias=estimate[mask].sum()/truth[mask].sum()-1,
                                 predicted_shift=predict_band_shift(truth, estimate, source, level, 1.) if level else None,
                                 high_keV=folded["edges"][upper], peak_low_deg=peak,
                                 signed_42_54=contribution, restored_42_54=diagnostic))
                write_rows(args.output / f"angles_{args.case}.csv", rows)


if __name__ == "__main__":
    main()
