"""Refit the original DC3 Crab after subtracting Band leakage from the donors."""

import argparse
import json
from pathlib import Path

import numpy as np
from cosipy.background_estimation import ContinuumEstimationInterp

from compare_recovery import fit_fill
from compare_spiking import predict_band_shift
from leakage_recovery import solve_leakage
from masked_patterns import complete_patterns
from prepare_recovery import write_rows
from stress_recovery import response_mask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fractions", nargs="+", type=float, default=[0.25, 0.4, 0.6])
    args = parser.parse_args()
    inputs = json.loads((args.directory / "inputs.json").read_text())["inputs"]
    _, mask_source = ContinuumEstimationInterp.load_projected_psr(inputs["psr"]["path"])
    data = np.load(args.directory / "data.npz")
    truth = np.load(args.directory / "reference.npy")
    counts, source, flux = data["counts"], data["band"], float(data["flux"])
    rows = []
    for fraction in args.fractions:
        mask = response_mask(mask_source, fraction)
        if fraction == 0.6:
            np.testing.assert_array_equal(mask, data["mask"])
        args_fit = mask, data["response"], data["edges"], {"band": (source, flux)}
        reference = fit_fill(counts, truth, *args_fit)
        scale, initial, _ = solve_leakage(counts, source, mask)
        for corrected, remove in ((False, 0.), (True, scale)):
            background = complete_patterns(np.maximum(counts - remove * source, 0.), mask, 4)
            fits = fit_fill(counts, background, *args_fit)
            np.testing.assert_allclose(fits["band"]["flux"]/flux, scale if corrected else initial,
                                       atol=2e-5)
            known = reference["band"]["flux"] / flux
            norm = (counts.sum() - known * source.sum()) / truth.sum()
            predicted = predict_band_shift(truth, background, source, known, norm)
            for model, result in fits.items():
                control = reference[model]
                rows.append(dict(containment=fraction, corrected=corrected, model=model,
                                 folded_fraction=source[mask].sum()/source.sum(),
                                 flux=result["flux"], reference=control["flux"],
                                 shift=result["flux"]/control["flux"]-1,
                                 predicted_shift=predicted if model == "band" else None,
                                 index_shift=None if model == "band" else result["index"]-control["index"],
                                 masked_bias=background[mask].sum()/truth[mask].sum()-1))
        write_rows(args.output / "leakage_spectra.csv", rows)


if __name__ == "__main__":
    main()
