#!/usr/bin/env python3
"""Compare full-data Crab fits with the COSIPY tutorial response and Band spectrum."""

import argparse
import csv
from pathlib import Path

import astropy.units as u
import astromodels
import numpy as np
from cosipy.background_estimation import ContinuumEstimationInterp, FreeNormBinnedBackground
from cosipy.data_io import EmCDSBinnedData
from cosipy.response import (
    BinnedInstrumentResponse,
    BinnedThreeMLModelFolding,
    BinnedThreeMLPointSourceResponse,
    FullDetectorResponse,
)
from cosipy.spacecraftfile import SpacecraftHistory
from scipy.integrate import quad
from scipy.special import xlogy
from scipy.optimize import brentq

from compare_crab_spectra import FLUX_BAND_KEV
from crab_benchmark import INPUT_DIR, RESULTS_DIR, verified_inputs


def profile_amplitudes(observed, templates):
    """Profile the total count, then solve for the source fraction.

    The source-fraction score is monotone. If the unconstrained optimum
    violates a tutorial bound, the best solution lies on a box edge.
    """
    total = observed.sum()
    totals = templates.sum(axis=1)
    if total <= 0 or np.any(totals <= 0):
        raise ValueError("Each component and the data must have positive totals.")
    used = observed > 0
    source, background = templates[:, used] / totals[:, None]
    difference = source - background
    counts = observed[used]
    if np.allclose(difference, 0., rtol=0., atol=1e-15 * max(source.max(), background.max())):
        raise ValueError("Source and background fractions are indistinguishable.")

    def score(fraction):
        with np.errstate(divide="ignore"):
            return np.sum(counts * difference / (fraction * source + (1 - fraction) * background))

    lower = 1e-10
    if score(0.) > 0 and score(1.) < 0:
        fraction = brentq(score, 0., 1., xtol=1e-15)
        amplitudes = total * np.array([fraction, 1 - fraction]) / totals
        if np.all(amplitudes >= lower) and amplitudes[1] <= 100.:
            return amplitudes

    def edge(fixed, value):
        free = 1 - fixed
        base = value * templates[fixed, used]
        component = templates[free, used]
        upper = max(lower, total / totals[free])
        if free == 1:
            upper = min(upper, 100.)

        def slope(amplitude):
            return np.sum(counts * component / (base + amplitude * component)) - totals[free]

        if slope(lower) <= 0:
            fit = lower
        elif slope(upper) >= 0:
            fit = upper
        else:
            fit = brentq(slope, lower, upper, xtol=1e-15)
        return np.array([fit, value] if fixed else [value, fit])

    def gap(amplitudes):
        model = amplitudes @ templates[:, used]
        return amplitudes @ totals - total + np.sum(xlogy(counts, counts / model))

    return min((edge(0, lower), edge(1, lower), edge(1, 100.)), key=gap)


def fit_template_amplitudes(observed, source, background):
    """Fit the tutorial's two free amplitudes with a centered Poisson statistic."""
    observed, source, background = (np.asarray(a, dtype=float) for a in (observed, source, background))
    for values in (observed, source, background):
        if values.shape != observed.shape or not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("Expected matching finite, nonnegative counts.")
    supported = (source > 0) | (background > 0)
    if np.any(observed[~supported] > 0):
        raise ValueError(f"{np.count_nonzero(observed[~supported])} observed cells lack model support.")
    counts = observed[supported]
    templates = np.stack([source[supported], background[supported]])
    amplitudes = profile_amplitudes(counts, templates)
    expected = amplitudes @ templates
    gap = np.sum(expected - counts + xlogy(counts, counts / expected))
    return amplitudes, -gap


def fold_band(observed, detector_path, orientation, spectral_model):
    """Fold the fixed tutorial Band spectrum once for all background methods."""
    data = EmCDSBinnedData(observed)
    history = SpacecraftHistory.open(orientation)
    detector_response = FullDetectorResponse.open(detector_path)
    instrument_response = BinnedInstrumentResponse(detector_response, data)
    source_response = BinnedThreeMLPointSourceResponse(
        data=data, instrument_response=instrument_response, sc_history=history,
        energy_axis=detector_response.axes["Ei"],
        polarization_axis=detector_response.axes["Pol"] if "Pol" in detector_response.axes.labels else None,
        nside=2 * data.axes["PsiChi"].nside,
    )
    response = BinnedThreeMLModelFolding(data=data, point_source_response=source_response)
    model = astromodels.load_model(str(spectral_model))
    shape = model["source"].spectrum.main.shape
    if {parameter.name for parameter in model.free_parameters.values()} != {"K"}:
        raise ValueError("Expected the tutorial model with only the Band normalization free.")
    response.set_model(model)
    source = np.asarray(response.expectation().to_dense(copy=False).contents)
    initial_flux, _ = quad(lambda energy: float(shape(energy)), *FLUX_BAND_KEV)

    return source, initial_flux, history, shape


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR / "dc3_tutorial_fits")
    parser.add_argument("--detector-response", type=Path, required=True)
    parser.add_argument("--orientation", type=Path, required=True)
    parser.add_argument("--spectral-model", type=Path, required=True)
    parser.add_argument("--background", action="append", nargs=2, metavar=("NAME", "H5_PATH"),
                        required=True)
    args = parser.parse_args()
    paths, _ = verified_inputs(args.input_dir)
    estimator = ContinuumEstimationInterp()
    observed, _ = estimator.load_projected_data(paths["combined"])
    source, initial_flux, history, shape = fold_band(
        observed, args.detector_response, args.orientation, args.spectral_model
    )
    observed = np.asarray(observed.to_dense(copy=False).contents)

    rows = []
    for name, filename in [("simulated_background_truth", paths["background"]), *args.background]:
        background_histogram, _ = estimator.load_projected_model(filename)
        background = FreeNormBinnedBackground({"total_bkg": background_histogram},
                                              sc_history=history, copy=False)
        background.set_parameters(total_bkg=1 * u.Hz)
        background_counts = np.asarray(background.expectation().to_dense(copy=False).contents)
        try:
            (source_scale, rate), log_likelihood = fit_template_amplitudes(
                observed, source, background_counts
            )
        except (ValueError, RuntimeError) as error:
            raise RuntimeError(f"Full-data fit for {name} failed: {error}") from error
        row = {
            "background": name,
            "input_path": str(filename),
            "flux_300_1000_keV": float(initial_flux * source_scale),
            "band_normalization": float(shape.K.value * source_scale),
            "centered_log_likelihood": float(log_likelihood),
            "band_alpha": float(shape.alpha.value),
            "band_beta": float(shape.beta.value),
            "band_peak_keV": float(shape.xp.value),
            "background_rate_hz": float(rate),
        }
        rows.append(row)
        print(name, row, flush=True)

    for row in rows:
        row["flux_shift"] = row["flux_300_1000_keV"] / rows[0]["flux_300_1000_keV"] - 1
        row["band_alpha_shift"] = row["band_alpha"] - rows[0]["band_alpha"]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "tutorial_comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
