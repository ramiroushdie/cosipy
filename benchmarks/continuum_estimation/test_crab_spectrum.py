"""Check that fitting recovers a known spectrum after folding it through a response."""

import numpy as np
import pytest

from compare_crab_spectra import fit_spectrum


def test_recovers_known_spectrum_and_background_multiplier():
    energy_edges = np.array([100, 200, 400, 800, 1600], dtype=float)
    background = np.array([40, 60, 80, 100, 140], dtype=float)
    response = np.column_stack((np.eye(4) * 8e4, np.zeros(4)))
    amplitude = 3e-5
    index = 2.4
    background_multiplier = 1.15
    exponent = 1 - index
    integrated_flux = amplitude * 300**index * np.diff(energy_edges**exponent) / exponent
    observed = integrated_flux @ response + background_multiplier * background

    estimate = fit_spectrum(observed, background, response, energy_edges)

    assert estimate["normalization_at_300_keV"] == pytest.approx(amplitude, rel=2e-5)
    assert estimate["photon_index"] == pytest.approx(index, abs=2e-5)
    assert estimate["background_multiplier"] == pytest.approx(background_multiplier, rel=2e-5)
    assert estimate["poisson_deviance"] == pytest.approx(0, abs=1e-7)
