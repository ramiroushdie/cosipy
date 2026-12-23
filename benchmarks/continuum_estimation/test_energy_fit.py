import numpy as np
import pytest

from energy_fit import fit_bins


def test_recover_overlapping_true_energy_bins_with_a_floating_background():
    components = np.array([[7., 1., 0., 0.], [0., 5., 3., 0.]])
    background = np.array([10., 11., 4., 5.])
    observed = np.array([0.3, 1.5]) @ components + 1.2 * background
    fit = fit_bins(observed, components, background, 1., 1.)
    np.testing.assert_allclose(fit["scales"], [0.3, 1.5], atol=1e-6)
    np.testing.assert_allclose(fit["counts"], [2.4, 12.], atol=1e-5)
    assert fit["norm"] == pytest.approx(1.2)


def test_null_and_unsupported_cell():
    components = np.array([[2., 1., 0., 0.], [0., 2., 1., 0.]])
    background = np.array([6., 2., 8., 0.])
    fit = fit_bins(background, components, background, 0.5, 1.)
    np.testing.assert_allclose(fit["scales"], 0, atol=1e-6)
    with pytest.raises(ValueError, match="support"):
        fit_bins(background + 1, components, background, 0.5, 1.)


def test_band_contributions_sum_to_fitted_scale():
    from energy_fit import band_contributions

    components = np.array([[3., 0., 1.], [0., 6., 2.]])
    background = np.array([5., 5., 0.])
    observed = 0.45 * components.sum(0) + 1.4 * background
    result = band_contributions(observed, components, background, 0.45, 1.4)
    assert result.sum() == pytest.approx(0.45)
    assert result[1] > result[0]
