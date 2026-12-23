"""Check the overlap correction with exact, misspecified and degenerate spectra."""

import numpy as np
import pytest

from overlap import leakage_design, profile


def pair():
    # Two independent contrasts at each measured energy. The first is
    # contaminated by a bright source whose spectrum falls more steeply.
    first = np.array([.3, .5, .7, .9, .81, .65, .5, .42, .31, .2])
    bright = 20.*np.exp(-np.arange(10)/2.4)
    matrix = np.zeros((10, 2, 2))
    matrix[:, 0, 0] = first
    matrix[:, 0, 1] = .68*bright
    matrix[:, 1, 0] = .1*first
    matrix[:, 1, 1] = bright
    cov = np.broadcast_to(np.array([[.9, .2], [.2, 1.1]]), (10, 2, 2))
    return matrix, cov


@pytest.mark.parametrize("variant", ["none", "single", "split"])
def test_exact_pair_stays_at_the_injected_flux(variant):
    matrix, cov = pair()
    truth = np.array([.65, 1.18])
    fit = profile(matrix @ truth, matrix, cov, 0, 1, variant)
    np.testing.assert_allclose(fit["signed"][:2], truth)
    np.testing.assert_allclose(fit["nuisance"], 0., atol=1.e-12)
    assert fit["gap"] < 1.e-22


def test_two_energy_ranges_remove_different_amounts_of_cross_talk():
    matrix, cov = pair()
    original = matrix.copy()
    target = np.array([1., 1., -.23, .07])
    response = leakage_design(matrix, 0, 1, "split", 6)
    np.testing.assert_array_equal(matrix, original)
    assert not response[:, 1, 2:].any()
    assert not response[6:, :, 2].any()
    assert not response[:6, :, 3].any()
    score = response @ target
    samples = [profile(score, matrix, cov, 0, 1, name) for name in ("none", "single", "split")]
    assert abs(samples[0]["target"]-1.) > .1
    assert samples[2]["uncertainty"] > samples[1]["uncertainty"] > samples[0]["uncertainty"]
    assert samples[2]["gap"] < samples[1]["gap"] < samples[0]["gap"]
    np.testing.assert_allclose(samples[2]["signed"], target, atol=1.e-12)
    # Match reported counting noise to the propagated full covariance.
    design = response.reshape(-1, response.shape[2])
    precision = np.kron(np.eye(len(cov)), np.linalg.inv(cov[0]))
    expected = np.linalg.inv(design.T @ precision @ design)
    np.testing.assert_allclose(samples[2]["noise"]**2, np.diag(expected))


def test_fully_degenerate_spectra_fail_with_a_free_cross_response():
    matrix, cov = pair()
    matrix[:, 0, 0] = matrix[:, 0, 1]
    matrix[:, 1, 0] = 0.
    with pytest.raises(ValueError, match="identifiable"):
        profile(matrix @ [1., 1.], matrix, cov, 0, 1, "single")
    with pytest.raises(ValueError, match="Split"):
        leakage_design(matrix, 0, 1, "split", 10)
    with pytest.raises(ValueError, match="distinct"):
        leakage_design(matrix, 0, 0, "single")
