"""Keep scatter-angle partitions, cross terms and shared training weights consistent."""

import numpy as np
import pytest

from mock_covariance import sum_covariance
from mock_unseen import operator
from neighbor_spectra import TARGET
from scatter_fit import OTHERS, expand, nuisance, partition, split_matrix
from scatter_scores import accumulate


def test_splitting_and_recombining_angles_preserves_shared_noise():
    rng = np.random.default_rng(200)
    groups = [rng.integers(0, 4, 30) for _ in range(10)]
    weights = [rng.normal(size=(4, 3, 30, 12)) for _ in range(10)]
    events = rng.integers([0, 0], [30, 3*30*12], size=(6000, 2))
    scores, cross, counts = accumulate(events, groups, weights, TARGET, 211)
    covariance, full, used = sum_covariance(events, groups, weights)
    np.testing.assert_array_equal(counts.sum(axis=1), used)
    for count in (1, 3, 6, 30):
        bins = partition(cross[:, :, TARGET], count)
        values, cov = expand((full, covariance), (scores, cross), bins)
        merged = np.zeros((len(OTHERS)+count, 10))
        merged[np.arange(len(OTHERS)), OTHERS] = 1.
        merged[len(OTHERS):, TARGET] = 1.
        np.testing.assert_allclose(values @ merged, full, atol=1.e-10)
        np.testing.assert_allclose(merged.T @ cov @ merged, covariance, atol=1.e-9)
    groups[0][:] = -1
    with pytest.raises(ValueError):
        accumulate(events, groups, weights, TARGET)


def test_empty_scatter_partition_keeps_all_model_counts():
    variance = np.zeros((2, 30))
    variance[:, 1] = 1.
    groups = partition(variance, 3)
    np.testing.assert_array_equal(groups.sum(axis=1), [[30., 0., 0.]]*2)
    model = np.ones((2, 30, 10))
    aggregated = np.ones((2, 10, 10))
    aggregated[:, TARGET] = model.sum(axis=1)
    extended = split_matrix(aggregated, model, groups)
    np.testing.assert_array_equal(extended[:, -3], 30.)
    np.testing.assert_array_equal(extended[:, -2:], 0.)
    with pytest.raises(ValueError):
        partition(variance, 7)


@pytest.mark.parametrize("mode", ["X1", "pair", "energy"])
def test_angle_fit_recovers_a_source_with_incorrect_cross_response(mode):
    rng = np.random.default_rng(221)
    matrix = rng.normal(size=(4, 15, 10))
    matrix[:, :9, OTHERS] += 1.
    design = nuisance(matrix, mode)
    actual = np.ones(design.shape[2])
    actual[TARGET] = .3
    actual[10:] = rng.normal(0., .2, len(actual)-10)
    score = design @ actual
    cov = np.tile(np.eye(15), (len(score), 1, 1))
    result = operator(score, design, cov)
    np.testing.assert_allclose(np.einsum("iet,et->i", result, score), actual, atol=1.e-10)


def test_signed_contributions_and_sector_selection():
    from scatter_audit import contributions
    from scatter_cuts import selection

    expected = np.array([[1., 3.], [4., 1.]])
    observed = np.array([[.5, 3.], [2., 4.]])
    effect = contributions(expected, observed, np.array([3., -2.]))
    np.testing.assert_array_equal(effect, [[-1.5, 0.], [4., -6.]])
    with pytest.raises(ValueError):
        contributions(expected, observed, np.ones(3))
    full = selection(19, -1, 3, 6)
    np.testing.assert_array_equal(full.sum(axis=2), 1.)
    for n in range(6):
        mask = selection(19, n, 3, 6)
        missing = np.zeros((19, 30))
        missing[3:6, 5*n:5*n+5] = 1.
        np.testing.assert_array_equal((full-mask).sum(axis=2), missing)
    with pytest.raises(ValueError):
        selection(19, 6, 3, 6)
