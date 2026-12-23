"""Check nonnegative allocation and the statistical interpretation of paired tests."""

import numpy as np
import pytest
from scipy.special import xlogy

from allocate_background import allocation, refine
from mock_fit import solve_energies
from mock_precision import gain
from mock_unseen import apply_operator, operator
from occultation import visible_control
from pool_detector import build_margins, pooled_planes


def test_allocation_weights_and_empty_plane():
    data = np.array([[[3., 3., 1.], [0., 0., 0.]]])
    background = np.array([[[1., 2., 0.], [0., 0., 0.]]])
    signal = np.array([[[2., 1., 0.], [0., 0., 0.]]])
    assigned = allocation(data, background, signal, np.array([6., 0.]))
    np.testing.assert_allclose(assigned, [[[1.5, 3., 1.5], [0., 0., 0.]]])
    with pytest.raises(ValueError, match="vanished"):
        allocation(data, background, signal, np.array([6., 1.]))
    with pytest.raises(ValueError, match="nonnegative"):
        allocation(data, -background, signal, np.array([6., 0.]))


def test_no_source_is_a_fixed_point_of_allocation():
    counts = np.random.default_rng(1121).poisson(3., size=(4, 4, 3, 48))
    info = dict(nside=1, seconds=np.arange(1., 5.),
                keys=np.column_stack([np.zeros(4, int), np.arange(4)]))
    signal = np.zeros_like(counts, dtype=float)
    first = build_margins(counts, signal, info, 1., "both")
    updated = refine(counts, signal, info, first)
    for a, b in zip(pooled_planes(first), pooled_planes(updated)):
        np.testing.assert_allclose(a, b, rtol=1.e-10)


def test_paired_gain_and_variance_match_direct_deviance():
    observed = np.array([0., 4., 1.])
    first = np.array([.4, 8., 4.])
    second = np.array([.2, 4., 1.])
    delta, variance = gain(observed, first, second)

    def deviance(model):
        return 2.*np.sum(model-observed+xlogy(observed, observed/model))

    assert delta == pytest.approx(deviance(first)-deviance(second))
    assert variance == pytest.approx(4.*np.sum(observed*np.log(first/second)**2))
    assert gain(observed, first, first) == (0., 0.)
    with pytest.raises(ValueError, match="positive"):
        gain(observed, first, np.zeros_like(second))


def test_frozen_operator_predicts_an_unseen_injection_and_keeps_the_covariance():
    design = np.array([[[0., 0.], [0., 0.]], [[1., .5], [.3, .7]], [[.4, .1], [.7, 1.]]])
    covariance = np.array([np.zeros((2, 2)), np.eye(2), [[2., 1.], [1., 2.]]])
    first = design @ np.array([.8, 1.4])
    target = design @ np.array([.1, .24])
    transform = operator(first, design, covariance)
    result, error = apply_operator(transform, target, covariance*.25, .2)
    np.testing.assert_allclose(result, [.5, 1.2])
    reference = solve_energies(target, design, covariance*.25)
    np.testing.assert_allclose(error, reference["covariance"]/.2**2)
    with pytest.raises(ValueError, match="exposure"):
        apply_operator(transform, target, covariance, 0.)


def test_time_control_includes_occulted_background_rows():
    live = np.array([0., 15., 15., 15., 15.])
    target = np.array([0., 0., 15., 15., 15.])
    first = np.array([0., 0., 0., 15., 0.])
    second = np.array([0., 0., 0., 0., 15.])
    np.testing.assert_array_equal(visible_control(live, target, first, second),
                                  [False, True, True, False, False])
    with pytest.raises(ValueError, match="exposure"):
        visible_control(live, target, live, second)
