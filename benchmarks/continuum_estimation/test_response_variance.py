"""Check the response uncertainty model and its restricted likelihood."""

import numpy as np
import pytest

from response_variance import error_modes, restricted_profile, robust_target


def test_restricted_profile_cannot_see_a_change_in_physical_flux():
    rng = np.random.default_rng(89)
    x, extra = rng.normal(size=(23, 5)), rng.normal(size=(23, 6))
    y, grid = rng.normal(size=23), np.array([0., .4, 1.])
    actual = restricted_profile(y, x, extra, grid)
    changed = restricted_profile(y+x@rng.normal(size=5), x, extra, grid)
    np.testing.assert_allclose(actual, changed, atol=1.e-11)
    assert actual[0] == 0.
    # Independently compute the restricted score from determinants and GLS.
    raw = []
    for width in grid:
        v = np.eye(len(x))+width**2*extra@extra.T
        gram = x.T @ np.linalg.solve(v, x)
        params = np.linalg.solve(gram, x.T @ np.linalg.solve(v, y))
        residual = y-x@params
        raw.append(np.linalg.slogdet(v)[1]+np.linalg.slogdet(gram)[1]
                   +residual @ np.linalg.solve(v, residual))
    np.testing.assert_allclose(actual, np.array(raw)-raw[0], atol=1.e-11)
    with pytest.raises(ValueError):
        restricted_profile(y, np.column_stack([x, x[:, 0]]), extra, grid)


def test_response_modes_change_only_the_requested_correlations():
    matrix = np.ones((2, 11, 10))
    for pattern in ("shared", "energy", "independent"):
        b = error_modes(matrix, .5, pattern)
        cov = b @ b.T
        assert np.all(cov[:9] == 0.)
        assert cov[9, 9] == pytest.approx(.5)
        assert cov[9, 10] == pytest.approx(0. if pattern == "independent" else .5)
        assert cov[9, 20] == pytest.approx(.5 if pattern == "shared" else 0.)


def test_extra_variance_downweights_the_sensitive_measurement():
    x = np.array([[1., 0.], [1., 0.], [0., 1.]])
    extra = np.array([[3.], [0.], [0.]])
    nominal = robust_target(x, extra, 0., 0)
    robust = robust_target(x, extra, 1., 0)
    np.testing.assert_allclose(nominal, [.5, .5, 0.])
    np.testing.assert_allclose(robust, [1./11., 10./11., 0.])
    np.testing.assert_allclose(robust @ x, [1., 0.])
    assert np.linalg.norm(robust @ extra) < np.linalg.norm(nominal @ extra)
    with pytest.raises(ValueError):
        robust_target(x, extra, -1., 0)
