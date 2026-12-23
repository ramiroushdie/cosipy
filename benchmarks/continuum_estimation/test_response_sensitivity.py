"""Check the smooth cross-response solve against direct fits."""

import numpy as np
import pytest

from response_sensitivity import cross_columns, leave_one_energy, ridge, scan


def test_columns_touch_only_the_target_with_unit_norm_at_anchor():
    design = np.ones((5, 3, 3))
    edges = np.geomspace(100., 1000., len(design)+1)
    modes = cross_columns(design, edges, 2, (0, 1))
    np.testing.assert_array_equal(modes[:, :2], 0.)
    np.testing.assert_allclose(np.linalg.norm(modes[3, 2].reshape(2, -1), axis=1), 1.)
    assert np.linalg.norm(modes[4, 2]) < np.linalg.norm(modes[3, 2])
    with pytest.raises(ValueError):
        cross_columns(design, edges, 2, (0, 2))


@pytest.mark.parametrize("width", [0., .03, 1.])
def test_penalty_matches_marginal_response_covariance(width):
    random = np.random.default_rng(1003)
    x, extra = random.normal(size=(32, 5)), random.normal(size=(32, 7))
    _, transform = ridge(x, extra, width)
    physical = transform[:x.shape[1]]
    covariance = np.eye(len(x)) + width**2 * extra @ extra.T
    normal = x.T @ np.linalg.solve(covariance, x)
    expected = np.linalg.solve(normal, np.linalg.solve(covariance, x).T)
    np.testing.assert_allclose(physical, expected, atol=1.e-12)
    np.testing.assert_allclose(physical @ covariance @ physical.T, np.linalg.inv(normal), atol=1.e-12)
    with pytest.raises(ValueError, match="Unidentifiable"):
        ridge(np.column_stack([x, x[:, 0]]), extra, width)


def test_omitted_score_cannot_train_its_own_prediction():
    x = np.ones((10, 1))
    y = np.ones(10)
    blocks = np.arange(10)//2
    y[:2] = 50.
    loss = leave_one_energy(y, x, np.zeros_like(x), blocks, 0.)
    assert loss[0] == pytest.approx(2.*49.**2)


def test_scan_recovers_physical_signal_at_any_width():
    rng = np.random.default_rng(662)
    fractions = .8
    spectra = rng.uniform(.5, 1.5, size=(8, 10, 10))
    spectra[:3] = 0.
    cov = np.broadcast_to(np.eye(10), (8, 10, 10)).copy()
    cov[:3] = 0.
    expected = rng.normal(size=10)
    scores = spectra @ expected * fractions
    table, mappings, errors = scan(scores, spectra, cov, np.geomspace(100., 1000., 9), fractions)
    np.testing.assert_allclose(table.scale, expected[2], atol=1.e-10)
    assert mappings.shape == (17, 1, 8, 10)
    assert table.selected.sum() == 1
    np.testing.assert_allclose(errors, 0., atol=1.e-18)
    assert table.response.iloc[0] == 0.
    assert (table.combined >= table.noise).all()


def test_changing_neighbor_spectrum_cancels_in_every_bin():
    from neighbor_spectra import estimate, free_neighbors, solve

    matrix = np.array([[[.8, .7], [.1, 1.]], [[.7, .2], [.3, 1.]], [[1., .5], [0., 1.e-1]]])
    cov = np.tile(np.eye(2), (3, 1, 1))
    y = matrix[:, :, 0]*1.3 + matrix[:, :, 1]*np.array([8., .2, 1.])[:, None]
    free, count = solve(y, matrix, cov, 0, 0, (1,))
    fixed, _ = solve(y, matrix, cov, 0, 0, ())
    assert count == 4
    assert estimate(free, y, cov, 1.)[0] == pytest.approx(1.3)
    assert abs(estimate(fixed, y, cov, 1.)[0]-1.3) > .1
    scaled = matrix.copy()
    scaled[2, :, 1] *= 1.e-12
    tiny, _ = solve(y, scaled, cov, 0, 0, (1,))
    np.testing.assert_allclose(tiny, free, atol=1.e-10)
    with pytest.raises(ValueError):
        free_neighbors(matrix, 0, (0,))
