"""Geometry checks independent of the DC4 source files and event maps."""

from types import SimpleNamespace

import astropy.units as u
import healpy as hp
import numpy as np
import pytest
from scipy.special import sph_harm_y

from harmonic_pointing import harmonic_exposure, projected_terms
from motion_field import measured_response
from pointing_controls import score_position
from pointing_spectrum import block_fold
from split_continuum_states import read_curve, restricted_path, state_masks


def test_quadrature_matches_off_grid_harmonics_and_live_time():
    rng = np.random.default_rng(901)
    groups = np.repeat(np.arange(4), 23)
    theta = np.arccos(rng.uniform(-1, 1, len(groups)))
    phi = rng.uniform(-np.pi, np.pi, len(groups))
    seconds = rng.random(len(groups))
    seconds[groups == 3] = 0.
    path = dict(theta=theta, phi=phi, visible=seconds)
    matrix = harmonic_exposure(groups, path, 48, 4)
    grid = hp.pix2ang(2, np.arange(48))
    assert (matrix < 0.).any()
    np.testing.assert_allclose(matrix.sum(axis=1), np.bincount(groups, seconds))
    np.testing.assert_allclose(matrix[3], 0.)
    for ell in range(5):
        for m in range(-ell, ell+1):
            direct = seconds*sph_harm_y(ell, m, theta, phi)
            expected = np.array([direct[groups == i].sum() for i in range(4)])
            np.testing.assert_allclose(matrix @ sph_harm_y(ell, m, *grid), expected, atol=1.e-11)
    with pytest.raises(ValueError, match="supported"):
        harmonic_exposure(groups, path, 48, 6)
    with pytest.raises(ValueError, match="visible"):
        harmonic_exposure(groups-1, path, 48, 3)


def test_pointing_matrices_match_tensor_contraction():
    rng = np.random.default_rng(602)
    cube = rng.random((7, 4, 3, 2, 12))
    weights = rng.normal(size=(5, 3, 2, 12)).astype(np.float32)
    weights[:, 0] = 0.
    exposure = rng.normal(size=(5, 7))
    spectrum = rng.random(4)

    class Response:
        npix = 7
        measurement_axes = SimpleNamespace(nbins=(3, 2, 12))
        axes = {"Ei": SimpleNamespace(nbins=4)}

        def __getitem__(self, index):
            return SimpleNamespace(contents=cube[index]*u.cm**2)

    rates = np.einsum("j,ajepi->aepi", spectrum, cube)
    expected = np.einsum("ga,gepi,ajepi->ej", exposure, weights, cube)
    for block in (1, 3, 7, 10):
        kernel, empty = block_fold(Response(), [(exposure, weights), (exposure*0., weights)], block)
        np.testing.assert_allclose(kernel, expected, rtol=1.e-5, atol=1.e-5)
        np.testing.assert_allclose(empty, 0.)
    counts = projected_terms(weights, exposure, rates)
    np.testing.assert_allclose(counts, expected @ spectrum, rtol=1.e-5, atol=1.e-6)
    with pytest.raises(ValueError, match="connect"):
        projected_terms(weights, exposure[:, :1], rates)


def test_normalization_moves_amplitude_and_noise_together():
    rng = np.random.default_rng(29)
    template = rng.uniform(0., 1., (4, 4, 1, 768)).astype(np.float32)
    counts = rng.poisson(8.+template)
    exposure = 2.*np.eye(4)
    base, limited, change = score_position(counts, template, np.ones(4), exposure, template, .02)
    assert base["normalization"] == 1.
    assert change["scale"] == pytest.approx(limited["scale"]/2.)
    assert change["noise"] == pytest.approx(limited["noise"]/2.)
    assert change["standardized"] == pytest.approx(limited["standardized"])


def test_simulated_cross_terms_count_each_event_once():
    events = [np.array([[0, 0], [1, 0]]), np.array([[0, 1], [0, 1]])]
    groups = [np.array([0, 1]), np.array([1, 0])]
    weights = [np.array([[1., 2.], [3., -1.]]), np.array([[5., 6.], [7., 8.]])]
    projected = measured_response(events, groups, weights)
    np.testing.assert_allclose(projected, [[4., 4.], [12., 16.]])


def test_constant_states_are_disjoint_and_exclude_switches(tmp_path):
    p = tmp_path/"curve.dat"
    p.write_text("IP LINLIN\nDP 0 1\nDP 1 1\nDP 2 0\nDP 3 0\nDP 4 0\nEN\n")
    times = np.arange(5.)
    low = read_curve(p, times)
    high = ~low
    a, b = state_masks(low, high)
    np.testing.assert_array_equal(a, [True, False, False, False])
    np.testing.assert_array_equal(b, [False, False, True, True])
    paths = dict(visible=np.ones(4), exposure=np.ones((2, 4))*.5)
    selected = restricted_path(paths, b)
    np.testing.assert_array_equal(selected["visible"], b.astype(float))
    np.testing.assert_array_equal(selected["exposure"].sum(0), selected["visible"])
    np.testing.assert_array_equal(paths["visible"], 1.)
    with pytest.raises(ValueError, match="disjoint"):
        state_masks(low, low)
    with pytest.raises(ValueError, match="binary"):
        read_curve(p, times+.5)
