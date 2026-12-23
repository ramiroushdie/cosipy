"""Controls for signed flux and nonnegative maps in detector coordinates."""

import numpy as np
import pytest

from mode_filter import sky_basis
from motion_fit import background_planes, motion_score


def example(seed=4401):
    rng = np.random.default_rng(seed)
    exposure = np.array([4., 7., 10., 11., 6.])
    rows = exposure[:, None, None, None]
    shape = (len(rows), 4, 2, 48)
    direction = rng.uniform(20., 30., size=(1, 4, 2, 48))
    background = rows * direction
    source = np.zeros(shape)
    for j in range(len(rows)):
        source[j, :, :, 4*j:4*j+4] = rng.uniform(10., 20., size=(4, 2, 4))
    return exposure, background, source


def test_weighted_contrast_removes_margins_and_smooth_modulation():
    seconds, background, source = example()
    # Choose a dipole with zero weighted mean across the pointing groups.
    dipole = sky_basis(48, 1)[:, 1]
    rate = np.linspace(-1., 1., len(seconds))
    rate -= np.average(rate, weights=seconds)
    direction = background[0] / seconds[0]
    centered = dipole - np.average(np.broadcast_to(dipole, direction.shape), axis=-1,
                                   weights=direction)[..., None]
    background *= 1. + rate[:, None, None, None] * centered
    data = background + .63 * source
    fit = motion_score(data, source, seconds, degree=1, scale=.63, return_weights=True)
    assert fit["scale"] == pytest.approx(.63, abs=2.e-12)
    w = fit["weights"]
    assert np.sum(w*source) == pytest.approx(1.)
    assert np.sum(w*background) == pytest.approx(0., abs=1.e-11)
    assert np.sum(w*w*data) == pytest.approx(fit["noise"]**2)
    null = motion_score(background, source, seconds, degree=1)
    assert null["scale"] == pytest.approx(0., abs=1.e-11)


def test_energy_exclusion_and_group_reordering():
    seconds, background, source = example()
    observed = background + .3 * source
    a = motion_score(observed, source, seconds, degree=2, start=1)
    observed[:, 0] = 10**8
    order = np.array([3, 0, 2, 1, 4])
    b = motion_score(observed[order], source[order], seconds[order], degree=2, start=1)
    np.testing.assert_allclose(a["terms"], b["terms"], atol=1.e-10)
    assert not b["terms"][0].any()


def test_map_keeps_totals_and_handles_empty_planes():
    seconds, background, source = example()
    observed = np.random.default_rng(413).poisson(background + .6 * source)
    observed[:, 2, 0] = 0
    observed[1, 0, 1] = 0
    for amplitude in [-.2, 0., .6, 800.]:
        model = np.stack(list(background_planes(observed, source, seconds, amplitude, degree=2)), axis=1)
        assert np.isfinite(model).all() and (model >= 0).all()
        expected = np.maximum(0., (observed-max(0., amplitude)*source).sum(axis=(0, 3)))
        np.testing.assert_allclose(model.sum(axis=(0, 3)), expected)
        assert not model[:, 2, 0].any()


def test_motion_rejects_unidentifiable_or_invalid_cases():
    seconds, background, source = example()
    for bad in (source*0., background):
        with pytest.raises(ValueError, match="identifiable"):
            motion_score(background, bad, seconds, degree=1)
    with pytest.raises(ValueError, match="positive time"):
        motion_score(background, source, seconds*0., degree=1)
    with pytest.raises(ValueError, match="energy"):
        motion_score(background, source, seconds, degree=1, start=4)
    with pytest.raises(ValueError, match="positive smoothing"):
        next(background_planes(background, source, seconds, 1., degree=1, strength=0.))


def test_blend_uses_covariance_from_the_same_data():
    seconds, background, source = example()
    observed = np.random.default_rng(332).poisson(background + .53 * source)
    fits = [motion_score(observed, source, seconds, degree=d, start=1, return_weights=True)
            for d in (1, 3, (1, 3))]
    a, b, both = fits
    np.testing.assert_allclose(both["estimates"], [a["scale"], b["scale"]])
    np.testing.assert_allclose(both["weights"], .5 * (a["weights"] + b["weights"]), atol=1.e-13)
    assert both["scale"] == pytest.approx(.5 * (a["scale"] + b["scale"]))
    assert np.sum(both["weights"] * observed) == pytest.approx(both["scale"])
    assert both["noise"]**2 == pytest.approx(np.sum(both["weights"]**2 * observed))
    assert both["terms"][:, :, 1].sum() == pytest.approx(1.)
    with pytest.raises(ValueError, match="degrees"):
        motion_score(observed, source, seconds, degree=(1, 1))


def test_window_uses_only_intermediate_modes():
    seconds, background, source = example()
    observed = np.random.default_rng(154).poisson(background + .7*source)
    fit = motion_score(observed, source, seconds, degree=(1, 3), start=1,
                       window=True, return_weights=True)
    weights = fit["weights"][:, 1:]
    cols = observed[:, 1:].sum(axis=0)
    low = sky_basis(48, 1)
    projection = np.einsum("gepi,epi,ik->gepk", weights, cols, low)
    np.testing.assert_allclose(projection, 0., atol=1.e-11)
    assert np.sum(weights*source[:, 1:]) == pytest.approx(1.)
    assert fit["scale"] == pytest.approx(np.sum(weights*observed[:, 1:]))
    with pytest.raises(ValueError, match="increasing"):
        motion_score(observed, source, seconds, degree=(3, 1), window=True)
