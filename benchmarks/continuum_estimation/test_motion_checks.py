"""Test source recovery, count splitting, spectral folding and background pooling."""

import numpy as np
import pytest
from scipy.optimize import minimize

from motion_fit import background_planes, motion_score
from motion_spectrum import band_components, fit_power_law, fold_weights, solve_bands
from motion_trials import draws, trial
from pool_detector import fit_mixture, nearby, pooled_distribution, pooled_margins, pooled_planes
from validate_motion import heldout_deviance, thin


def fixture():
    rng = np.random.default_rng(74)
    seconds = np.array([15., 30., 15., 60.])
    source = rng.uniform(.5, 3., (4, 3, 2, 48))
    background = seconds[:, None, None, None] * rng.uniform(.7, 2., (1, 3, 2, 48))
    return seconds, background, source


def test_draws_are_reproducible_and_streaming_equals_full():
    seconds, background, source = fixture()
    levels = (.1, 1.)
    streaming = trial(background, source, source, seconds, levels, 31, 0, 1, [1, 2], True)
    simulated = {}
    for e in range(3):
        for name, level, counts in draws(background[:, e], source[:, e], source[:, e],
                                         levels, 31, e, 0):
            simulated.setdefault((name, level), []).append(counts)
    for key, blocks in simulated.items():
        result = motion_score(np.stack(blocks, axis=1), source, seconds, degree=[1, 2], start=1)
        np.testing.assert_allclose(streaming[key]["terms"], result["terms"])
        assert (np.asarray(blocks) >= np.asarray(simulated["null", 0.])).all()
    assert not np.array_equal(simulated["events", 1.], simulated["folded", 1.])


def test_thinning_prediction_uses_training_only():
    seconds, background, source = fixture()
    data = np.random.default_rng(14).poisson(background+source)
    train, test = thin(data, .8, 40)
    np.testing.assert_array_equal(train+test, data)
    np.testing.assert_array_equal(thin(data, .8, 40)[0], train)
    with pytest.raises(ValueError):
        thin(background, .5, 32)
    response = .8*source
    fit = motion_score(train, response, seconds, degree=[1, 2])
    amplitude = fit["scale"]
    maps = list(background_planes(train, response, seconds, amplitude, degree=1))
    result = heldout_deviance(maps, test, response, amplitude, .8, 0, seconds)
    assert result["observed"] == test.sum()
    assert result["expected"] == pytest.approx(train.sum()/4)
    assert result["deviance"] > 0.
    test[:] = 99999
    other = list(background_planes(train, response, seconds, amplitude, degree=1))
    np.testing.assert_array_equal(other, maps)
    assert result["deviance"] != heldout_deviance(maps, test, response, amplitude, .8, 0, seconds)["deviance"]


def test_neighbors_never_wrap_or_include_the_plane():
    x = np.zeros((4, 5, 2))
    x[0, 0] = [1., 2.]
    for axis in (0, 1):
        adjacent = nearby(x, axis)
        assert adjacent.sum() == 3.
        assert adjacent[0, 0].sum() == 0.
        assert adjacent[-1].sum() == 0.
        assert adjacent[:, -1].sum() == 0.


def test_predictive_mixture_matches_independent_optimizer():
    rng = np.random.default_rng(440)
    p = rng.uniform(0.001, 1., (1, 1, 4, 50))
    p /= p.sum(axis=-1, keepdims=True)
    hist = rng.multinomial(20000, np.array([.001, .09, .25, .659]) @ p[0, 0]).reshape(1, 1, -1)
    result = fit_mixture(hist, p)[0, 0, :, 0]

    def objective(weights):
        return -np.dot(hist.ravel(), np.log(weights @ p[0, 0])) - .5*np.log(weights).sum()

    ref = minimize(objective, np.full(4, .25), bounds=[(1.e-8, 1.)]*4,
                   constraints=[dict(type="eq", fun=lambda w: w.sum()-1.)],
                   method="SLSQP", options={"ftol": 1.e-9})
    assert ref.success
    np.testing.assert_allclose(result, ref.x, atol=2.e-5)
    assert result.sum() == pytest.approx(1.)
    assert (result > 0.).all()


def test_pooling_conserves_mass_empty_planes_and_inactive_directions():
    seconds, background, source = fixture()
    counts = np.random.default_rng(77).poisson(background + source)
    counts[:, 1, 0] = 0
    counts[..., 3] = 0
    fit = pooled_margins(counts, source, seconds, 1.)
    for key in ("direction", "pointing", "row_weights", "col_weights"):
        np.testing.assert_allclose(fit[key].sum(axis=-1), 1.)
        assert np.min(fit[key]) > 0
    for degree in [0, 1, 2]:
        maps = np.stack(list(pooled_planes(fit, degree=degree)), axis=1)
        assert (maps >= 0.).all() and np.isfinite(maps).all()
        np.testing.assert_allclose(maps.sum(axis=(0, 3)), fit["totals"])
        assert not maps[:, 1, 0].any()
    with pytest.raises(ValueError):
        pooled_distribution(np.ones((4, 2, 2)), [1., 0.])


def test_energy_partition_and_signed_bands(tmp_path):
    path = tmp_path / "model.source"
    path.write_text("A.Spectrum Powerlaw 100 10000 1\nA.Flux 1\n")
    edges = np.array([100., 150., 450., 800., 1600., 3500., 10000.])
    components = band_components(path, edges)
    np.testing.assert_allclose(components.sum(0), np.log([3., 1000./300., 10.])/np.log(100.))
    values = np.array([-.1, .85, 1.4])
    scale, cov, gap, dof = solve_bands(components@values, np.ones(6), components)
    np.testing.assert_allclose(scale, values)
    assert np.all(np.linalg.eigvalsh(cov) > 0)
    assert gap == pytest.approx(0.)
    assert dof == 3
    with pytest.raises(ValueError, match="separated"):
        solve_bands(np.ones(6), np.ones(6), components*0.)


def test_power_law_recovers_index_and_band_flux():
    edges = np.geomspace(100., 10000., 20)
    index = 1.732
    rates = np.diff(edges**(1-index))/(1000.**(1-index)-300.**(1-index))
    result = fit_power_law(rates*.0004, np.full(19, 1.e-10), np.eye(19), edges)
    assert result["index"] == pytest.approx(index, abs=1.e-5)
    assert result["flux"] == pytest.approx(.0004, rel=1.e-5)


def test_projected_response_matches_explicit_folding():
    from types import SimpleNamespace
    import astropy.units as u

    rng = np.random.default_rng(8712)
    response = rng.random((3, 5, 4, 2, 6))
    exposure = rng.random((8, 3))
    exposure[:2, 0] = 0.
    weights = rng.normal(size=(8, 4, 2, 6))

    class Response:
        npix = 3
        measurement_axes = SimpleNamespace(nbins=(4, 2, 6))
        axes = {"Ei": SimpleNamespace(nbins=5)}

        def __getitem__(self, key):
            return SimpleNamespace(contents=response[key] * u.cm**2)

    matrix = fold_weights(Response(), [(exposure, weights)])[0]
    explicit = np.einsum("ga,gepi,ajepi->ej", exposure, weights, response)
    np.testing.assert_allclose(matrix, explicit)


def test_empty_training_plane_uses_exposure_prior_on_both_maps():
    seconds = np.array([15., 30.])
    test = np.zeros((2, 1, 2, 12))
    test[0, 0, 1, 3] = 1
    maps = np.zeros((1, 2, 2, 12))
    result = heldout_deviance(maps, test, np.zeros_like(test), 0., .8, 0, seconds)
    assert result["empty_planes"] == 2
    assert result["unsupported"] == 0
    assert result["expected"] == pytest.approx(.25)
    assert np.isfinite(result["deviance"])
