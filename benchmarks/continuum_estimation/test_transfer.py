"""Checks for the DC4 sky and pointing comparisons."""

from math import comb

import numpy as np
import pytest
from astropy.io import fits

from cache_local_events import local_cells, time_indices
from continuum_sources import integrate_table, library_fluxes, source_position
from detector_contrast import background_margins, moment_terms, solve_terms
from detector_groups import fold_groups, group_counts, grouping
from match_live_selection import check_projections, filter_sky
from sky_transfer import folded_source, predict_amplitude_shift


def test_library_power_law_and_position(tmp_path):
    config = tmp_path / "field.source"
    config.write_text("A.Orientation Galactic Fixed -5.5 -30\nA.Flux 2.0\n"
                      "A.Spectrum Powerlaw 100 10000 1.0 # exact logarithm\n")
    assert source_position(config) == (330., -5.5)
    rates, band = library_fluxes(config, [100, 1000, 10000])
    np.testing.assert_allclose(rates, [1., 1.])
    assert band == pytest.approx(2 * np.log(1000/300) / np.log(100.))
    with pytest.raises(ValueError, match="bounds"):
        library_fluxes(config, [100, 300, 1000])
    with config.open("a") as stream:
        stream.write("B.Orientation Galactic Fixed 1.0 22.0\n")
    with pytest.raises(ValueError, match="same fixed"):
        source_position(config)


def test_log_table_integrates_across_knots(tmp_path):
    spec = tmp_path / "spectrum.dat"
    spec.write_text("IP LOGLOG\nDP 100 100\nDP 200 25\nDP 1000 5\n")
    result = integrate_table(spec, [100, 400, 1000])
    np.testing.assert_allclose(result, [5000 + 5000*np.log(2), 5000*np.log(2.5)])
    spec.write_text("IP LOGLOG\nDP 100 100\nDP 1000 0\n")
    np.testing.assert_allclose(integrate_table(spec, [100, 1000]), [45000.])
    # LOGLOG falls back for the entire table, even its positive intervals.
    spec.write_text("IP LOGLOG\nDP 100 100\nDP 200 25\nDP 1000 0\n")
    np.testing.assert_allclose(integrate_table(spec, [100, 200, 1000]), [6250., 10000.])
    spec.write_text("IP LOGLOG\nDP 100 100\nDP 1000 -1\n")
    with pytest.raises(ValueError, match="Invalid spectrum"):
        integrate_table(spec, [100, 1000])


def test_fold_checks_sky_position(tmp_path):
    config = tmp_path / "fixed.source"
    config.write_text("A.Orientation Galactic Fixed 25 30\nA.Flux 1\n"
                      "A.Spectrum Powerlaw 100 10000 1.0\n")
    parts = dict(longitude=30., latitude=25., edges=np.array([100., 1000., 10000.]),
                 components=np.array([[6., 2.], [5., 0.]]), flux=np.array([2., 1.]))
    template, _ = folded_source(config, parts)
    np.testing.assert_allclose(template, [4., 0.5])
    parts["longitude"] = 25.
    with pytest.raises(AssertionError):
        folded_source(config, parts)


def test_first_order_projection_separates_background_and_mismatch():
    background = np.array([0., 30., 40., 200.])
    template = np.array([1., 30., 10., 50.])
    estimate = 1.5 * background + .2 * template
    projection, residual = predict_amplitude_shift(
        template, estimate, background, background + 1.1 * template, 1.
    )
    assert projection == pytest.approx(-.2 / 1.5)
    assert residual == pytest.approx(.1)


def test_time_bins_local_coordinates_and_livetime(tmp_path):
    import healpy as hp

    times = np.array([0., 15., 30., 45.])
    event_times = np.array([0., 7., 15., 30.])
    indices = time_indices(event_times, times)
    np.testing.assert_array_equal(indices, [0, 0, 1, 2])
    for t in ([-1.], [45.], [np.nan]):
        with pytest.raises(ValueError):
            time_indices(t, times)
    theta, phi = hp.pix2ang(1, np.array([0, 4, 5, 11]))
    columns = [("TimeTags", "s", event_times), ("Psi local", "rad", theta),
               ("Chi local", "rad", phi), ("Phi", "rad", np.full(4, 0.2)),
               ("Energies", "keV", np.full(4, 150.)),
               ("Psi galactic", "deg", np.zeros(4)), ("Chi galactic", "deg", np.zeros(4))]
    events = {key: values for key, unit, values in columns}
    energy, angles = [100, 200], [0., 180.]
    pixels = local_cells(events, energy, angles, 1)
    np.testing.assert_array_equal(pixels, [0, 4, 5, 11])
    cached = np.column_stack((indices, pixels))
    live = np.array([15., 0., 15.])
    raw = tmp_path / "events.fits.gz"
    table = fits.BinTableHDU.from_columns(
        [fits.Column(name=key, unit=unit, format="D", array=v) for key, unit, v in columns])
    table.writeto(raw)
    sky_cube = np.zeros((1, 1, 768), dtype=int)
    sky_cube[0, 0, hp.ang2pix(8, 0., 0., lonlat=True)] = 4
    sky = dict(tutorial=sky_cube, alternate=sky_cube, time_counts=np.array([2, 1, 1]),
               phi=np.array(angles), tutorial_edges=np.array(energy), alternate_edges=np.array(energy))
    check_projections(cached, sky, times, (1, 1, 12))
    selected = filter_sky(raw, sky, times, live, cached)
    np.testing.assert_array_equal(selected["time_counts"], [2, 0, 1])
    assert selected["alternate"].sum() == selected["tutorial"].sum() == 3
    assert sky["alternate"].sum() == 4


def test_grouping_keeps_occulted_background_and_excludes_dead_intervals():
    seconds = np.array([15., 0., 15., 15.])
    zenith = np.array([[1., 0., 0.], [1., 0., 0.], [-1., 0., 0.], [-1., 0., 0.]])
    path = dict(theta=np.ones(4), phi=np.zeros(4), visible=np.array([15., 0., 0., 15.]),
                pixels=np.array([[0, 0, 0, 1], [1, 1, 1, 0]]),
                exposure=np.array([[10., 0., 0., 10.], [5., 0., 0., 5.]]))
    groups, keys, live = grouping(dict(livetime=seconds, zenith=zenith), path, 1, 2)
    np.testing.assert_array_equal(groups, [0, -1, 1, 2])
    np.testing.assert_array_equal(live, [15., 15., 15.])
    assert keys[1, 1] == -1
    rates = np.array([[1., 0.], [0., 2.]])
    folded = fold_groups(groups, path, rates)
    np.testing.assert_allclose(folded, [[10., 10.], [0., 0.], [5., 20.]])
    events = np.array([[0, 1], [1, 0], [2, 0], [3, 1], [3, 1]])
    counts, removed = group_counts(events, groups, (2,), chunk_size=2)
    np.testing.assert_array_equal(counts, [[0, 1], [1, 0], [0, 2]])
    assert removed == 1
    with pytest.raises(ValueError, match="outside"):
        group_counts(np.array([[-1, 0]]), groups, (2,))


def test_motion_recovers_source_with_varying_rate_and_earth_sector():
    rng = np.random.default_rng(93)
    sectors = np.repeat([0, 1], 4)
    seconds = rng.uniform(100., 200., size=8)
    background = rng.uniform(.8, 1.2, (8, 7, 1)) * rng.uniform(50., 70., (2, 7, 12))[sectors]
    source = rng.uniform(0., 20., background.shape)
    counts = background + .65 * source
    terms = moment_terms(counts, source, sectors, seconds, chunk=3)
    fit = solve_terms(terms)
    assert fit["scale"] == pytest.approx(.65, abs=1.e-10)
    recovered = background_margins(counts, source, sectors, fit["scale"])
    np.testing.assert_allclose(recovered, background)
    np.testing.assert_allclose(moment_terms(counts, source, sectors, seconds), terms)
    assert solve_terms(moment_terms(background, source, sectors, seconds))["scale"] == pytest.approx(0.)
    with pytest.raises(ValueError, match="contrast"):
        solve_terms(moment_terms(counts, 0 * source, sectors, seconds))


def test_fixed_margin_null_variance_against_exact_enumeration():
    # Under independence, the upper left count is hypergeometric with fixed margins.
    model = np.array([[[1., 4.]], [[2., 1.]]])
    scores, variance, probability = [], [], []
    for k in range(4):
        table = np.array([[[k, 3-k]], [[4-k, 1+k]]])
        coefficients = moment_terms(table, model, [0, 0], [1., 2.]).ravel()
        scores.append(coefficients[0])
        variance.append(coefficients[-1])
        probability.append(comb(4, k)*comb(4, 3-k)/comb(8, 3))
    assert np.dot(probability, scores) == pytest.approx(0.)
    np.testing.assert_allclose(variance, np.dot(probability, np.square(scores)))
