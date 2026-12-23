"""Keep simulations out of the mock estimator and check the joint energy solve."""

import gzip
import json

from astropy.io import fits
import numpy as np
import pandas as pd
import pytest

from mock_cache import index_week
from mock_covariance import sum_covariance
from mock_fit import fit_designs, solve_energies, whiten
from mock_inputs import join_weeks, verify_weeks
from mock_project import project_pair
from mock_score import selected_count


def test_weekly_index_uses_local_instrument_coordinates(tmp_path):
    columns = [fits.Column(name=name, unit=unit, format="D", array=values)
               for name, unit, values in [
                   ("Energies", "keV", [180., 230., 310.]), ("Phi", "rad", [.03, 1., 2.]),
                   ("TimeTags", "s", [1., 10., 11.]), ("Psi local", "rad", [.1, .2, 2.]),
                   ("Chi local", "rad", [.1, .1, .3])]]
    path = tmp_path/"table.fits.gz"
    with gzip.open(path, "wb") as stream:
        fits.BinTableHDU.from_columns(columns).writeto(stream)
    point = dict(time=np.array([0., 10., 20.]), livetime=np.array([10., 0.]), nside=1,
                 energy=np.array([100., 200., 400.]), phi=np.array([0., 60., 180.]))
    result = index_week(path, tmp_path/"week.npy", point)
    assert result["retained"] == 1 and result["excluded"] == 2
    data = np.load(tmp_path/"week.npy")
    np.testing.assert_array_equal(data[:, 0], [0, 1, 1])
    np.testing.assert_array_equal(data[:, 1]//12, [0, 2, 3])


def test_combined_cache_can_be_reopened(tmp_path):
    weeks = tmp_path/"weeks"
    weeks.mkdir()
    for i in range(1, 15):
        events = np.array([[i-1, 1], [i-1, 37]], dtype=np.int32)
        np.save(weeks/f"week_{i}.npy", events)
        row = dict(week=i, rows=2, retained=2, excluded=0, tmin=2*i, tmax=2*i+1, backward_steps=0)
        pd.DataFrame([row]).to_csv(weeks/f"week_{i}.csv", index=False)
    point = dict(energy=np.arange(5), nside=1, phi=np.array([0., 180.]), livetime=np.ones(14))
    join_weeks(tmp_path, tmp_path, point)
    assert np.load(tmp_path/"events.npy", mmap_mode="r").shape == (28, 2)
    summary = json.loads((tmp_path/"observation.json").read_text())
    assert summary["fitted"] == 14 and summary["energy_counts"] == [14, 0, 0, 14]
    manifest = pd.read_csv(tmp_path/"weeks.csv")
    with pytest.raises(ValueError, match="14"):
        verify_weeks(manifest.iloc[:-1])
    manifest.loc[3, "tmin"] = manifest.loc[2, "tmax"]
    with pytest.raises(ValueError, match="Overlapping"):
        verify_weeks(manifest)


def test_energy_covariance_uses_the_same_events_in_each_partition():
    rng = np.random.default_rng(902)
    weights = [rng.normal(size=(2, 4, 2, 12)), rng.normal(size=(3, 4, 2, 12))]
    groups = [np.array([0, 0, 1, 1, -1]), np.array([1, 2, 0, 1, -1])]
    events = np.column_stack([rng.integers(0, 5, 110), rng.integers(0, 96, 110)])
    cov, values, used = sum_covariance(events, groups, weights, chunk=17)
    for e in range(4):
        selected = events[(events[:, 1]//24 == e) & (events[:, 0] != 4)]
        w = np.array([[weight.reshape(len(weight), -1)[group[t], i]
                       for weight, group in zip(weights, groups)] for t, i in selected])
        assert used[e] == len(selected)
        np.testing.assert_allclose(values[e], w.sum(axis=0))
        np.testing.assert_allclose(cov[e], w.T @ w)
    with pytest.raises(ValueError, match="live-time"):
        sum_covariance(events, [groups[0], groups[1].clip(0)], weights)


def test_contrasts_use_the_correct_pointing_matrix():
    rng = np.random.default_rng(779)
    physical = rng.random((5, 6))
    angular = rng.normal(size=(5, 6))
    rates = rng.random((6, 4, 2, 12))
    weights = rng.normal(size=(2, 5, 4, 2, 12))
    actual = project_pair(physical, angular, rates, weights)
    for expected, exposure, w in zip(actual, [physical, physical, angular], [weights[0], weights[1], weights[1]]):
        np.testing.assert_allclose(expected, np.einsum("ga,aepi,gepi->e", exposure, rates, w),
                                   rtol=1.e-6, atol=1.e-6)


def test_free_crab_bands_and_other_sources_recover_their_inputs():
    rng = np.random.default_rng(90)
    bands = rng.normal(size=(7, 3, 3))
    other = rng.normal(size=(7, 3, 2))
    fixed = np.concatenate([bands.sum(axis=2, keepdims=True), other], axis=2)
    free = np.concatenate([bands, other], axis=2)
    truth = np.array([.8, 1.3, 1.7, .25, .9])
    noise = rng.normal(size=(7, 3, 3))
    cov = noise @ noise.swapaxes(1, 2) + np.eye(3)
    fit = fit_designs(free @ truth, fixed, bands, cov)
    np.testing.assert_allclose(fit["free"]["scale"], truth)
    np.testing.assert_allclose(fit["free"]["positive"], truth)
    assert fit["free"]["gap"] < 1.e-20
    assert fit["fixed"]["gap"] > 0.
    truth = np.array([.7, .35, -.2])
    fits = fit_designs(fixed@truth, fixed, bands, cov)
    for method in ["integrated", "fixed"]:
        np.testing.assert_allclose(fits[method]["scale"], truth)
    assert fits["fixed"]["positive"][-1] == 0.
    info = sum(x.T@np.linalg.solve(c, x) for c, x in zip(cov, fixed))
    np.testing.assert_allclose(fits["fixed"]["covariance"], np.linalg.inv(info))


def test_energy_solve_rejects_inconsistent_or_singular_inputs():
    score = np.ones((3, 2))
    design = np.ones((3, 2, 2))
    cov = np.stack([np.eye(2)]*3)
    with pytest.raises(ValueError, match="identifiable"):
        solve_energies(score, design, cov)
    cov[0] = 0.
    with pytest.raises(ValueError, match="zero variance"):
        whiten(score, design, cov)
    score[0] = design[0] = 0.
    y, _ = whiten(score, design, cov)
    assert y.size == 4
    cov[1, 0, 1] = cov[1, 1, 0] = 1.1
    with pytest.raises(ValueError, match="semidefinite"):
        whiten(score, design, cov)


def test_attribution_separates_a_bright_unmodeled_neighbor():
    from mock_attribution import decomposition

    design = np.array([[[1., .8], [.3, 1.]], [[.7, .5], [.2, .9]]])
    cov = np.broadcast_to(np.eye(2), (2, 2, 2))
    components = design*np.array([1., 18.])
    data = components.sum(axis=-1)
    total, parts, rest = decomposition(data, design, cov, components)
    np.testing.assert_allclose(total, [1., 18.])
    np.testing.assert_allclose(parts, np.diag([1., 18.]), atol=1.e-12)
    np.testing.assert_allclose(rest, 0., atol=1.e-12)
    reduced, wrong, _ = decomposition(data[:, :1], design[:, :1, :1], cov[:, :1, :1],
                                       components[:, :1, :])
    assert reduced[0] > 12.
    np.testing.assert_allclose(reduced[0]-wrong[0, 1], 1.)


def test_joint_event_accounting_checks_multiplicity_across_chunks():
    from mock_composition import check_subset, event_keys

    a = np.array([[1, 0], [0, 1], [1, 0], [2, 1]])
    b = np.array([[1, 0], [0, 0]])
    all_keys = event_keys([a, b], 3, 2)
    np.testing.assert_array_equal(all_keys, [0, 1, 2, 2, 2, 5])
    assert check_subset(all_keys, np.array([0, 2, 2, 2]), chunk=2) == 2
    with pytest.raises(ValueError, match="exceeds"):
        check_subset(all_keys, np.array([0, 2, 2, 2, 2]), chunk=2)
    with pytest.raises(ValueError, match="outside"):
        event_keys([np.array([[3, 1]])], 3, 2)


def test_joint_map_uses_physical_coefficients_and_round_trips(tmp_path):
    from mock_map import combine_templates, write_map
    from pool_detector import pooled_margins

    rng = np.random.default_rng(3091)
    counts = rng.poisson(1., size=(5, 4, 2, 48))
    a, b = rng.uniform(0., .2, size=(2, *counts.shape))
    source = combine_templates([a, b], [.5, 2.])
    np.testing.assert_allclose(source, .5*a+2*b)
    with pytest.raises(ValueError, match="nonnegative"):
        combine_templates([a, b], [-.1, 1.])
    with pytest.raises(ValueError, match="Mismatched"):
        combine_templates([a, -b], [1., 1.])
    margins = pooled_margins(counts, source, np.ones(5), 1.)
    totals = write_map(tmp_path/"background.npy", counts.shape, margins)
    saved = np.load(tmp_path/"background.npy")
    assert saved.min() >= 0.
    np.testing.assert_allclose(totals, (counts-source).sum(axis=(0, 3)), rtol=1.e-6)
    np.testing.assert_allclose(saved.sum(axis=(0, 3), dtype=float), totals)


def test_exact_remainder_includes_counts_in_gaps_and_repeats():
    from mock_composition import other_events

    input_keys = np.array([0, 1, 2, 2, 2, 5, 6])
    removed = np.array([1, 2, 2, 5])
    for block in (1, 2, 9):
        other = other_events(input_keys, removed, cells=2, chunk=block)
        np.testing.assert_array_equal(other, [[0, 0], [1, 0], [3, 0]])
    with pytest.raises(ValueError, match="Unexpected"):
        other_events(input_keys, np.array([3, 5]), cells=2)


def test_repeated_simulated_source_events_are_subtracted_individually():
    from check_mock_map import subtract_events

    data = np.array([[[[3, 4]]], [[[1, 5]]]], dtype=np.int32)
    source = np.array([[0, 0], [0, 0], [1, 1], [2, 1]])
    groups = np.array([0, 1, -1])
    result = subtract_events(data, [source], groups, chunk=2)
    np.testing.assert_array_equal(result.ravel(), [1, 4, 1, 4])
    np.testing.assert_array_equal(data.ravel(), [3, 4, 1, 5])
    with pytest.raises(ValueError, match="exceed"):
        subtract_events(data, [source, source], groups)


def test_split_reconstructs_every_event_independent_of_chunk_size(tmp_path):
    from mock_split import split_events

    events = np.column_stack([np.arange(100), np.arange(100)%48]).astype(np.int32)
    point = dict(livetime=np.arange(100) % 5, energy=np.arange(5), phi=np.arange(2), nside=1)
    train, test = tmp_path/"training.npy", tmp_path/"testing.npy"
    records = []
    for block in (1, 17, 100):
        summary = split_events(events, point, train, test, 2420, .8, block)
        actual = np.vstack([np.load(train), np.load(test)])
        np.testing.assert_array_equal(actual[actual[:, 0].argsort()], events)
        kept = [summary[n]["retained"] for n in ("training", "testing")]
        assert sum(kept) == 80 and min(kept) > 0
        records.append(summary)
    assert records[0] == records[1] == records[2]
    with pytest.raises(ValueError, match="fraction"):
        split_events(events, point, train, test, 2420, 1.)


def test_variable_source_uses_only_complete_active_intervals(tmp_path):
    from mock_variable import VARIABLE, apply_state

    raw, cache = tmp_path/"raw", tmp_path/"work"
    raw.mkdir()
    path = dict(visible=np.array([1., .75, 1.]), exposure=np.array([[1., .75, 1.]]), flux=1.)
    np.savez(raw/f"{VARIABLE}_path.npz", **path)
    np.savez(raw/"pointing.npz", time=np.arange(4), livetime=np.ones(3))
    np.save(raw/f"{VARIABLE}.npy", np.ones(3))
    curve = tmp_path/"curve.dat"
    curve.write_text("IP LINLIN\nDP 0 1\nDP 1 1\nDP 2 0\nDP 3 0\nEN\n")
    apply_state(raw, cache, tmp_path, curve)
    restricted = np.load(cache/"rates"/f"{VARIABLE}_path.npz")
    np.testing.assert_array_equal(restricted["visible"], [1., 0., 0.])
    np.testing.assert_array_equal(restricted["exposure"], [[1., 0., 0.]])


def test_predicted_counts_select_energy_and_retain_all_pointings():
    cube = np.zeros((2, 5, 3, 7))
    cube[:, :3] = 123.
    cube[0, 3, 2, 1] = 3.
    cube[1, 4, 1, 5] = 8.
    assert selected_count(cube) == 11.
    with pytest.raises(ValueError):
        selected_count(cube[0])
