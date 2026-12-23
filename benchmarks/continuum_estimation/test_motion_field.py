"""Keep source fitting, prediction and truth diagnostics separate."""

import numpy as np
import pandas as pd
import pytest

from check_detector import residual_table
from estimate_detector import estimate_background
from motion_field import project_source, shared_covariance, unmix
from sky_field import combined_field
from summarize_motion import check_keys, collect
from test_motion import example


def test_combined_estimator_preserves_units_and_residual_counts(tmp_path):
    seconds, background, source = example()
    data = background + .7*source
    original = data.copy()
    target = np.lib.format.open_memmap(tmp_path/"background.npy", mode="w+",
                                       dtype=np.float32, shape=data.shape)
    result = estimate_background(data, source, seconds, first=1, degree=(1, 2), output=target)
    assert result["background"] is target
    assert (target >= 0).all()
    np.testing.assert_allclose(target.sum(axis=(0, 3), dtype=float),
                               (data-max(0., result["scale"])*source).sum(axis=(0, 3)),
                               rtol=1.e-6)
    for key in ("pointing_weights", "direction_weights"):
        np.testing.assert_allclose(result[key].sum(axis=-1), 1.)
    assert not result["scores"][0].any()
    np.testing.assert_array_equal(data, original)
    converted = estimate_background(data, 3*source, seconds, first=1, degree=(1, 2))
    assert 3*converted["scale"] == pytest.approx(result["scale"])
    np.testing.assert_allclose(converted["background"], target, rtol=1.e-6)
    for bad in (data, source, target[:, :1], np.empty_like(data, dtype=int)):
        with pytest.raises(ValueError, match="writable"):
            estimate_background(data, source, seconds, first=1, degree=1, output=bad)


def test_shared_events_keep_cross_terms():
    events = np.array([[0, 0], [1, 1], [2, 1], [3, 1], [1, 1]], dtype=int)
    a = np.array([0, 1, -1, 0])
    b = np.array([0, 0, -1, 1])
    wa = np.array([[1., -2.], [3., 4.]]).reshape(2, 1, 1, 2)
    wb = np.array([[2., -3.], [5., 6.]]).reshape(2, 1, 1, 2)
    table = np.array([[1., 2.], [4., -3.], [-2., 6.], [4., -3.]])
    cov, count = shared_covariance([events[:2], events[2:]], [a, b], [wa, wb], chunk=2)
    assert count == 4
    np.testing.assert_allclose(cov, table.T @ table)
    with pytest.raises(ValueError, match="live"):
        shared_covariance([events], [a, b.clip(0)], [wa, wb])
    with pytest.raises(ValueError, match="outside"):
        shared_covariance([events + [4, 0]], [a, b], [wa, wb])


def test_projected_cross_response_matches_explicit_contraction():
    rng = np.random.default_rng(712)
    rates = rng.random((5, 3, 4, 12)).astype(np.float32)
    exposure = rng.random((6, 5))
    weights = rng.normal(size=(6, 3, 4, 12))
    expected = np.einsum("ga,gepi,aepi->", exposure, weights, rates)
    assert project_source(weights, exposure, rates) == pytest.approx(expected, abs=2.e-6)


def test_joint_amplitudes_and_correlated_noise():
    response = np.array([[1., -.25], [.5, 1.]])
    truth = np.array([1., .18])
    covariance = np.array([[3., -.5], [-.5, 1.]])
    scale, cov, cond = unmix(response @ truth, response, covariance)
    np.testing.assert_allclose(scale, truth)
    np.testing.assert_allclose(response @ cov @ response.T, covariance)
    assert cond >= 1.
    with pytest.raises(ValueError, match="Indistinguishable"):
        unmix(truth, np.ones((2, 2)), covariance)
    with pytest.raises(ValueError, match="covariance"):
        unmix(truth, response, response)


def test_whole_field_uses_background_once():
    background = np.ones((2, 3, 4))
    x = (background, 2*background, 3*background, .3)
    y = (background, 4*background, 5*background, .5)
    combined, templates, units = combined_field(iter([x, y]))
    np.testing.assert_array_equal(combined, 7*background)
    np.testing.assert_array_equal(templates, np.stack([x[2], y[2]]))
    assert units == [.3, .5]
    with pytest.raises(AssertionError):
        combined_field(iter([x, (2*background, *y[1:])]))


def test_summary_checks_for_duplicate_and_missing_runs():
    keys = ["name", "seed"]
    expected = [("Crab", 1), ("Crab", 2)]
    table = pd.DataFrame(expected, columns=keys)
    check_keys(table.iloc[::-1], keys, expected)
    for bad in (table.iloc[:1], pd.concat([table, table.iloc[:1]])):
        with pytest.raises(ValueError, match="duplicate"):
            check_keys(bad, keys, expected)


def test_summary_preserves_null_as_a_method(tmp_path):
    (tmp_path/"draw_1.csv").write_text("method,gain\nnull,\nevents,0.8\n")
    result = collect(tmp_path, "draw_*.csv")
    assert result.method.tolist() == ["null", "events"]
    assert np.isnan(result.gain.iloc[0])


def test_background_projection_is_separate_from_count_offset():
    _, b, s = example()
    w = s/(s**2).sum()
    edges = np.arange(b.shape[1]+1.)
    table = residual_table(b+.25*s, b, s, s, w, edges)
    assert sum(row["background_projection"] for row in table) == pytest.approx(.25)
    assert sum(row["residual_term"] for row in table) == pytest.approx(.75)
    with pytest.raises(ValueError, match="nonnegative"):
        residual_table(-b, b, s, s, w, edges)
