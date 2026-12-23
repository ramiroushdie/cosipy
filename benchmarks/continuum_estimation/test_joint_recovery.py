"""Small, independent checks on the joint source and background fit."""

import numpy as np
import pytest

from joint_recovery import fit_joint, poisson_gap, power_law


def test_known_source_and_unknown_angular_pattern():
    planes = np.arange(8) * 50 + 100
    directions = np.linspace(0.7, 1.3, 8)
    background = (planes[:, None] * directions)[None, ...]
    source = np.eye(8)[None, ...] * 80
    counts = background + 1.7 * source
    fit = fit_joint(counts, source, rank=1, penalty=1e-5)
    assert fit["scale"] == pytest.approx(1.7, abs=1e-4)
    np.testing.assert_allclose(fit["background"], background, rtol=1e-4)
    assert fit_joint(background, source, 1, penalty=1e-5)["scale"] < 1e-4
    for scale in (1.5, 1.9):
        fixed = fit_joint(counts, source, 1, penalty=1e-5, fixed_scale=scale)
        assert fixed["objective"] > fit["objective"] + 0.5


def test_empty_cells_and_invalid_inputs():
    counts = np.array([[[0., 0.], [12., 24.]]])
    assert poisson_gap(counts, np.ones_like(counts)) == pytest.approx(
        4 - 36 + 12 * np.log(12) + 24 * np.log(24)
    )
    with pytest.raises(ValueError):
        fit_joint(-counts, counts, 1)
    with pytest.raises(ValueError):
        fit_joint(counts, counts, 2)
    with pytest.raises(ValueError):
        fit_joint(counts, np.zeros_like(counts), 1)


def test_normalized_power_law_and_index_derivative():
    fold = power_law(np.eye(2), np.array([300., 500., 1000.]))
    counts, derivative = fold(2.)
    assert counts.sum() == pytest.approx(1.)
    assert counts[0] == pytest.approx((1/300 - 1/500) / (1/300 - 1/1000))
    difference = (fold(2.0001)[0] - fold(1.9999)[0]) / 0.0002
    np.testing.assert_allclose(derivative, difference, rtol=1e-6)


def test_free_index_recovers_folded_spectrum():
    # Two disjoint responses, with different sky pixels for every scatter angle.
    directions = np.eye(8)
    response = np.zeros((2, 2, 8, 8))
    response[0, 0] = 1000 * directions
    response[1, 1] = 1000 * directions[:, ::-1]
    fold = power_law(response, np.array([300., 500., 1000.]))
    source, _ = fold(2.45)
    data = 200 + 1.3 * source
    result = fit_joint(data, fold(2.2)[0], rank=1, spectrum=fold)
    assert result["scale"] == pytest.approx(1.3, abs=1e-4)
    assert result["index"] == pytest.approx(2.45, abs=1e-4)


def test_paired_injections_share_only_the_background():
    from check_injections import paired_counts

    background = np.full((2, 4, 16), 100.)
    source = np.zeros_like(background)
    source[:, :, 0] = 100.
    null, faint, full = [data for _, data in paired_counts(background, source, 104)]
    for counts in (faint, full):
        np.testing.assert_array_equal(counts[..., 1:], null[..., 1:])
        assert np.all(counts[..., 0] > null[..., 0])
    repeated = list(paired_counts(background, source, 104))
    np.testing.assert_array_equal(repeated[-1][1], full)


@pytest.mark.parametrize("log_start", [False, True])
def test_separate_overlapping_templates(log_start):
    background = (np.linspace(80, 150, 12)[:, None] * np.linspace(0.7, 1.3, 12))[None]
    primary = 80 * np.eye(12)[None]
    secondary = 0.65 * primary + 0.35 * primary[..., ::-1]
    counts = background + 1.2 * primary + 0.35 * secondary
    pair = np.stack([primary, secondary])
    fit = fit_joint(counts, pair, 1, penalty=1e-5, log_start=log_start)
    np.testing.assert_allclose(fit["scale"], [1.2, 0.35], atol=1e-4)
    np.testing.assert_allclose(fit["background"], background, rtol=1e-4)
    with pytest.raises(ValueError, match="dependent"):
        fit_joint(counts, np.stack([primary, primary * 2]), 1)
    with pytest.raises(ValueError, match="free amplitudes"):
        fit_joint(counts, pair, 1, fixed_scale=1.)
