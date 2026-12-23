import numpy as np

from masked_patterns import complete_patterns


def test_hidden_counts_cannot_change_shared_patterns():
    rng = np.random.default_rng(8)
    counts = rng.poisson(50., size=(2, 4, 12))
    hidden = rng.random(counts.shape) < 0.25
    changed = counts.astype(float)
    changed[hidden] = np.nan
    result = complete_patterns(counts, hidden, 2)
    other = complete_patterns(changed, hidden, 2)
    np.testing.assert_array_equal(result, other)
    np.testing.assert_array_equal(result[~hidden], counts[~hidden])
    assert np.isfinite(result).all() and (result >= 0).all()


def test_plane_levels_and_empty_data():
    counts = np.broadcast_to(np.arange(6.)[:, None], (6, 12)).copy()
    hidden = np.zeros_like(counts, dtype=bool)
    hidden[:, 2:5] = True
    result = complete_patterns(counts, hidden, 1)
    np.testing.assert_allclose(result, counts)


def test_each_energy_uses_only_its_visible_cells():
    from masked_patterns import energy_patterns

    rng = np.random.default_rng(18)
    data = rng.poisson(40., (2, 8, 48)).astype(float)
    mask = rng.random(data.shape) < 0.25
    predicted = energy_patterns(data, mask, 2)
    data[mask] = np.nan
    data[1] *= 10
    other = energy_patterns(data, mask, 2)
    np.testing.assert_array_equal(other[0], predicted[0])
    np.testing.assert_array_equal(predicted[0, ~mask[0]], data[0, ~mask[0]])


def test_replacement_leaves_visible_and_positive_fills_alone():
    from masked_patterns import replace_empty_fills

    counts = np.array([[0., 1., np.nan, np.nan], [0., 5., np.nan, np.nan], [0.] * 4])
    hidden = np.array([[False, False, True, True]] * 3)
    estimate = np.array([[0., 1., 0., 5.], [0., 5., 0., 2.], [0.] * 4])
    expected = estimate.copy()
    expected[:, 2] = [0.5, 1., 0.]
    np.testing.assert_array_equal(replace_empty_fills(counts, hidden, estimate), expected)
