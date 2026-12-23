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
