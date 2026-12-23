import numpy as np
import pytest

from energy_fit import band_cell_weights, band_contributions
from scatter_angles import select_masked_angles


def test_scatter_split_preserves_energy_terms_and_background_scaling():
    # Two true energies overlap in measured space. One direction has no support.
    components = np.array([[[[2., 3.], [1., 0.]]], [[[1., 0.], [4., 0.]]]])
    background = np.array([[[4., 2.], [1., 0.]]])
    counts = 0.3 * components.sum(0) + 1.2 * background
    weights = band_cell_weights(counts, components.sum(0), background, 0.3, 1.2)
    split = (components * weights).sum(-1)
    expected = band_contributions(counts, components, background, 0.3, 1.2)
    np.testing.assert_allclose(split.sum((1, 2)), expected)
    assert split.sum() == pytest.approx(0.3)
    assert weights[0, 1, 1] == 0
    assert weights[0, 0, 0] < 0
    rescaled = band_cell_weights(counts, components.sum(0), 2 * background, 0.3, 0.6)
    np.testing.assert_allclose(weights, rescaled)


def test_scatter_split_rejects_boundary():
    with pytest.raises(ValueError, match="interior"):
        band_cell_weights(np.ones(2), np.array([1., 0.]), np.ones(2), 0., 1.)


def test_angle_selection_preserves_visible_cells_and_excludes_upper_bin():
    mask = np.ones((2, 4, 3), dtype=bool)
    mask[0, 1, 0] = False
    edges = np.array([78., 84., 90., 96., 102.])
    selected = select_masked_angles(mask, edges, 84, 90)
    assert selected.sum() == 5
    assert not selected[0, 1, 0]
    assert selected[:, 1].sum() == 5
    with pytest.raises(ValueError, match="edges"):
        select_masked_angles(mask, edges, 85, 90)
