"""Verify both learned margins against explicit iterative proportional fitting."""

import numpy as np
import pytest

from balance_maps import balance, balanced_planes


def test_both_margins_and_odds_ratios_survive_scaling():
    rows = np.array([[.1, .9], [0., 1.]])
    columns = np.array([[.4, .6], [.25, .75]])
    pattern = np.array([[1.1, .82], [.67, 1.32]])
    left, right, info = balance(rows, columns, pattern)
    cube = left[:, :, None]*right[:, None, :]*pattern
    np.testing.assert_allclose(cube.sum(axis=1), columns, atol=1.e-10)
    np.testing.assert_allclose(cube.sum(axis=2), rows, atol=1.e-10)
    assert info["before"] > .01 and info["after"] < 1.e-10
    expected = pattern[0, 0]*pattern[1, 1]/(pattern[0, 1]*pattern[1, 0])
    actual = cube[0, 0, 0]*cube[0, 1, 1]/(cube[0, 0, 1]*cube[0, 1, 0])
    assert actual == pytest.approx(expected)
    with pytest.raises(ValueError, match="converge"):
        balance(rows, columns, pattern, iterations=1)
    with pytest.raises(ValueError, match="normalized"):
        balance(2.*rows, columns, pattern)


def test_balanced_plane_sums_and_zero_mass():
    rng = np.random.default_rng(501)
    margins = dict(totals=np.array([[29., 0.], [51., 3.]]), combined=rng.poisson(4., size=(4, 48)),
                   pointing=rng.dirichlet(np.ones(4), size=(2, 2)),
                   direction=rng.dirichlet(np.ones(48), size=(2, 2)))
    diagnostics = []
    blocks = np.stack(list(balanced_planes(margins, diagnostics)), axis=1)
    np.testing.assert_allclose(blocks.sum(axis=0), margins["totals"][..., None]*margins["direction"],
                               atol=1.e-8)
    np.testing.assert_allclose(blocks.sum(axis=3).transpose(1, 2, 0),
                               margins["totals"][..., None]*margins["pointing"], atol=1.e-10)
    assert blocks.min() == 0. and len(diagnostics) == 2
