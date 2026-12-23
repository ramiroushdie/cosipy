"""Check graph geometry, return paths and separation of training and evaluation."""

import healpy as hp
import numpy as np
import pytest

from graph_pool import graph_walks, transition, walk_predictions
from pool_detector import VARIANTS, build_margins, pooled_distribution, pooled_planes


def test_graph_conserves_exposure_and_is_reversible():
    pixels = np.r_[-1, np.arange(40)]
    prior = np.geomspace(.5, 1.e4, len(pixels))
    graph = transition(pixels, prior, 2, nested=True).toarray()
    np.testing.assert_allclose(graph.sum(axis=0), 1.)
    np.testing.assert_allclose(graph @ prior, prior)
    np.testing.assert_allclose(graph*prior, (graph*prior).T)
    assert graph.min() >= 0. and graph[0, 0] == 1. and not graph[0, 1:].any()
    assert not graph[1:, 0].any()
    for bad in ([-1, -1], [0, 0], [0, 48], [1, -2]):
        with pytest.raises(ValueError):
            transition(bad, [1., 1.], 2, nested=True)
    with pytest.raises(ValueError):
        transition([0, 1], [0., 2.], 2, nested=True)
    with pytest.raises(ValueError):
        graph_walks(np.array([[1, 0]]), np.ones(1), 12, 1)


def test_detector_ring_and_pointing_nested_are_the_same_graph():
    size = hp.nside2npix(2)
    pixels = np.arange(size)
    keys = np.column_stack([np.zeros_like(pixels), hp.ring2nest(2, pixels)])
    rows, cols = graph_walks(keys, np.ones(size), size, 2)
    np.testing.assert_allclose(rows.toarray(), cols.toarray())
    isolated = transition([-1, 0], [2., 3.], 2, nested=True)
    np.testing.assert_array_equal(isolated.toarray(), np.eye(2))


def test_remove_a_count_including_every_return_path():
    prior = np.arange(1., 13.)
    prior /= prior.sum()
    walk = transition(np.arange(12), prior, 1, nested=False)
    hist = np.arange(24.).reshape(2, 1, 12)/3.
    hist[0, 0, 7] = 1.
    for steps, (deleted, complete) in zip((1, 2, 4), walk_predictions(hist, prior, walk)):
        matrix = np.linalg.matrix_power(walk.toarray(), steps)
        assert np.diag(matrix).max() > 0.
        for plane in range(2):
            src = hist[plane, 0]
            np.testing.assert_allclose(complete[plane, 0], (matrix @ src+prior)/(src.sum()+1.))
            for i in range(12):
                reduced = src.copy()
                reduced[i] = max(0., reduced[i]-1.)
                expected = (matrix @ reduced+prior)/(reduced.sum()+1.)
                np.testing.assert_allclose(deleted[plane, 0, i], expected[i], atol=2.e-15)


def test_graph_mixture_handles_an_empty_plane_and_normalizes():
    prior = np.arange(1., 13.)
    walk = transition(np.arange(12), prior, 1, nested=False)
    hist = np.zeros((4, 3, 12))
    dist, weights = pooled_distribution(hist, prior, walk=walk, extended=True)
    np.testing.assert_allclose(dist, np.broadcast_to(prior/prior.sum(), hist.shape))
    assert weights.shape == (4, 3, 11)
    np.testing.assert_allclose(weights.sum(axis=2), 1.)
    with pytest.raises(ValueError):
        pooled_distribution(hist, prior, walk=2.*walk)


@pytest.mark.parametrize("variant", VARIANTS)
def test_train_only_map_ignores_test_counts(variant):
    rng = np.random.default_rng(2410)
    shape = (6, 4, 2, 12)
    train = rng.poisson(2., size=shape)
    test = rng.poisson(.5, size=shape)
    info = dict(nside=1, keys=np.column_stack([np.zeros(6, int), np.arange(-1, 5)]),
                seconds=np.linspace(1., 6., 6))
    response = np.full(shape, .25)

    def prediction(data, excluded):
        margins = build_margins(data-excluded, response, info, 1., variant)
        return np.stack(list(pooled_planes(margins, degree=0)), axis=1)

    original = prediction(train+test, test)
    test[:, :, 0, 0] += 1000
    np.testing.assert_array_equal(prediction(train+test, test), original)
    np.testing.assert_allclose(original.sum(axis=(0, 3)),
                               (train-response).sum(axis=(0, 3)).clip(min=0.))


def test_graph_changes_the_map_without_moving_the_source_fit():
    from estimate_detector import estimate_background
    from test_motion import example

    seconds, background, source = example()
    observed = background+.7*source
    fit = estimate_background(observed, source, seconds, first=1, degree=(1, 2))
    keys = np.column_stack([np.zeros(len(seconds), int), np.arange(-1, len(seconds)-1)])
    other = estimate_background(observed, source, seconds, first=1, degree=(1, 2),
                                variant="both", keys=keys, nside=1)
    np.testing.assert_array_equal(fit["scores"], other["scores"])
    assert fit["scale"] == other["scale"]
    assert not np.array_equal(fit["background"], other["background"])
    with pytest.raises(ValueError, match="pointing keys"):
        estimate_background(observed, source, seconds, first=1, degree=(1, 2), variant="graph")


def test_summary_requires_matched_splits():
    import pandas as pd

    from summarize_graph import SEEDS, SOURCES, paired_scores

    data = pd.DataFrame([
        dict(name=name, seed=seed, variant=variant, deviance=100.-index, first_bin=3,
             fraction=.8, scale=1., expected=12., observed=9, empty_planes=2, unsupported=0)
        for name in SOURCES for seed in SEEDS for index, variant in enumerate(VARIANTS)])
    paired = paired_scores(data)
    np.testing.assert_allclose(paired.both_vs_pooled, .03)
    np.testing.assert_allclose(paired.graph_after_wider, 1.-97./99.)
    with pytest.raises(ValueError, match="Missing"):
        paired_scores(data.iloc[1:])
    data.loc[0, "observed"] = 7
    with pytest.raises(ValueError, match="Inconsistent"):
        paired_scores(data)
