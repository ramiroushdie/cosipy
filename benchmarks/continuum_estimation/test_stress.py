"""Small controls for the continuum stress tests."""

import healpy as hp
import numpy as np
import pytest

from bin_dc4_background import bin_chunk
from leakage_recovery import solve_leakage


def test_dc4_units_and_half_open_bins():
    events = {"Energies": np.array([99., 100., 200., 300., 220.]),
              "Phi": np.radians([0., 0., 11., 0., 21.]),
              "Chi galactic": np.array([0., 30., 210., 0., 0.]),
              "Psi galactic": np.array([0., -20., 55., 0., 0.])}
    counts = bin_chunk(events, [100, 200, 300], [0, 10, 20])
    assert counts.sum() == 2
    assert counts[0, 0, hp.ang2pix(8, 30., -20., lonlat=True)] == 1
    assert counts[1, 1, hp.ang2pix(8, 210., 55., lonlat=True)] == 1


def test_response_mask_strict_threshold_and_empty_plane():
    from stress_recovery import response_mask

    source = np.array([[[1., 2., 4., 3.], [0., 0., 0., 0.]]])
    mask = response_mask(source, 0.7)
    assert mask.sum() == 1 and mask[0, 0, 2]
    with pytest.raises(ValueError):
        response_mask(source, 1.1)


def test_leakage_correction_recovers_source_with_wings():
    source = 100 * np.eye(12)[None]
    mask = source > 0
    source += 0.5 * np.roll(source, 1, axis=-1)
    counts = 200. + 0.7 * source
    recovered, raw, _ = solve_leakage(counts, source, mask, rank=1)
    assert raw < 0.67
    assert recovered == pytest.approx(0.7, abs=1e-4)
    with pytest.raises(ValueError):
        solve_leakage(counts, source, mask.astype(int))
    with pytest.raises(ValueError):
        solve_leakage(-counts, source, mask)


def test_scatter_edges_and_hidden_counts():
    pytest.importorskip("torch")
    from cone_graph import graph_input, neighbor_matrix, propagate

    graph = neighbor_matrix(48)
    counts = np.zeros((2, 6, 48))
    counts[0, 0] = 1.
    np.testing.assert_allclose(propagate(counts, graph, False), counts)
    shared = propagate(counts, graph, True)
    np.testing.assert_allclose(shared[0, 1], 0.25)
    assert not shared[1].any() and not shared[0, 2:].any()
    counts = np.random.default_rng(31).poisson(10, counts.shape).astype(float)
    mask = np.zeros_like(counts, dtype=bool)
    mask[..., 3:8] = True
    base, features = graph_input(counts, mask, True, graph)
    counts[mask] = np.nan
    changed, changed_features = graph_input(counts, mask, True, graph)
    np.testing.assert_array_equal(changed, base)
    np.testing.assert_array_equal(changed_features, features)


def test_signed_projection_and_degeneracy():
    pytest.importorskip("scipy", minversion="1.15")
    from mode_filter import project_modes

    source = np.eye(6, 48)[None]
    for scale in (1.2, -0.3):
        counts = 100. + scale * source
        fit = project_modes(counts, source[None], degree=0, rank=0)
        assert fit["scale"][0] == pytest.approx(scale)
        np.testing.assert_allclose(fit["background"], 100.)
    with pytest.raises(ValueError, match="cannot be separated"):
        project_modes(counts, np.stack([source, source]), degree=0, rank=0)


def test_pooling_preserves_constants_and_hidden_targets():
    pytest.importorskip("torch")
    from cone_graph import graph_input, neighbor_matrix, pooled_graph

    graph = neighbor_matrix(48)
    coarse = pooled_graph(48)
    np.testing.assert_allclose(coarse @ np.ones(48), 1.)
    counts = np.arange(6 * 48, dtype=float).reshape(1, 6, 48)
    mask = counts % 7 == 0
    _, original = graph_input(counts, mask, True, graph, coarse)
    counts[mask] = 1e9
    _, perturbed = graph_input(counts, mask, True, graph, coarse)
    np.testing.assert_array_equal(original, perturbed)


def test_profile_handles_empty_cells_and_bounds():
    from compare_tutorial_fits import fit_template_amplitudes

    signal = np.array([100., 30., 0., 20., 0.])
    background = np.array([0., 25., 40., 70., 0.])
    counts = 0.37 * signal + 2.5 * background
    scale, likelihood = fit_template_amplitudes(counts, signal, background)
    np.testing.assert_allclose(scale, [0.37, 2.5], atol=1e-10)
    assert likelihood == pytest.approx(0., abs=1e-8)
    zero, _ = fit_template_amplitudes(background, signal, background)
    np.testing.assert_allclose(zero, [1e-10, 1.], atol=1e-10)
    limited, _ = fit_template_amplitudes([3, 200], [1, 0], [0, 1])
    np.testing.assert_allclose(limited, [3., 100.])
    with pytest.raises(ValueError, match="indistinguishable"):
        fit_template_amplitudes(counts, signal + background, 2 * (signal + background))


@pytest.mark.parametrize("level", [0.003, 0.19, 0.97, 1.3])
def test_profile_recovers_faint_injection(level):
    from compare_tutorial_fits import fit_template_amplitudes

    background = np.array([2e7, 4e7, 8e7, 2e7, 8e6])
    source = np.array([1000., 35000., 58000., 2000., 4000.])
    fit, _ = fit_template_amplitudes(background + level * source, source, background)
    np.testing.assert_allclose(fit, [level, 1.], atol=1e-10)
