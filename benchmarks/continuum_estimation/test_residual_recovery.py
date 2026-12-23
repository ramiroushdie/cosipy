import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")
from residual_recovery import ResidualGCN, make_features, rotated_holdouts


def test_blind_preprocessing_and_inference():
    counts = np.arange(48, dtype=float).reshape(1, 48)
    mask = np.zeros_like(counts, dtype=bool)
    mask[:, [0, 1, 8, 12, 47]] = True
    holdout = rotated_holdouts(mask, 1)
    assert holdout.any() and not (holdout & mask).any()
    hidden = mask | holdout
    baseline, features = make_features(counts, hidden)
    changed = counts.copy()
    changed[hidden] += 1e6
    changed_baseline, changed_features = make_features(changed, hidden)
    assert torch.equal(features, changed_features)
    assert torch.equal(baseline, changed_baseline)
    model = ResidualGCN(2)
    assert torch.equal(model(baseline, features), baseline)
    with torch.no_grad():
        model.output.weight.fill_(0.15)
    rates = model(baseline, features)
    assert torch.equal(model(changed_baseline, changed_features), rates)
    np.testing.assert_array_equal(rates.detach().numpy()[~hidden], counts[~hidden])
    assert (rates >= 0).all()


def test_interpolation_wrap_and_zero_support():
    counts = np.array([[100., 2., 10., 30., 100.], [0.] * 5])
    mask = np.array([[True, False, True, False, True]] * 2)
    base, features = make_features(counts, mask)
    np.testing.assert_array_equal(base, [[16, 2, 16, 30, 16], [0] * 5])
    assert torch.isfinite(features).all()


def test_no_visible_cells_and_single_visible_cell():
    counts = np.array([[2., 3., 4.], [5., 6., 7.]])
    mask = np.array([[True, True, True], [True, False, True]])
    baseline, features = make_features(counts, mask)
    np.testing.assert_array_equal(baseline, [[0., 0., 0.], [6., 6., 6.]])
    assert torch.isfinite(features).all()


def test_real_source_never_enters_training_or_prediction():
    from residual_recovery import train_residual

    counts = np.arange(6 * 48, dtype=float).reshape(1, 6, 48)
    hidden = np.zeros_like(counts, dtype=bool)
    hidden[..., 8:13] = True
    changed = counts.copy()
    changed[hidden] += 1e6
    original, _ = train_residual(counts, hidden, seed=7, epochs=2)
    perturbed, _ = train_residual(changed, hidden, seed=7, epochs=2)
    np.testing.assert_array_equal(original, perturbed)
    np.testing.assert_array_equal(original[~hidden], counts[~hidden])


def test_ring_edges_do_not_borrow_from_another_latitude():
    counts = np.array([[99., 2., 4., 8., 50., 60., 70., 80., 1., 1., 1., 1.]])
    mask = np.zeros_like(counts, dtype=bool)
    mask[0, 0] = True
    mask[0, 4:8] = True
    base, _ = make_features(counts, mask, ring=True)
    assert base[0, 0] == 5  # wrap to pixel 3 instead of pixel 11
    np.testing.assert_array_equal(base[0, 4:8], [4.5] * 4)  # empty ring fallback
    changed = counts.copy()
    changed[mask] = np.nan
    new_base, _ = make_features(changed, mask, ring=True)
    assert torch.equal(base, new_base)


def test_spike_rate_resets_and_has_a_training_gradient():
    from residual_recovery import spike_rate

    current = torch.tensor([0., 0.6, 1.1], requires_grad=True)
    rates = spike_rate(current, steps=4)
    torch.testing.assert_close(rates, torch.tensor([0., 0.5, 1.]))
    assert torch.equal(spike_rate(current, steps=4), rates)
    rates.sum().backward()
    assert torch.isfinite(current.grad).all() and current.grad[1] > 0


def test_spiking_training_is_blind_to_source():
    from residual_recovery import train_residual

    counts = np.arange(6 * 48, dtype=float).reshape(1, 6, 48)
    mask = np.zeros_like(counts, dtype=bool)
    mask[..., 8:13] = True
    params = dict(seed=7, epochs=3, ring=True, spiking=True)
    estimate, _ = train_residual(counts, mask, **params)
    changed = counts.copy()
    changed[mask] += 1e6
    perturbed, _ = train_residual(changed, mask, **params)
    np.testing.assert_array_equal(estimate, perturbed)
    np.testing.assert_array_equal(estimate[~mask], counts[~mask])
