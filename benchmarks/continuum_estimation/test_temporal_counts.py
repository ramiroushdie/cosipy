import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")
from temporal_counts import live_windows, poisson_history, TemporalRate
from bin_week import bin_events


def test_windows_never_see_the_target_or_cross_dead_time():
    data = np.arange(18).reshape(6, 3)
    live = np.array([True, True, True, False, True, True])
    x, y, idx = live_windows(data, live, 2)
    np.testing.assert_array_equal(idx, [2])
    np.testing.assert_array_equal(x[0], data[:2])
    assert y[0] == data[2, 1]
    changed = data.copy()
    changed[2] = 10000
    np.testing.assert_array_equal(live_windows(changed, live, 2)[0], x)


def test_half_open_energy_and_time_bins():
    t = np.array([0., 14., 15., 15., 30.])
    e = np.array([100., 300., 1000., 10000., 500.])
    result = bin_events(t, e, np.array([0., 15., 30.]))
    np.testing.assert_array_equal(result, [[1, 1, 0], [0, 0, 1]])


@pytest.mark.parametrize("spiking", [False, True])
def test_state_resets_across_windows(spiking):
    torch.manual_seed(1)
    model = TemporalRate(spiking)
    with torch.no_grad():
        model.readout.weight.fill_(0.1)
    history = torch.randn(5, 8, 3)
    predicted = model(history)
    assert predicted.std() > 0
    torch.testing.assert_close(model(history.flip(0)), predicted.flip(0))
    assert torch.isfinite(predicted).all() and (predicted > 0).all()


def test_poisson_fit_excludes_later_observations():
    rng = np.random.default_rng(42)
    history = rng.poisson(15, (200, 8, 3))
    target = rng.poisson(120, len(history))
    training = np.arange(len(history)) < 150
    result = poisson_history(history, target, training)
    target[~training] += 5000
    history[-1] += 20
    changed = poisson_history(history, target, training)
    np.testing.assert_array_equal(result[:-1], changed[:-1])
    np.testing.assert_allclose(result[training].mean(), target[training].mean(), rtol=1e-6)
