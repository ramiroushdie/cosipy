"""Predict the next live 15-second DC4 count bin from two minutes of history."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import xlogy
from torch import nn

from bin_week import DAY_BINS
from residual_recovery import lif_step


def live_windows(counts, live, length=8):
    """Build causal windows entirely inside uninterrupted live intervals."""
    complete = np.lib.stride_tricks.sliding_window_view(live, length + 1).all(axis=1)
    targets = np.flatnonzero(complete) + length
    past = targets[:, None] + np.arange(-length, 0)
    return counts[past], counts[targets, 1], targets


def poisson_history(history, target, training):
    """Fit one coefficient per lag and energy band, plus a free intercept."""
    data = history.reshape(len(history), -1)
    center = data[training].mean(0)
    scale = np.maximum(data[training].std(0), 1.)
    design = np.column_stack([np.ones(len(data)), (data - center) / scale])
    x, y = design[training], target[training]
    initial = np.zeros(x.shape[1])
    initial[0] = np.log(y.mean())

    def objective(beta):
        eta = x @ beta
        rate = np.exp(eta)
        return (rate - y * eta).mean(), x.T @ (rate - y) / len(y)

    fit = minimize(objective, initial, jac=True, method="L-BFGS-B",
                   options={"ftol": 1e-14, "gtol": 1e-8})
    if not fit.success:
        raise RuntimeError(fit.message)
    return np.exp(design @ fit.x)


class TemporalRate(nn.Module):
    """Use continuous or spiking leaky units and a positive scalar rate readout."""

    def __init__(self, spiking):
        super().__init__()
        self.spiking = spiking
        self.input = nn.Linear(3, 16)
        self.readout = nn.Linear(16, 1)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(self, history):
        currents = self.input(history)
        voltage = torch.zeros_like(currents[:, 0])
        total = torch.zeros_like(voltage)
        for current in currents.unbind(dim=1):
            if self.spiking:
                voltage, activity = lif_step(voltage, current)
            else:
                voltage = 0.9 * voltage + current
                activity = voltage.relu()
            total = total + activity
        return self.readout(total / history.shape[1]).squeeze(-1).clamp(-8, 8).exp()


def train(history, target, training, validation, seed, spiking):
    """Scale on the training days and choose the epoch on the validation day."""
    torch.manual_seed(seed)
    network = TemporalRate(spiking)
    optimizer = torch.optim.Adam(network.parameters(), lr=0.003)
    train_counts = history[training].reshape(-1, 3)
    scaled = (history - train_counts.mean(0)) / np.maximum(train_counts.std(0), 1.)
    inputs = torch.as_tensor(scaled, dtype=torch.float32)
    level = target[training].mean()
    labels = torch.as_tensor(target / level, dtype=torch.float32)
    indices = torch.as_tensor(np.flatnonzero(training))
    best = float("inf")
    start = perf_counter()
    for epoch in range(1, 21):
        for rows in indices[torch.randperm(len(indices))].split(512):
            optimizer.zero_grad()
            rates = network(inputs[rows])
            loss = (rates - labels[rows] * rates.log()).mean()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            rates = network(inputs[validation])
            score = (rates - labels[validation] * rates.log()).mean().item()
            if score < best:
                best, chosen = score, epoch
                state = {key: value.clone() for key, value in network.state_dict().items()}
    network.load_state_dict(state)
    with torch.no_grad():
        predictions = network(inputs).numpy().astype(float) * level
    return predictions, chosen, perf_counter() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    week = np.load(args.directory / "week.npz")
    history, target, times = live_windows(week["counts"], week["live"])
    # Keep even the input histories on their own side of each split.
    training = times < 4 * DAY_BINS
    validation = (times >= 4 * DAY_BINS + 8) & (times < 5 * DAY_BINS)
    test = times >= 5 * DAY_BINS + 8
    if not all(group.any() for group in (training, validation, test)):
        raise ValueError("Expected usable windows in all three chronological splits.")
    rows = []

    def record(name, prediction, seed=None, epoch=None, seconds=None):
        actual = target[test]
        expected = np.maximum(prediction[test], 1e-8)
        deviance = 2 * (expected - actual + xlogy(actual, actual / expected))
        rows.append(dict(method=name, seed=seed, epoch=epoch, train_windows=training.sum(),
                         validation_windows=validation.sum(), test_windows=test.sum(),
                         mean_deviance=deviance.mean(), mae=np.abs(expected - actual).mean(),
                         bias=(expected - actual).mean(), seconds=seconds))

    record("constant", np.full(len(target), target[training].mean()))
    record("previous", history[:, -1, 1])
    record("mean_8", history[:, :, 1].mean(axis=1))
    start = perf_counter()
    regression = poisson_history(history, target, training)
    record("poisson", regression, seconds=perf_counter() - start)
    for spiking in (False, True):
        for seed in (0, 1, 2):
            prediction, epoch, seconds = train(history, target, training, validation, seed, spiking)
            record("spiking" if spiking else "continuous", prediction, seed, epoch, seconds)
    with (args.directory / "temporal.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
