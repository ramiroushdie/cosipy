"""A two-hop HEALPix correction to the DC3 interpolation benchmark."""

from time import perf_counter

import healpy as hp
import numpy as np
import torch
from torch import nn
from torch_geometric.nn import GCNConv


def rotated_holdouts(mask, turns):
    """Rotate by exact quarter turns in longitude on the DC3 RING grid."""
    nside = hp.npix2nside(mask.shape[-1])
    theta, phi = hp.pix2ang(nside, np.arange(mask.shape[-1]))
    rotated = hp.ang2pix(nside, theta, phi + turns * np.pi / 2)
    return mask[..., rotated] & ~mask


def circular_fill(data, visible):
    """Average the two nearest visible values, wrapping within each row."""
    pixels = np.arange(data.shape[1])
    left = np.maximum.accumulate(np.where(visible, pixels, -1), axis=1)
    right = np.minimum.accumulate(np.where(visible, pixels, len(pixels))[:, ::-1], axis=1)[:, ::-1]
    left = np.where(left < 0, left[:, -1:], left)
    right = np.where(right == len(pixels), right[:, :1], right)
    baseline = (np.take_along_axis(data, left, axis=1)
                + np.take_along_axis(data, right % len(pixels), axis=1)) / 2
    return baseline


def make_features(counts, hidden, *, ring=False):
    """Rebuild the circular interpolation and scale from visible counts only."""
    if counts.shape != hidden.shape or counts.ndim != 2 or hidden.dtype != bool:
        raise ValueError("Expected counts and a Boolean mask for each plane.")
    visible = ~hidden
    if not np.isfinite(counts[visible]).all() or (counts[visible] < 0).any():
        raise ValueError("Expected finite nonnegative visible counts.")
    data = np.where(visible, counts, 0.).astype(float)
    baseline = circular_fill(data, visible)
    if ring:
        # Keep the DC3 estimate only where an entire latitude ring is hidden.
        nside = hp.npix2nside(data.shape[1])
        rings = hp.pix2ring(nside, np.arange(data.shape[1]))
        boundaries = np.flatnonzero(np.diff(rings)) + 1
        for pixels in np.split(np.arange(data.shape[1]), boundaries):
            local = visible[:, pixels]
            filled = circular_fill(data[:, pixels], local)
            baseline[:, pixels] = np.where(local.any(axis=1, keepdims=True),
                                           filled, baseline[:, pixels])
    scale = data.sum(axis=1, keepdims=True) / np.maximum(visible.sum(axis=1, keepdims=True), 1)
    features = np.stack([np.log1p(baseline / np.maximum(scale, 1)), hidden], axis=-1)
    return torch.as_tensor(baseline), torch.as_tensor(features, dtype=torch.float32)


def lif_step(voltage, current):
    """Emit a binary spike with a smooth backward derivative and a soft reset."""
    voltage = 0.9 * voltage + current
    spike = (voltage >= 1).to(current.dtype)
    smooth = torch.sigmoid(5 * (voltage - 1))
    return voltage - spike, spike + (smooth - smooth.detach())


def spike_rate(current, steps=8):
    """Leaky integrate-and-fire response to constant current over simulation steps.

    A hard threshold emits one spike and subtracts one unit of charge. The
    sigmoid supplies a surrogate derivative only during backpropagation.
    Each forward pass starts with an empty membrane.
    """
    if steps < 1:
        raise ValueError("Use at least one integration step.")
    voltage = torch.zeros_like(current)
    total = torch.zeros_like(current)
    for _ in range(steps):
        voltage, spike = lif_step(voltage, current)
        total = total + spike
    return total / steps


class ResidualGCN(nn.Module):
    """Share two graph convolutions across planes, starting at the unmodified fill."""

    def __init__(self, nside, *, spiking=False):
        super().__init__()
        self.spiking = spiking
        pixels = np.arange(hp.nside2npix(nside))
        neighbors = hp.get_all_neighbours(nside, pixels)
        present = neighbors >= 0
        edges = np.stack([np.broadcast_to(pixels, neighbors.shape)[present], neighbors[present]])
        self.register_buffer("edges", torch.as_tensor(edges, dtype=torch.long))
        self.hidden = GCNConv(2, 8, cached=True)
        self.output = nn.Linear(8, 1)
        self.mix = GCNConv(8, 8, cached=True)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, baseline, features):
        current = self.hidden(features, self.edges)
        hidden = spike_rate(current) if self.spiking else current.relu()
        context = self.mix(hidden, self.edges).relu()
        correction = 0.25 * self.output(context).squeeze(-1).tanh()
        return baseline * (1 + features[..., 1] * correction.double())


def train_residual(counts, mask, seed, epochs, *, ring=False, spiking=False):
    """Use rotated patches for training and hold out whole planes for validation."""
    if epochs < 1:
        raise ValueError("Use at least one epoch.")
    start = perf_counter()
    data = counts.reshape(-1, counts.shape[-1])
    real = mask.reshape(data.shape)
    validation = np.arange(data.shape[0]) % 5 == 0
    batches = []
    for turns in (1, 2, 3):
        targets = rotated_holdouts(real, turns)
        selected = validation if turns == 3 else ~validation
        baseline, features = make_features(data[selected], (real | targets)[selected], ring=ring)
        target = torch.as_tensor(targets[selected])
        if not target.any():
            raise ValueError("No eligible rotated holdouts.")
        labels = torch.as_tensor(data[selected], dtype=torch.float64)[target]
        batches.append((baseline, features, target, labels))
    torch.manual_seed(seed)
    model = ResidualGCN(hp.npix2nside(data.shape[1]), spiking=spiking)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    prepared = perf_counter()

    def loss(batch):
        baseline, features, target, labels = batch
        prediction = model(baseline, features)[target]
        # A zero baseline stays exactly zero. Such cells have no learnable correction.
        return (prediction - labels * prediction.clamp_min(1e-12).log()).mean()

    with torch.no_grad():
        initial = loss(batches[-1]).item()
    for epoch in range(epochs):
        optimizer.zero_grad()
        loss(batches[epoch % 2]).backward()
        optimizer.step()
    with torch.no_grad():
        validation_change = loss(batches[-1]).item() - initial
        trained = perf_counter()
        baseline, features = make_features(data, real, ring=ring)
        estimate = model(baseline, features).numpy().reshape(counts.shape)
    return estimate, dict(preparation_s=prepared - start, training_s=trained - prepared,
                          inference_s=perf_counter() - trained, validation_nll_change=validation_change)
