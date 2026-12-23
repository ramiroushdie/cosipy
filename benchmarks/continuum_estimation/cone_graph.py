"""Compare a planar and a three-dimensional graph correction to a shared-pattern fill."""

import argparse
from pathlib import Path
from time import perf_counter

import healpy as hp
import numpy as np
import torch
from scipy.sparse import csr_matrix
from torch import nn

from masked_patterns import complete_patterns
from residual_recovery import rotated_holdouts


def neighbor_matrix(pixels):
    """Average existing HEALPix neighbors without treating missing neighbors as pixel -1."""
    ids = np.arange(pixels)
    neighbors = hp.get_all_neighbours(hp.npix2nside(pixels), ids).T
    rows, slots = np.where(neighbors >= 0)
    weights = 1. / np.bincount(rows)[rows]
    return csr_matrix((weights, (rows, neighbors[rows, slots])), shape=(pixels, pixels))


def propagate(values, graph, cross_angle):
    """Mix sky neighbors and, optionally, the neighboring scatter planes at the same energy."""
    pixels = values.shape[-1]
    sky = (graph @ values.reshape(-1, pixels).T).T.reshape(values.shape)
    if not cross_angle:
        return sky
    adjacent = np.zeros_like(values)
    adjacent[:, 1:] += values[:, :-1]
    adjacent[:, :-1] += values[:, 1:]
    degree = np.full(values.shape[1], 2.)
    degree[[0, -1]] = 1
    return (sky + adjacent / degree[None, :, None]) / 2


def pooled_graph(pixels):
    """Average four children, mix adjacent parents, then broadcast in RING order."""
    nside = hp.npix2nside(pixels)
    if nside < 2 or not hp.isnsideok(nside, nest=True):
        raise ValueError("Pooling needs a power-of-two nside of at least two.")
    parents = hp.nest2ring(nside // 2, hp.ring2nest(nside, np.arange(pixels)) // 4)
    gather = csr_matrix((np.ones(pixels), (parents, np.arange(pixels))),
                        shape=(pixels // 4, pixels))
    return (gather.T @ neighbor_matrix(pixels // 4) @ gather) / 4


def graph_input(counts, hidden, cross_angle, graph, coarse=None):
    """Hide both source and target before learning any patterns or normalizations."""
    base = complete_patterns(counts, hidden, 4)
    visible = np.where(hidden, 0., counts)
    mean = visible.sum(-1, keepdims=True) / np.maximum((~hidden).sum(-1, keepdims=True), 1)
    features = []
    for field in (np.log1p(base / np.maximum(mean, 1)), hidden.astype(float)):
        features.append(field)
        for transition in (graph, graph if coarse is None else coarse):
            field = propagate(field, transition, cross_angle)
            features.append(field)
    features.append(np.broadcast_to(np.log1p(mean)/10., counts.shape))
    return base, np.stack(features, axis=-1).astype(np.float32)


def correct(counts, mask, seed, cross_angle, epochs=20, pooled=False):
    """Learn a bounded two-hop graph filter on rotated source-shaped patches."""
    graph = neighbor_matrix(counts.shape[-1])
    coarse = pooled_graph(counts.shape[-1]) if pooled else None
    batches = []
    for turns in (1, 2):
        held = rotated_holdouts(mask, turns)
        if not held.any():
            raise ValueError("No eligible training cells.")
        base, features = graph_input(counts, mask | held, cross_angle, graph, coarse)
        batches.append((torch.from_numpy(features[held]), torch.from_numpy(base[held]),
                        torch.as_tensor(counts[held], dtype=torch.float64)))
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(7, 16), nn.ReLU(), nn.Linear(16, 1), nn.Tanh())
    nn.init.zeros_(net[2].weight)
    nn.init.zeros_(net[2].bias)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.003)
    for step in range(epochs):
        x, base, target = batches[step % len(batches)]
        optimizer.zero_grad()
        prediction = base * (1. + 0.25 * net(x).flatten().double())
        loss = (prediction - target * prediction.clamp_min(1e-10).log()).mean()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        result, features = graph_input(counts, mask, cross_angle, graph, coarse)
        result[mask] *= 1. + 0.25 * net(torch.from_numpy(features[mask])).flatten().double().numpy()
    return result


def main():
    from analyze_mask_geometry import distance_to_visible
    from compare_tutorial_fits import fit_template_amplitudes
    from prepare_recovery import write_rows
    from stress_fields import field

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = np.load(args.directory / "data.npz")
    s, mask = data["band"], data["mask"]
    truth = np.load(args.directory / "reference.npy")
    pixels = mask.shape[-1]
    neighbors = hp.get_all_neighbours(hp.npix2nside(pixels), np.arange(pixels)).T
    depth = np.stack([distance_to_visible(~plane, neighbors)
                      for plane in mask.reshape(-1, pixels)]).reshape(mask.shape)
    depths = []
    rows = []
    controls = {}
    for separation in (0, 5, 15, 45, 90):
        companion = np.zeros_like(s)
        if separation:
            companion = np.load(args.output / f"offset_{separation}.npz")["components"].sum(0)
        # Keep the primary and background draw fixed to isolate the companion.
        counts = field(truth, s, companion, 611, 1.)
        for method in ("patterns", "planar", "three_d", "pooled"):
            start = perf_counter()
            if method == "patterns":
                estimate = complete_patterns(counts, mask, 4)
            else:
                estimate = correct(counts, mask, args.seed, method != "planar", pooled=method == "pooled")
            elapsed = perf_counter() - start
            np.testing.assert_array_equal(estimate[~mask], counts[~mask])
            scale = fit_template_amplitudes(counts, s, estimate)[0][0]
            projected = None
            if separation == 0:
                controls[method] = estimate[mask]
                for hops in np.unique(depth[mask]):
                    selected = depth == hops
                    difference = estimate[selected] - truth[selected]
                    depths.append(dict(model_seed=args.seed, method=method, hops=hops,
                                       cells=selected.sum(), signed_counts=difference.sum(),
                                       mae=np.abs(difference).mean(),
                                       scaled_mae=(np.abs(difference)/np.sqrt(np.maximum(truth[selected], 1))).mean()))
                write_rows(args.output / f"depth_{args.seed}.csv", depths)
            else:
                change = estimate[mask] - controls[method]
                target = companion[mask]
                projected = change @ target / (target @ target)
            rows.append(dict(model_seed=args.seed, data_seed=611, separation=separation,
                             method=method, containment=0.6, primary=scale,
                             companion_projection=projected,
                             masked_bias=estimate[mask].sum()/(truth+companion)[mask].sum()-1,
                             masked_mae=np.abs((estimate-truth-companion)[mask]).mean(),
                             seconds=elapsed))
            print(rows[-1], flush=True)
            write_rows(args.output / f"graph_{args.seed}.csv", rows)


if __name__ == "__main__":
    main()
