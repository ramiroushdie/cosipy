"""Repeat the fixed-shape X-3 solve after omitting each low-energy angular sector."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from mock_fit import observations
from mock_score import FIRST_ENERGY
from mock_unseen import operator
from mock_variable import ALL
from neighbor_spectra import NEIGHBOR, TARGET, TRANSIENT, estimate
from scatter_fit import OTHERS, expand, sliced, split_matrix


def selection(edges, sector, start, stop):
    """Keep all other target measurements. The angular cut affects X-3 alone."""
    if sector not in range(-1, 6) or not 0 <= start < stop <= edges:
        raise ValueError("Invalid energy block or angle sector.")
    groups = np.tile(np.eye(6)[np.arange(30)//5], (edges, 1, 1))
    if sector >= 0:
        groups[start:stop, :, sector] = 0.
    return groups


def solve_cut(directory, cache, label, sector):
    scores, physical, _, cov = observations(directory, "pointing", ALL)
    separate = sliced(cache, label)
    original = np.load(cache/"project.npz")[label]
    groups = selection(len(scores), sector, FIRST_ENERGY, 6)
    values, variance = expand((scores, cov), separate, groups)
    matrix = split_matrix(physical, original, groups)
    # A sector without any sampled variance carries no information. Keep the
    # same support for test measurements through the frozen linear operator.
    absent = np.diagonal(variance, axis1=1, axis2=2)[:, len(OTHERS):] == 0.
    groups *= (~absent)[:, None, :]
    matrix[:, len(OTHERS):][absent] = 0.
    transform = operator(values, matrix, variance)[TARGET:TARGET+1]
    scale, noise = estimate(transform, values, variance, 1. if label == "full" else .8)
    return scale, noise, groups, transform


def evaluate(full, train, cache):
    results = [(sector, solve_cut(full, cache, "full", sector), solve_cut(train, cache, "train", sector))
               for sector in range(-1, 6)]
    observed = sliced(train, "limited_unseen")
    split = sliced(cache, "test")
    catalog = np.load(full/"limited_catalog.npz")
    labels = [k.split("_3months")[0] for k in catalog["names"]]
    components = catalog["scores"][:, :, [labels.index(k) for k in ALL]]
    separate = np.load(cache/"components.npz")["scores"]
    rows = []
    for sector, (scale, noise, groups, transform), (training, err, held, mapping) in results:
        score, covariance = expand(observed, split, held)
        unseen, sigma = estimate(mapping, score, covariance, .2)
        parts = split_matrix(components, separate, groups)
        attribution = np.einsum("et,etk->k", transform[0], parts)
        rows.append(dict(omitted="none" if sector == -1 else f"{sector*30}-{(sector+1)*30}",
                         scale=scale, noise=noise, train=training, train_noise=err,
                         heldout=unseen, heldout_noise=sigma, x3=attribution[TARGET],
                         x1=attribution[NEIGHBOR], maxi=attribution[TRANSIENT],
                         source_off=scale-attribution[TARGET]))
    table = pd.DataFrame(rows)
    reference = pd.read_csv(cache/"scatter.csv")
    baseline = reference[(reference.sectors == 6) & (reference.model == "fixed")]
    for key in ("scale", "noise", "train", "heldout"):
        np.testing.assert_allclose(table[key].iloc[0], baseline[key].item(), atol=1.e-6)
    table.to_csv(cache/"sector_cut.csv", index=False)
    print(table.round(4).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("full", "train", "cache"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    evaluate(args.full, args.train, args.cache)


if __name__ == "__main__":
    main()
