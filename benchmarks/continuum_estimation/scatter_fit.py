"""Test whether the scatter-angle dependence separates X-3 from brighter sources."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from mock_fit import observations
from mock_unseen import operator
from mock_variable import ALL
from neighbor_spectra import NEIGHBOR, TARGET, TRANSIENT, estimate


OTHERS = [i for i in range(len(ALL)) if i != TARGET]


def partition(variance, count):
    """Use the training variance to merge empty sectors into the nearest live sector."""
    if (variance.ndim != 2 or variance.shape[1] != 30 or count not in (1, 3, 6, 30)
            or not np.isfinite(variance).all() or (variance < 0.).any()):
        raise ValueError("Expected nonnegative variances in 30 scatter-angle bins.")
    bins = np.arange(30)
    index = np.minimum(bins//5, 2) if count == 3 else bins//(30//count)
    groups = np.tile(np.eye(count)[index], (len(variance), 1, 1))
    for e, values in enumerate(variance):
        active = np.flatnonzero(values @ groups[e] > 0.)
        if not len(active):
            continue
        nearest = active[np.abs(index[:, None]-active).argmin(axis=1)]
        groups[e] = np.eye(count)[nearest]
    np.testing.assert_array_equal(groups.sum(axis=2), 1.)
    return groups


def expand(data, sliced, groups):
    """Keep the other nine scores and split one score with its cross covariance."""
    score, cov = data
    split, cross = sliced
    np.testing.assert_allclose(score[:, TARGET], split.sum(axis=1), atol=1.e-9)
    np.testing.assert_allclose(cov[:, TARGET], cross.sum(axis=1), atol=1.e-12)
    expanded = np.column_stack([score[:, OTHERS], np.einsum("ea,eak->ek", split, groups)])
    n = len(OTHERS)
    block = np.zeros((*expanded.shape, expanded.shape[1]))
    block[:, :n, :n] = cov[:, OTHERS][:, :, OTHERS]
    shared = np.einsum("eat,eak->ekt", cross, groups)
    block[:, n:, :n] = shared[:, :, OTHERS]
    block[:, :n, n:] = block[:, n:, :n].swapaxes(1, 2)
    # Each event contributes to only one scatter-angle sector.
    diagonal = n+np.arange(groups.shape[-1])
    block[:, diagonal, diagonal] = shared[:, :, TARGET]
    return expanded, block


def split_matrix(original, split, groups):
    """Expand either a model matrix or the simulated contributions, preserving its sum."""
    np.testing.assert_allclose(split.sum(axis=1), original[:, TARGET], atol=1.e-8, rtol=1.e-6)
    extra = np.einsum("eaj,eak->ekj", split, groups)
    return np.concatenate([original[:, OTHERS], extra], axis=1)


def nuisance(matrix, scheme):
    """Profile out selected contaminants in X-3 sectors only."""
    if scheme == "fixed":
        return matrix
    if scheme not in ("X1", "pair", "energy"):
        raise ValueError("Unknown cross-response model.")
    n = len(OTHERS)
    indices = [NEIGHBOR] if scheme == "X1" else [NEIGHBOR, TRANSIENT]
    additions = np.zeros((*matrix.shape[:2], len(indices)))
    additions[:, n:] = matrix[:, n:, indices]
    if scheme != "energy":
        return np.concatenate([matrix, additions], axis=2)
    blocks = [matrix]
    for e, subset in enumerate(matrix[:, n:]):
        columns = subset[:, [TARGET, *indices]]
        norm = np.linalg.norm(columns, axis=0)
        if len(columns) < 3 or np.any(norm == 0.) or np.linalg.cond(columns/norm) > 1.e6:
            continue
        block = np.zeros_like(additions)
        block[e] = additions[e]
        blocks.append(block)
    if len(blocks) == 1:
        raise ValueError("No energy bin separates all three source directions.")
    return np.concatenate(blocks, axis=2)


def sliced(folder, name):
    table = np.load(folder/f"{name}.npz")
    np.testing.assert_array_equal(table["names"], ALL)
    return table["scores"], table["covariance"]


def fits(folder, cache, label):
    """Freeze the target operator at every angular resolution before reading any labels."""
    s, m, _, v = observations(folder, "pointing", ALL)
    fraction = .8 if label == "train" else 1.
    score, cross = sliced(cache, label)
    templates = np.load(cache/"project.npz")
    np.testing.assert_array_equal(templates["names"], ALL)
    rows = []
    for count in (1, 3, 6, 30):
        groups = partition(cross[:, :, TARGET], count)
        y, covariance = expand((s, v), (score, cross), groups)
        physical = split_matrix(m, templates[label], groups)
        for mode in (("fixed", "X1", "pair") if count == 1 else ("fixed", "X1", "pair", "energy")):
            matrix = nuisance(physical, mode)
            target = operator(y, matrix, covariance)[TARGET:TARGET+1]
            scale, noise = estimate(target, y, covariance, fraction)
            check = np.einsum("et,etk->k", target[0], matrix)
            np.testing.assert_allclose(check, np.eye(matrix.shape[2])[TARGET], atol=1.e-8)
            if count == 1 and mode == "fixed":
                raw = np.load(folder/"fits"/"pointing_10_fixed.npz")
                np.testing.assert_allclose(scale*fraction, raw["scale"][TARGET], atol=1.e-7)
                np.testing.assert_allclose(noise*fraction, np.sqrt(raw["covariance"][TARGET, TARGET]))
            if mode == "fixed":
                base = noise
            if noise < base*(1.-1.e-7):
                raise ValueError("Nuisance parameters decreased the conditional noise.")
            rows.append((dict(sectors=count, model=mode, extra=matrix.shape[-1]-len(ALL),
                              scale=scale, noise=noise, inflation=noise/base), groups, target))
    return rows

def compare(full, train, output, evaluate=False):
    full_fits = fits(full, output, "full")
    training = fits(train, output, "train")
    test = sliced(train, "limited_unseen")
    split_test = sliced(output, "test")
    rows = []
    for (row, _, _), (sub, groups, weights) in zip(full_fits, training, strict=True):
        if (row["sectors"], row["model"]) != (sub["sectors"], sub["model"]):
            raise ValueError("The two fits used different scatter partitions.")
        score, cov = expand(test, split_test, groups)
        check, noise = estimate(weights, score, cov, .2)
        row.update(train=sub["scale"], train_noise=sub["noise"], train_extra=sub["extra"],
                   heldout=check, heldout_noise=noise)
        rows.append(row)
    data = pd.DataFrame(rows)
    filename = output/"scatter.csv"
    if evaluate:
        pd.testing.assert_frame_equal(pd.read_csv(filename), data)
        catalog = np.load(full/"limited_catalog.npz")
        names = [k.split("_3months")[0] for k in catalog["names"]]
        pieces = catalog["scores"][:, :, [names.index(k) for k in ALL]]
        separate = np.load(output/"components.npz")
        np.testing.assert_array_equal(separate["names"], ALL)
        for row, groups, transform in full_fits:
            components = split_matrix(pieces, separate["scores"], groups)
            parts = np.einsum("et,etk->k", transform[0], components)
            row.update(x3=parts[TARGET], x1=parts[NEIGHBOR], maxi=parts[TRANSIENT], crab=parts[0],
                       remaining=row["scale"]-parts.sum(), source_off=row["scale"]-parts[TARGET])
        data = pd.DataFrame(rows)
        filename = output/"scatter_terms.csv"
    data.to_csv(filename, index=False)
    print(data.round(3).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("full", "train", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    compare(args.full, args.train, args.output, args.evaluate)


if __name__ == "__main__":
    main()
