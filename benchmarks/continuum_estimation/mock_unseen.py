"""Apply the frozen training score operator to a disjoint sample of mock events."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from mock_covariance import sum_covariance
from mock_cygnus import EXTENDED
from mock_fit import observations, whiten
from mock_project import METHODS
from mock_variable import ALL
from overlap import leakage_design
from prepare_recovery import write_rows


def operator(score, design, covariance):
    """Return the GLS operator in the original measured-energy and target axes."""
    size = score.size
    eye = np.eye(size).reshape(*score.shape, size)
    eye[np.diagonal(covariance, axis1=1, axis2=2) == 0.] = 0.
    _, both = whiten(score, np.concatenate([design, eye], axis=-1), covariance)
    x = both[:, :design.shape[2]]
    weights = both[:, design.shape[2]:]
    norms = np.linalg.norm(x, axis=0)
    if (norms <= 0.).any() or np.linalg.cond(x/norms) > 1.e7 or len(x) < len(norms):
        raise ValueError("Unidentifiable source contrast.")
    # Check the inverse in unit-norm coordinates. Sparse high-energy nuisance
    # responses can be many orders of magnitude fainter than the bright columns.
    normalized = np.linalg.pinv(x/norms) @ weights
    np.testing.assert_allclose(normalized @ (design.reshape(size, -1)/norms),
                               np.eye(len(norms)), atol=1.e-9)
    transform = normalized/norms[:, None]
    return transform.reshape(-1, *score.shape)


def apply_operator(mapping, scores, covariance, fraction):
    """Use a fixed training transform for both the held-out estimate and its counting noise."""
    if (not 0. < fraction <= 1. or mapping.shape[1:] != scores.shape
            or covariance.shape != (*scores.shape, scores.shape[1])):
        raise ValueError("Invalid exposure or score layout.")
    estimates = np.einsum("bem,em->b", mapping, scores)/fraction
    cov = np.einsum("bem,emn,cen->bc", mapping, covariance, mapping, optimize=True)/fraction**2
    return estimates, cov


def measure(train, split, cache, joint, method):
    stream = train.parent/(train.name+"_heldout")/"events.npy"
    events = np.load(stream, mmap_mode="r")
    targets = [cache/"targets"/name for name in ALL]
    groups = [np.load(folder/"pointing.npz")["groups"] for folder in targets]
    weights = [np.load(folder/f"{method}.npy", mmap_mode="r") for folder in targets]
    covariance, scores, used = sum_covariance(events, groups, weights)
    settings = json.loads((split/"split.json").read_text())
    np.testing.assert_array_equal(used, settings["testing"]["energy_counts"])
    np.savez(joint/f"{method}_unseen.npz", scores=scores, covariance=covariance,
             used=used, names=ALL)
    print(method, used.sum(), used[3:].sum(), flush=True)


def analyze(split, joint):
    fraction = json.loads((split/"split.json").read_text())["fraction"]
    rows = []
    for method in METHODS:
        label = "frozen" if method == "frozen" else "limited"
        held = np.load(joint/f"{label}_unseen.npz")
        np.testing.assert_array_equal(held["names"], ALL)
        for names, directory in [(EXTENDED, split), (ALL, joint)]:
            n = len(names)
            s, m, b, cov = observations(directory, method, names)
            for model in (("fixed", "free") if n == 9 else ("fixed", "free", "single", "split")):
                keys = list(names)
                if model == "free":
                    matrix = np.concatenate([b, m[:, :, 1:]], axis=-1)
                    keys = ["Crab_below", "Crab", "Crab_above", *keys[1:]]
                elif model == "fixed":
                    matrix = m
                else:
                    matrix = leakage_design(m, names.index("cygX3"), names.index("cygX1_hard"), model)
                    keys += ["leakage"] if model == "single" else ["leakage", "leakage_high"]
                transform = operator(s, matrix, cov)
                train, train_cov = apply_operator(transform, s, cov, fraction)
                check, test_cov = apply_operator(transform, held["scores"][:, :n],
                                                held["covariance"][:, :n, :n], 1.-fraction)
                if model in ("fixed", "free"):
                    original = np.load(directory/"fits"/f"{method}_{n}_{model}.npz")
                    np.testing.assert_allclose(train*fraction, original["scale"], atol=1.e-10)
                    np.testing.assert_allclose(train_cov*fraction**2, original["covariance"], atol=1.e-10)
                else:
                    table = pd.read_csv(directory/"overlap"/"parameters.csv")
                    subset = table[(table.method == method) & (table.variant == model)]
                    np.testing.assert_array_equal(subset.name, keys)
                    np.testing.assert_allclose(train, subset.scale, atol=1.e-10)
                for i, key in enumerate(keys):
                    rows.append(dict(method=method, sources=n, model=model, name=key,
                                     train=train[i], train_noise=np.sqrt(train_cov[i, i]),
                                     heldout=check[i], heldout_noise=np.sqrt(test_cov[i, i]),
                                     change=check[i]-train[i]))
    write_rows(joint/"unseen.csv", rows)
    tab = pd.DataFrame(rows)
    print(tab.query("sources == 10 and name == 'cygX3' and model != 'free'").round(3).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "split", "cache", "joint"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--stage", choices=["frozen", "limited", "combine"], required=True)
    args = parser.parse_args()
    if args.stage == "combine":
        analyze(args.split, args.joint)
    else:
        measure(args.train, args.split, args.cache, args.joint, args.stage)


if __name__ == "__main__":
    main()
