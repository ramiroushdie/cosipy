"""Localize bright-neighbor residuals in measured energy and scatter angle."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from harmonic_pointing import harmonic_exposure
from mock_fit import observations
from mock_score import FIRST_ENERGY
from mock_unseen import operator
from mock_variable import ALL, VARIABLE
from motion_field import event_file
from neighbor_spectra import NEIGHBOR, TARGET, TRANSIENT
from scatter_scores import accumulate, arrays


def contributions(expected, actual, coeff):
    """Keep the signed model residual and the effect on a frozen target amplitude."""
    if (expected.ndim != 2 or expected.shape != actual.shape or coeff.shape != (len(expected),)
            or not all(np.isfinite(a).all() for a in (expected, actual, coeff))):
        raise ValueError("Expected measured-energy by angle arrays and one weight per energy.")
    return (actual-expected)*coeff[:, None]


def audit(cache, folder, cygnus, output, name):
    source = ALL.index(name)
    scores, model, _, cov = observations(folder, "pointing", ALL)
    contrast = operator(scores, model, cov)[TARGET]
    groups, weights = arrays(cache)
    rates = cache/"rates"
    point = np.load(rates/"pointing.npz")
    path = dict(np.load(rates/f"{name}_path.npz"))
    response = np.load(rates/f"{name}.npy", mmap_mode="r")
    if name == VARIABLE:
        item, = (cygnus/"extra").glob(f"{name}_*.npy")
        events = np.load(item, mmap_mode="r")
    else:
        events = event_file(cygnus, name)
    catalog = np.load(folder/"limited_catalog.npz")
    labels = [k.split("_3months")[0] for k in catalog["names"]]
    observed = catalog["scores"][:, :, labels.index(name)]
    pieces = (observed-model[:, :, source])*contrast
    total = float((observed*contrast).sum())
    np.testing.assert_allclose(total, pieces.sum(), atol=1.e-9)
    rows = []
    for j in (source, TARGET):
        values, variance, counts = accumulate(events, [groups[j]], [weights[j]], 0)
        if j == TARGET:
            prediction = np.load(output/"project.npz")["full"][:, :, source]
        else:
            angles = harmonic_exposure(groups[j], path, len(response), 12).astype(np.float32)
            prediction = np.zeros_like(values)
            for e in range(FIRST_ENERGY, len(values)):
                area = np.ascontiguousarray(response[:, e].reshape(len(response), -1))
                projected = (angles @ area).reshape(weights[j][:, e].shape)
                prediction[e] = np.einsum("gpi,gpi->p", weights[j][:, e], projected, dtype=float)
        np.testing.assert_allclose(prediction.sum(axis=1), model[:, j, source], atol=1.e-8, rtol=1.e-6)
        np.testing.assert_allclose(values.sum(axis=1), observed[:, j], atol=1.e-10)
        shift = contributions(prediction, values, contrast[:, j])
        np.testing.assert_allclose(shift.sum(axis=1), pieces[:, j], atol=1.e-8)
        for e in range(FIRST_ENERGY, len(values)):
            for a in range(values.shape[1]):
                rows.append(dict(source=name, score=ALL[j], energy=e, low=point["energy"][e],
                                 high=point["energy"][e+1], phi=point["phi"][a],
                                 phi_end=point["phi"][a+1], events=counts[e, a],
                                 predicted=prediction[e, a], simulated=values[e, a],
                                 variance=variance[e, a, 0], coefficient=contrast[e, j],
                                 x3_change=shift[e, a], x3_variance=variance[e, a, 0]*contrast[e, j]**2))
    data = pd.DataFrame(rows)
    data.to_csv(output/f"{name}_angle.csv", index=False)
    print(name, "total", total, "own", pieces[:, source].sum(), "cross", pieces[:, TARGET].sum(),
          "other", np.delete(pieces, [source, TARGET], axis=1).sum(), flush=True)
    for cut in (6, 9, 19):
        first = data[data.energy < cut]
        tab = first.groupby(["score", first.phi//30])[["predicted", "simulated", "x3_change"]].sum()
        print(cut, tab.round(5).to_string(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "folder", "cygnus", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--source", choices=[ALL[NEIGHBOR], ALL[TRANSIENT]], required=True)
    args = parser.parse_args()
    audit(args.cache, args.folder, args.cygnus, args.output, args.source)


if __name__ == "__main__":
    main()
