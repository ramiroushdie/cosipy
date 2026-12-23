"""Verify the occultation selection with simulation labels after freezing the weights."""

import argparse
from pathlib import Path

import numpy as np

from mock_attribution import decomposition
from mock_covariance import sum_covariance
from mock_fit import observations
from mock_project import METHODS
from motion_field import event_file
from occultation import PAIR
from prepare_recovery import write_rows


def audit(transfer, cygnus, cache, output):
    transient, = (cygnus/"extra").glob("MAXIJ1820_*.npy")
    components = dict(Crab=event_file(transfer, "Crab"), x3=event_file(transfer, "cygX3"),
                      x1=event_file(cygnus, "cygX1_hard"), maxi=np.load(transient, mmap_mode="r"))
    folders = [cache/"targets"/name for name in PAIR]
    groups = [np.load(folder/"pointing.npz")["groups"] for folder in folders]
    records = []
    for method in METHODS:
        label = "frozen" if method == "frozen" else "limited"
        if method != "pointing":
            weights = [np.load(folder/f"{label}.npy", mmap_mode="r") for folder in folders]
            terms, counts = [], {}
            for name, component in components.items():
                _, score, used = sum_covariance(component, groups, weights)
                terms.append(score)
                counts[f"{name}_events"] = int(used.sum())
                counts[f"{name}_selected"] = int(used[3:].sum())
            measures = np.stack(terms, axis=-1)
        score, matrix, bands, cov = observations(output, method, PAIR)
        for model in ("fixed", "free"):
            response = matrix if model == "fixed" else np.concatenate([bands, matrix[:, :, 1:]], axis=2)
            total, parts, rest = decomposition(score, response, cov, measures)
            fit = np.load(output/"fits"/f"{method}_2_{model}.npz")
            np.testing.assert_allclose(total, fit["scale"], atol=1.e-9)
            row = dict(method=method, model=model, x3_scale=total[-1],
                       noise=np.sqrt(fit["covariance"][-1, -1]), **dict(zip(components, parts[-1])),
                       remainder=rest[-1], source_off=total[-1]-parts[-1, 1], **counts)
            records.append(row)
    write_rows(output/"terms.csv", records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("transfer", "cygnus", "cache", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    audit(args.transfer, args.cygnus, args.cache, args.output)


if __name__ == "__main__":
    main()
