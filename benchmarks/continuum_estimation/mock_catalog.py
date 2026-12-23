"""Check the remaining DC4 emission against individual post-fit simulation files."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from mock_attribution import decomposition
from mock_composition import event_keys
from mock_covariance import sum_covariance
from mock_cygnus import EXTENDED
from mock_fit import observations
from mock_project import METHODS
from prepare_recovery import write_rows


def score_other(cache, output, label):
    """Keep all source labels out of the source estimate and the map."""
    files = sorted((cache/"extra").glob("*.npy"))
    names = [p.stem for p in files]
    if not files:
        raise ValueError("No additional component files.")
    events = [np.load(file, mmap_mode="r") for file in files]
    targets = [cache/"targets"/name for name in EXTENDED]
    groups = [np.load(t/"pointing.npz")["groups"] for t in targets]
    weights = [np.load(t/f"{label}.npy", mmap_mode="r") for t in targets]
    cells = int(np.prod(weights[0].shape[1:]))
    intervals = len(groups[0])
    if len(set(names)) != len(names):
        raise ValueError("Duplicate file in the catalog.")
    other = np.load(cache/"other_events.npy", mmap_mode="r")
    observed = event_keys([other], intervals, cells)
    components = event_keys(events, intervals, cells)
    np.testing.assert_array_equal(observed, components)
    del components, observed
    values, rows = [], []
    for name, data in zip(names, events):
        _, score, hist = sum_covariance(data, groups, weights)
        values.append(score)
        rows.append(dict(name=name, events=len(data), retained=hist.sum(), selected=hist[3:].sum()))
    scores = np.stack(values, axis=-1)
    write_rows(output/f"{label}_inventory.csv", rows)
    np.savez(output/f"{label}_other.npz", names=names, values=scores)
    print("Files", len(names), "events", sum(map(len, events)), flush=True)
    print("Exact joint match in time and detector bins", len(observed), flush=True)


def attribute(output):
    rows = []
    for method in METHODS:
        label = "frozen" if method == "frozen" else "limited"
        data = np.load(output/f"{label}_other.npz")
        modeled = np.load(output/f"{label}_components.npz")
        np.testing.assert_array_equal(modeled["sources"], EXTENDED)
        score, design, bands, covariance = observations(output, method, EXTENDED)
        components = np.concatenate([modeled["values"], data["values"]], axis=2)
        names = [*EXTENDED, *data["names"], "background"]
        for variant, matrix, fitted in [
                ("fixed", design, EXTENDED),
                ("free", np.concatenate([bands, design[:, :, 1:]], axis=-1),
                 ["Crab_below", "Crab", "Crab_above", *EXTENDED[1:]])]:
            total, pieces, base = decomposition(score, matrix, covariance, components)
            result = np.load(output/"fits"/f"{method}_{len(EXTENDED)}_{variant}.npz")
            np.testing.assert_allclose(result["scale"], total, atol=1.e-9)
            for i, key in enumerate(fitted):
                for name, value in zip(names, np.r_[pieces[i], base[i]]):
                    rows.append(dict(method=method, model=variant, name=key, component=name,
                                     value=value, relative_to_total=value/total[i] if total[i] != 0 else None))
    table = pd.DataFrame(rows)
    table.to_csv(output/"catalog.csv", index=False)
    subset = table[(table.model == "fixed") & (table.name == "cygX3")]
    print(subset.assign(magnitude=subset.value.abs()).sort_values("magnitude", ascending=False)
          .groupby("method").head(6)[["method", "component", "value"]].to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stage", required=True, choices=["frozen", "limited", "combine"])
    args = parser.parse_args()
    if args.stage == "combine":
        attribute(args.output)
    else:
        score_other(args.cache, args.output, args.stage)


if __name__ == "__main__":
    main()
