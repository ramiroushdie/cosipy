"""Use the spacecraft history to test Cyg X-3 while both bright contaminants are inactive."""

import argparse
import json
from pathlib import Path

import numpy as np

from mock_bands import BANDS
from mock_covariance import measure_covariance
from mock_fit import compare
from mock_inputs import link
from mock_project import project_target
from mock_score import solve_one
from split_continuum_states import restricted_path


PAIR = ("Crab", "cygX3")
EXCLUDED = ("cygX1_hard", "MAXIJ1820")


def visible_control(live, x3, x1, maxi):
    """Include all live control intervals, even those with the target behind Earth."""
    if (live.ndim != 1 or any(v.shape != live.shape or not np.isfinite(v).all()
                             or np.any(v < 0.) or np.any(v > live) for v in (live, x3, x1, maxi))):
        raise ValueError("Invalid visibility on the live-time grid.")
    use = (live > 0) & (x1 == 0) & (maxi == 0)
    if not np.any(use & (x3 > 0)):
        raise ValueError("The target has no exposure in the control.")
    return use


def prepare(initial, cache, output):
    """Apply the same time cut to the observed events, source response and live time."""
    original = initial/"rates"
    rates = cache/"rates"
    rates.mkdir(exist_ok=True, parents=True)
    output.mkdir(exist_ok=True, parents=True)
    point = dict(np.load(original/"pointing.npz"))
    paths = {n: dict(np.load(original/f"{n}_path.npz")) for n in (*PAIR, *EXCLUDED)}
    live = point["livetime"]
    target = paths["cygX3"]["visible"]
    use = visible_control(live, target, *(paths[n]["visible"] for n in EXCLUDED))
    np.savez(rates/"pointing.npz", **dict(point, livetime=live*use))
    for name in PAIR:
        np.savez(rates/f"{name}_path.npz", **restricted_path(paths[name], use))
        link(original/f"{name}.npy", rates/f"{name}.npy")
    for name in (*BANDS, "bands"):
        link(original/f"{name}.npy", rates/f"{name}.npy")
    link(initial/"events.npy", cache/"events.npy")
    events = np.load(cache/"events.npy", mmap_mode="r")
    cells = (len(point["phi"])-1)*12*int(point["nside"])**2
    hist = np.zeros(len(point["energy"])-1, dtype=np.int64)
    for offset in range(0, len(events), 1_000_000):
        t, c = events[offset:offset+1_000_000].T
        hist += np.bincount(c[use[t]]//cells, minlength=len(hist))
    record = dict(rows=len(events), retained=int(hist.sum()), fitted=int(hist[3:].sum()),
                  excluded=int(len(events)-hist.sum()), energy_counts=hist.tolist(),
                  seconds=live[use].sum(), target_seconds=target[use].sum(),
                  fraction_visible=target[use].sum()/target.sum())
    (output/"observation.json").write_text(json.dumps(record, indent=2)+"\n")
    print(record, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "score", "project", "covariance", "fit"])
    parser.add_argument("initial", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--targets", choices=PAIR, nargs="+", default=PAIR)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.initial, args.cache, args.output)
    if args.stage in ("score", "project"):
        for name in args.targets:
            if args.stage == "score":
                solve_one(args.cache, args.output, name)
            else:
                project_target(args.cache, args.output, name, PAIR)
    if args.stage == "covariance":
        for method in ("frozen", "limited"):
            measure_covariance(args.cache, args.output, method, PAIR)
    if args.stage == "fit":
        rates = args.cache/"rates"
        unit = np.array([float(np.load(rates/f"{n}_path.npz")["flux"]) for n in PAIR])
        compare(args.output, unit, np.load(rates/"bands.npy").sum(axis=0), PAIR, sizes=(2,))


if __name__ == "__main__":
    main()
