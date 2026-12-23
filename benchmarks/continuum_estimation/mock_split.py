"""Split a mock event stream before estimating the source or the detector background."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from mock_covariance import measure_covariance
from mock_cygnus import EXTENDED
from mock_fit import compare
from mock_inputs import link
from mock_project import project_target
from mock_score import solve_one


def split_events(events, pointing, train, test, seed, fraction=.8, block=1_000_000):
    """Assign whole events to disjoint streams with a reproducible Bernoulli mask."""
    if (events.ndim != 2 or events.shape[1] != 2 or events.dtype != np.int32 or block < 1
            or not 0. < fraction < 1. or train.resolve() == test.resolve()):
        raise ValueError("Use two different output files and an interior split fraction.")
    rng = np.random.default_rng(seed)
    mask = np.empty(len(events), dtype=bool)
    for start in range(0, len(events), block):
        section = mask[start:start+block]
        section[:] = rng.random(len(section)) < fraction
    sizes = [int(mask.sum()), int((~mask).sum())]
    if min(sizes) == 0:
        raise ValueError("Both event splits need data.")
    paths = [train.with_suffix(".partial.npy"), test.with_suffix(".partial.npy")]
    files = [np.lib.format.open_memmap(p, mode="w+", dtype=np.int32, shape=(n, 2))
             for p, n in zip(paths, sizes)]
    indices = [0, 0]
    bins = len(pointing["energy"])-1
    plane = (len(pointing["phi"])-1)*12*int(pointing["nside"])**2
    hist = np.zeros((2, bins), dtype=np.int64)
    for start in range(0, len(events), block):
        part = events[start:start+block]
        train_rows = mask[start:start+block]
        for j, keep in enumerate((train_rows, ~train_rows)):
            selected = part[keep]
            files[j][indices[j]:indices[j]+len(selected)] = selected
            indices[j] += len(selected)
            time, cell = selected.T
            if ((time < 0).any() or (time >= len(pointing["livetime"])).any()
                    or (cell < 0).any() or (cell >= bins*plane).any()):
                raise ValueError("Invalid event index.")
            live = pointing["livetime"][time] > 0
            hist[j] += np.bincount(cell[live]//plane, minlength=bins)
    if indices != sizes:
        raise ValueError("The split lost events.")
    rows = []
    for j, destination in enumerate((train, test)):
        files[j].flush()
        paths[j].replace(destination)
        rows.append(dict(rows=sizes[j], retained=int(hist[j].sum()),
                         excluded=int(sizes[j]-hist[j].sum()), energy_counts=hist[j].tolist(),
                         fitted=int(hist[j, 3:].sum())))
    return dict(seed=seed, fraction=fraction, mask_sha256=hashlib.sha256(mask).hexdigest(),
                training=rows[0], testing=rows[1])


def prepare(initial, cache, output, seed):
    """Expose response files and the new training stream to the fitting commands."""
    cache.mkdir(exist_ok=True, parents=True)
    output.mkdir(exist_ok=True, parents=True)
    validation = cache.parent/(cache.name+"_heldout")
    validation.mkdir(exist_ok=True, parents=True)
    if cache.resolve() == initial.resolve() or (cache/"targets").exists():
        raise ValueError("Choose a fresh training folder.")
    link(initial/"rates", cache/"rates")
    events = np.load(initial/"events.npy", mmap_mode="r")
    point = dict(np.load(cache/"rates"/"pointing.npz"))
    record = split_events(events, point, cache/"events.npy", validation/"events.npy", seed)
    (output/"observation.json").write_text(json.dumps(record["training"], indent=2)+"\n")
    (output/"split.json").write_text(json.dumps(record, indent=2)+"\n")
    print(record, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["split", "score", "project", "covariance", "fit"])
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--initial", type=Path)
    parser.add_argument("--seed", type=int, default=2420)
    parser.add_argument("--targets", nargs="+", choices=EXTENDED, default=EXTENDED)
    parser.add_argument("--methods", nargs="+", choices=["frozen", "limited"], default=["frozen", "limited"])
    args = parser.parse_args()
    if args.stage == "split":
        if args.initial is None:
            parser.error("Pass --initial to specify the full mock event file and response folder.")
        prepare(args.initial, args.cache, args.output, args.seed)
    elif args.stage == "score":
        for name in args.targets:
            solve_one(args.cache, args.output, name)
    elif args.stage == "project":
        for name in args.targets:
            project_target(args.cache, args.output, name, EXTENDED)
    elif args.stage == "covariance":
        for method in args.methods:
            measure_covariance(args.cache, args.output, method, EXTENDED)
    else:
        rates = args.cache/"rates"
        unit = np.array([float(np.load(rates/f"{n}_path.npz")["flux"]) for n in EXTENDED])
        fraction = json.loads((args.output/"split.json").read_text())["fraction"]
        compare(args.output, unit, np.load(rates/"bands.npy").sum(axis=0),
                EXTENDED, sizes=(9,), fraction=fraction)


if __name__ == "__main__":
    main()
