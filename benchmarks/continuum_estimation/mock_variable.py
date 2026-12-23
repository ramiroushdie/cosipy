"""Test a bright time-dependent contaminant after the nine-template DC4 fit."""

import argparse
import json
from pathlib import Path

import numpy as np

from mock_covariance import measure_covariance
from mock_cygnus import EXTENDED, extend_target, prepare
from mock_fit import compare
from mock_inputs import link
from prepare_recovery import write_rows
from split_continuum_states import read_curve, restricted_path


VARIABLE = "MAXIJ1820"
ALL = (*EXTENDED, VARIABLE)


def apply_state(raw, cache, output, curve):
    """Apply the library light curve using complete constant-state intervals."""
    output.mkdir(exist_ok=True, parents=True)
    rates = cache/"rates"
    rates.mkdir(exist_ok=True, parents=True)
    link(raw/"pointing.npz", rates/"pointing.npz")
    link(raw/f"{VARIABLE}.npy", rates/f"{VARIABLE}.npy")
    point = np.load(raw/"pointing.npz")
    path = dict(np.load(raw/f"{VARIABLE}_path.npz"))
    active = read_curve(curve, point["time"])
    use = active[:-1] & active[1:]
    transition = active[:-1] != active[1:]
    if not use.any() or np.count_nonzero(transition) != 1:
        raise ValueError("Expected one active period with a single state change.")
    limited = restricted_path(path, use)
    np.savez(rates/f"{VARIABLE}_path.npz", **limited)
    row = dict(name=VARIABLE, intervals=use.sum(), seconds=point["livetime"][use].sum(),
               visible=limited["visible"].sum(), transition=point["livetime"][transition].sum(),
               unit=float(path["flux"]))
    write_rows(output/"window.csv", [row])
    print(row, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "project", "covariance", "fit"])
    parser.add_argument("initial", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--curve", type=Path)
    parser.add_argument("--targets", choices=ALL, nargs="+", default=ALL)
    parser.add_argument("--methods", choices=["frozen", "limited"], nargs="+",
                        default=["frozen", "limited"])
    args = parser.parse_args()
    if args.stage == "prepare":
        if args.raw is None or args.curve is None:
            parser.error("Pass the raw response folder and light curve.")
        apply_state(args.raw, args.cache, args.output, args.curve)
        prepare(args.initial, args.results, args.cache, args.output, EXTENDED, VARIABLE)
    elif args.stage == "project":
        for name in args.targets:
            extend_target(args.results, args.cache, args.output, name, EXTENDED, VARIABLE)
    elif args.stage == "covariance":
        for method in args.methods:
            measure_covariance(args.cache, args.output, method, ALL)
            prior = np.load(args.results/f"{method}_cov.npz")
            check = np.load(args.output/f"{method}_cov.npz")
            np.testing.assert_allclose(check["scores"][:, :-1], prior["scores"], atol=1.e-12)
            np.testing.assert_allclose(check["covariance"][:, :-1, :-1], prior["covariance"], atol=1.e-12)
    else:
        rates = args.cache/"rates"
        unit = np.array([float(np.load(rates/f"{n}_path.npz")["flux"]) for n in ALL])
        split = args.results/"split.json"
        fraction = json.loads(split.read_text())["fraction"] if split.exists() else 1.
        compare(args.output, unit, np.load(rates/"bands.npy").sum(axis=0),
                ALL, sizes=(len(ALL),), fraction=fraction)


if __name__ == "__main__":
    main()
