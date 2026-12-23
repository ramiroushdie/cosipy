"""Run the same sky fits on all five simulated source lists combined once."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from joint_recovery import fit_joint
from prepare_recovery import write_rows
from sky_transfer import load_field


def combined_field(inputs):
    """Check the shared background, then add only the events from each source."""
    background, source, template, flux = next(inputs)
    combined = background + source
    templates, fluxes = [template], [flux]
    for other, counts, model, unit in inputs:
        np.testing.assert_array_equal(other, background)
        if counts.shape != combined.shape or model.shape != combined.shape:
            raise ValueError("All sources must share the same grid.")
        combined += counts
        templates.append(model)
        fluxes.append(unit)
    return combined, np.stack(templates), fluxes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("sources", type=Path, nargs="+")
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--degree", type=int, choices=[0, 1], default=0)
    args = parser.parse_args()
    if len(set(path.stem for path in args.sources)) != len(args.sources) or len(args.sources) < 2:
        parser.error("Provide at least two distinct sources.")
    inputs = (load_field(path, args.root / "live", args.root / "folds") for path in args.sources)
    data, templates, fluxes = combined_field(inputs)
    if not 0 <= args.first < len(data):
        parser.error("Invalid starting energy.")
    start = perf_counter()
    fit = fit_joint(data[args.first:], templates[:, args.first:], rank=8,
                    sky_degree=args.degree, maxiter=6000)
    seconds = perf_counter() - start
    rows = [dict(name=path.stem, degree=args.degree, first_bin=args.first, unit=unit,
                 joint=scale, flux=unit*scale, events=int(data.sum()), used=int(data[args.first:].sum()),
                 field_seconds=seconds, iterations=fit["iterations"])
            for path, unit, scale in zip(args.sources, fluxes, fit["scale"])]
    args.output.mkdir(exist_ok=True, parents=True)
    write_rows(args.output / f"sky_field_{args.first}_{args.degree}.csv", rows)
    print(args.first, args.degree, fit["scale"], seconds)


if __name__ == "__main__":
    main()
