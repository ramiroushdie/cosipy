"""Build count maps in the Crab pointing frame from nonnegative physical responses."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from detector_groups import fold_groups, group_counts
from mock_bands import BANDS
from mock_cygnus import EXTENDED
from mock_project import METHODS
from mock_variable import VARIABLE
from pool_detector import build_margins, pooled_planes
from prepare_recovery import write_rows


BAND_KEYS = ("Crab_below", "Crab", "Crab_above")
KEYS = (*BAND_KEYS, *EXTENDED[1:])


def prepare_basis(cache, output):
    """Cache one physical folded template per amplitude, without source labels."""
    target = cache/"targets"/"Crab"
    point = dict(np.load(target/"pointing.npz"))
    rates = cache/"rates"
    info = np.load(rates/"pointing.npz")
    observation = json.loads((output/"observation.json").read_text())
    maps = cache/"maps"
    maps.mkdir(exist_ok=True)
    np.savez(maps/"axes.npz", **point, nside=8, energy=info["energy"], phi=info["phi"])
    shape = np.load(rates/"Crab.npy", mmap_mode="r").shape[1:]
    events = np.load(cache/"events.npy", mmap_mode="r")
    counts, excluded = group_counts(events, point["groups"], shape)
    np.testing.assert_array_equal(counts.sum(axis=(0, 2, 3)), observation["energy_counts"])
    if excluded != observation["excluded"]:
        raise ValueError("Unexpected number of inactive events.")
    np.save(maps/"counts.npy", counts)
    del events, counts
    rows = []
    for key, filename in zip(KEYS, (*BANDS, *EXTENDED[1:])):
        start = perf_counter()
        source = "Crab" if key in BAND_KEYS else key
        path = dict(np.load(rates/f"{source}_path.npz"))
        response = np.load(rates/f"{filename}.npy", mmap_mode="r")
        template = fold_groups(point["groups"], path, response)
        if not np.isfinite(template).all() or np.min(template) < 0:
            raise ValueError("Nonphysical response in a map template.")
        np.save(maps/f"{key}.npy", template)
        rows.append(dict(name=key, expected=template.sum(dtype=float),
                         selected=template[:, 3:].sum(dtype=float), seconds=perf_counter()-start))
        print(rows[-1], flush=True)
        del template, response
    write_rows(output/"templates.csv", rows)


def combine_templates(templates, coefficients):
    """Use only the nonnegative joint solution to predict physical event counts."""
    if (len(templates) == 0 or len(coefficients) != len(templates)
            or not np.isfinite(coefficients).all() or np.any(np.asarray(coefficients) < 0)):
        raise ValueError("Need one nonnegative physical scale per template.")
    source = np.zeros(templates[0].shape, dtype=np.float64)
    for template, scale in zip(templates, coefficients):
        if template.shape != source.shape or not np.isfinite(template).all() or template.min() < 0.:
            raise ValueError("Mismatched or negative source templates.")
        for e in range(source.shape[1]):
            source[:, e] += template[:, e].astype(float)*scale
    return source


def write_map(file, shape, margins):
    """Verify predicted plane totals after writing a single-precision cube."""
    partial = file.with_suffix(".partial.npy")
    cube = np.lib.format.open_memmap(partial, mode="w+", shape=shape, dtype=np.float32)
    for e, block in enumerate(pooled_planes(margins)):
        if not np.isfinite(block).all() or block.min() < 0.:
            raise ValueError("Invalid predicted background.")
        cube[:, e] = block
    cube.flush()
    del cube
    back = np.load(partial, mmap_mode="r")
    totals = back.sum(axis=(0, 3), dtype=float)
    np.testing.assert_allclose(totals, margins["totals"], rtol=2.e-6, atol=1.e-6)
    partial.replace(file)
    return totals


def estimate(cache, output, method, variable=False):
    """Predict the residual after the joint three-band source fit."""
    maps = cache/"maps"
    counts = np.load(maps/"counts.npy", mmap_mode="r")
    info = dict(np.load(maps/"axes.npz"))
    keys = (*KEYS, VARIABLE) if variable else KEYS
    count = len(keys)-2
    solution = np.load(output/"fits"/f"{method}_{count}_free.npz")
    np.testing.assert_array_equal(solution["names"], keys)
    if float(solution.get("fraction", 1.)) != 1.:
        raise ValueError("Use a full-exposure fit when writing full observation maps.")
    templates = [np.load(maps/f"{key}.npy", mmap_mode="r") for key in keys]
    prefix = "variable_" if variable else ""
    source = combine_templates(templates, solution["positive"])
    del templates
    np.save(maps/f"{prefix}{method}_source.npy", source.astype(np.float32))
    observed = counts.sum(axis=(0, 3), dtype=float)
    modeled = source.sum(axis=(0, 3))
    rows = []
    for variant in ("pooled", "both"):
        start = perf_counter()
        margins = build_margins(counts, source, info, 1., variant)
        stem = f"{prefix}{method}_{variant}"
        totals = write_map(maps/f"{stem}.npy", counts.shape, margins)
        np.savez(output/f"{stem}_margins.npz", **margins)
        summary = dict(method=method, variant=variant, observed=observed.sum(),
                       source=modeled.sum(), background=totals.sum(),
                       clipped=int((observed < modeled).sum()),
                       excess=(modeled-observed).clip(min=0.).sum(), seconds=perf_counter()-start)
        np.testing.assert_allclose(summary["background"]+summary["source"],
                                   summary["observed"]+summary["excess"], rtol=2.e-6)
        print(summary, flush=True)
        rows.append(summary)
    write_rows(output/f"{method}_maps.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stage", choices=("prepare", *METHODS), required=True)
    parser.add_argument("--variable", action="store_true")
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare_basis(args.cache, args.output)
    else:
        estimate(args.cache, args.output, args.stage, args.variable)


if __name__ == "__main__":
    main()
