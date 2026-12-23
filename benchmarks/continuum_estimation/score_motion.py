"""Evaluate a detector-frame continuum fit on paired DC4 simulations."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from motion_fit import background_planes, motion_score
from prepare_recovery import write_rows


def load_grouped(directory):
    """Open one field without materializing the three cubes."""
    name = directory.name
    metadata = dict(np.load(directory / "groups.npz"))
    files = ["background_counts", f"{name}_counts", f"{name}_model"]
    background, events, template = (np.load(directory / f"{f}.npy", mmap_mode="r") for f in files)
    shape = (len(metadata["seconds"]), len(metadata["energy"])-1, len(metadata["phi"])-1)
    if (background.shape != events.shape or events.shape != template.shape
            or background.shape[:3] != shape or not np.isfinite(metadata["flux"])
            or metadata["flux"] <= 0):
        raise ValueError("Mismatched grouped cubes or invalid flux.")
    return metadata, background, events, template


def levels(name):
    return (0., .03, 1.) if name == "Crab" else (0., 1.)


def score_original(directory, output, degree, first, options, weights=None, window=False):
    """Measure signed amplitudes, noise, and projections on the original maps."""
    name = directory.name
    info, reference, events, template = load_grouped(directory)
    output.mkdir(parents=True, exist_ok=True)
    if weights:
        weights.mkdir(parents=True, exist_ok=True)
    seconds = info["seconds"]
    rows = []
    for level in levels(name):
        data = reference if level == 0 else reference+events if level == 1 else reference+level*events
        start = perf_counter()
        result = motion_score(data, template, seconds, degree=degree, start=first, return_weights=True,
                              window=window)
        timing = perf_counter()-start
        scale, w = result["scale"], result["weights"]
        label = f"{name}_{level:g}"
        if weights:
            np.save(weights / f"{label}.npy", w.astype(np.float32))
        start = perf_counter()
        mapping = background_planes(data, template, seconds, scale, **options)
        estimated = np.zeros(template.shape[1:])
        bias = response = error = 0.
        for e, model in enumerate(mapping):
            estimated[e] = model.sum(axis=0)
            bias += np.sum(w[:, e] * reference[:, e])
            response += np.sum(w[:, e] * events[:, e])
            error += np.sum(w[:, e] * (model-reference[:, e]))
        map_seconds = perf_counter()-start
        np.testing.assert_allclose(scale, bias + level*response, atol=1.e-8)
        terms = result["terms"]
        np.savez(output / f"{label}.npz", terms=terms, energy=info["energy"], phi=info["phi"],
                 estimated=estimated, reference=reference.sum(axis=0), template=template.sum(axis=0))
        label_degree = ("-" if window else "+").join(map(str, np.atleast_1d(degree)))
        rows.append(dict(name=name, degree=label_degree, first_bin=first, nside=int(info["nside"]),
                         sectors=int(info["sectors"]), groups=len(seconds),
                         injected=level, scale=scale, noise=result["noise"],
                         flux=scale*float(info["flux"]), library_flux=float(info["flux"]),
                         bias=scale-level, null_component=bias, response=response,
                         background_projection=error, fit_s=timing, map_s=map_seconds,
                         map_degree=options["degree"], strength=options["strength"],
                         pseudocount=options["pseudocount"]))
        print(label, "amplitude", scale, "count noise", result["noise"], flush=True)
        del w, result, data
    write_rows(output / f"motion_{name}.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", type=Path, help="Save detector weights for response folding")
    parser.add_argument("--degree", type=int, nargs="+", default=[6, 8])
    parser.add_argument("--window", action="store_true")
    parser.add_argument("--first", type=int, default=3)
    parser.add_argument("--map-degree", type=int, default=6)
    parser.add_argument("--strength", type=float, default=300.)
    parser.add_argument("--pseudocount", type=float, default=.5)
    args = parser.parse_args()
    options = dict(degree=args.map_degree, strength=args.strength, pseudocount=args.pseudocount)
    score_original(args.directory, args.output, args.degree, args.first, options, args.weights, args.window)


if __name__ == "__main__":
    main()
