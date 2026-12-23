"""Score a saved detector background against the simulation after the fit has finished."""

import argparse
import json
from pathlib import Path

import numpy as np

from prepare_recovery import write_rows
from score_motion import load_grouped


def residual_table(model, reference, source, template, weight, edges):
    """Express background errors in counts and in units of the fitted source."""
    if (model.ndim != 4 or any(a.shape != model.shape for a in (reference, source, template, weight))
            or len(edges) != model.shape[1]+1 or not np.all(np.diff(edges) > 0)):
        raise ValueError("Detector cubes must agree with the energy edges.")
    rows = []
    for e, (lower, upper) in enumerate(zip(edges, edges[1:])):
        fit, b, events, target, w = (np.asarray(a[:, e], dtype=float)
                                    for a in (model, reference, source, template, weight))
        if (fit < 0).any() or not np.isfinite(fit).all():
            raise ValueError("A saved rate must be finite and nonnegative.")
        error = fit-b

        def project(a):
            return float(np.einsum("gpi,gpi->", w, a))

        rows.append(dict(bin=e, lower_keV=lower, upper_keV=upper, background=b.sum(),
                         estimate=fit.sum(), difference=error.sum(), events=events.sum(),
                         predicted=target.sum(), background_projection=project(error),
                         null_term=project(b), source_term=project(events),
                         template_term=project(target),
                         residual_term=project(events-error)))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("estimate", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    info, background, events, model = load_grouped(args.directory)
    saved = np.load(args.estimate/"background.npy", mmap_mode="r")
    fit = json.loads((args.estimate/"fit.json").read_text())
    weight = np.load(args.weights, mmap_mode="r")
    table = residual_table(saved, background, events, model, weight, info["energy"])
    np.testing.assert_allclose(sum(row["template_term"] for row in table), 1., atol=1.e-6)
    scale = sum(row["null_term"] + row["source_term"] for row in table)
    np.testing.assert_allclose(scale, fit["signed_scale"], atol=1.e-6)
    np.testing.assert_allclose(sum(row["estimate"] for row in table), fit["background_counts"])
    args.output.mkdir(parents=True, exist_ok=True)
    write_rows(args.output / f"{args.directory.name}_residuals.csv", table)
    for key in ("difference", "background_projection", "source_term", "residual_term"):
        print(key, sum(row[key] for row in table))


if __name__ == "__main__":
    main()
