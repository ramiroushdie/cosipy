"""Freeze the COSIPY inputs and folded response for paired DC3 recovery runs."""

import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter

import astropy.units as u
import numpy as np
from cosipy.background_estimation import ContinuumEstimationInterp
from cosipy.response import PointSourceResponse

from compare_tutorial_fits import fold_band
from crab_benchmark import INPUT_DIR, RESULTS_DIR, verified_inputs


def write_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR / "recovery")
    parser.add_argument("--detector-response", type=Path, required=True)
    parser.add_argument("--orientation", type=Path, required=True)
    parser.add_argument("--spectral-model", type=Path, required=True)
    args = parser.parse_args()
    start = perf_counter()
    paths, inputs = verified_inputs(args.input_dir)
    for name in ("detector_response", "orientation", "spectral_model"):
        path = getattr(args, name)
        with path.open("rb") as stream:
            inputs[name] = dict(path=str(path.resolve()), md5=hashlib.file_digest(stream, "md5").hexdigest())
    method = ContinuumEstimationInterp()
    histogram, observed = method.load_projected_data(paths["combined"])
    if histogram.axes["PsiChi"].scheme != "RING":
        raise ValueError("This DC3 benchmark expects RING ordering.")
    _, psr = method.load_projected_psr(paths["psr"])
    with np.errstate(invalid="ignore"):
        mask = method.mask_from_cumdist_vectorized(psr, 0.6) == 0
    response = PointSourceResponse.open(paths["psr"])
    response = response.project(["Ei", "Em", "Phi", "PsiChi"]).to_dense(copy=False)
    edges = response.axes["Ei"].edges.to_value(u.keV)
    matrix = response.contents.to_value(u.cm**2 * u.s)
    folded, flux, _, _ = fold_band(histogram, args.detector_response, args.orientation, args.spectral_model)
    if folded.shape != observed.shape:
        raise ValueError("Folded Band response and observed cube differ in shape.")
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    np.savez(output / "data.npz", counts=observed, mask=mask, band=folded, flux=flux,
             response=matrix, edges=edges)

    _, background = method.load_projected_model(paths["background"])
    _, crab = method.load_projected_data(paths["crab"])
    if not np.array_equal(observed, background + crab):
        raise ValueError("Expected combined counts to equal background plus Crab.")
    np.save(output / "reference.npy", background)
    rows = []
    for energy, hidden in enumerate(mask):
        rows.append(dict(Em_bin=energy, masked_cells=int(hidden.sum()),
                         response_fraction=psr[energy][hidden].sum() / psr[energy].sum(),
                         crab_fraction=crab[energy][hidden].sum() / crab[energy].sum()))
    write_rows(output / "containment.csv", rows)
    metadata = dict(inputs=inputs, shape=observed.shape, band_flux=float(flux),
                    host=platform.node(), preparation_s=perf_counter() - start)
    (output / "inputs.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
