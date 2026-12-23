"""Compare simultaneous spectral bins, a free index and a fixed Band shape."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.integrate import quad
from astromodels import load_model

from compare_recovery import fit_fill
from compare_spiking import predict_band_shift
from energy_fit import fit_bins
from joint_recovery import fit_joint, power_law
from prepare_recovery import write_rows


def bin_fluxes(directory, edges):
    """Integrate only the part of each true-energy bin inside 300–1,000 keV."""
    model = json.loads((directory / "inputs.json").read_text())["inputs"]["spectral_model"]["path"]
    shape = load_model(model)["source"].spectrum.main.shape
    pieces = []
    for low, high in zip(edges[:-1], edges[1:]):
        lo, hi = max(low, 300.), min(high, 1000.)
        pieces.append(quad(lambda e: float(shape(e)), lo, hi)[0] if hi > lo else 0.)
    return np.array(pieces)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("energy", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rank", type=int, default=12)
    args = parser.parse_args()
    d = np.load(args.directory / "data.npz")
    truth = np.load(args.directory / "reference.npy")
    n, band, mask, flux = d["counts"], d["band"], d["mask"], float(d["flux"])
    parts = np.load(args.energy / "components.npz")
    components = parts["components"]
    np.testing.assert_allclose(components.sum(0), band, atol=1e-12, rtol=1e-10)
    fold = power_law(d["response"], d["edges"], flux)
    reference = fit_fill(n, truth, mask, d["response"], d["edges"], {"band": (band, flux)})
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, template, spectrum in (("band", band, None), ("all_power_law", fold(2.2)[0], fold),
                                     ("true_energy", components, None)):
        start = perf_counter()
        fit = fit_joint(n, template, args.rank, spectrum=spectrum)
        seconds = perf_counter()-start
        background = fit["background"]
        control = reference["band" if name == "true_energy" else name]
        if name == "band":
            np.save(args.output / f"joint{args.rank}.npy", background)
        if name == "true_energy":
            pieces = bin_fluxes(args.directory, parts["edges"])
            np.testing.assert_allclose(pieces.sum(), flux, rtol=1e-6)
            band_scale = control["flux"] / flux
            norm = (n.sum() - band_scale * band.sum()) / truth.sum()
            known = fit_bins(n, components, truth, band_scale, norm)
            bins = []
            for i, scale in enumerate(fit["scale"]):
                low, high = parts["edges"][i:i+2]
                # Retain the tutorial shape only within each independently fitted bin.
                piece = pieces[i]
                bins.append(dict(low_keV=low, high_keV=high, amplitude=scale,
                                 reference_amplitude=known["scales"][i],
                                 reference_flux=known["scales"][i]*piece,
                                 photons=scale*parts["flux"][i], flux_300_1000=scale*piece))
            recovered = sum(b["flux_300_1000"] for b in bins)
            control = {"flux": sum(b["reference_flux"] for b in bins)}
            write_rows(args.output / f"bins{args.rank}.csv", bins)
        else:
            recovered = fit["scale"] * flux
        predicted = None
        if name == "band":
            scale = control["flux"] / flux
            norm = (n.sum() - scale*band.sum()) / truth.sum()
            predicted = predict_band_shift(truth, background, band, scale, norm)
        rows.append(dict(rank=args.rank, model=name, flux=recovered, reference=control["flux"],
                         shift=recovered/control["flux"]-1, predicted_band_shift=predicted,
                         index=fit["index"], index_shift=None if spectrum is None else fit["index"]-control["index"],
                         masked_bias=background[mask].sum()/truth[mask].sum()-1, seconds=seconds))
        print(rows[-1], flush=True)
        write_rows(args.output / f"joint{args.rank}.csv", rows)


if __name__ == "__main__":
    main()
