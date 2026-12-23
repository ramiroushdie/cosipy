"""Estimate a continuum background from a combined detector cube and a folded source."""

import argparse
import json
from pathlib import Path

import numpy as np

from motion_fit import motion_score
from pool_detector import VARIANTS, build_margins, pooled_planes


def estimate_background(counts, source, seconds, *, first, degree=(6, 8), output=None,
                        variant="pooled", keys=None, nside=None):
    """Fit a fixed-shape source and return the background in the input coordinates.

    Counts and source expectation have axes (pointing group, measured energy,
    scatter angle, local RING pixel). The source normalization is relative to
    the supplied template. Use first=3 for the sampled 19-bin DC4 response.
    The map covers all energies, including those excluded from the score.
    Graph variants require [sector, NESTED pointing pixel] keys and the
    pointing NSIDE. Changing the map leaves the signed source fit fixed.
    """
    if output is not None:
        if (output.shape != counts.shape or not np.issubdtype(output.dtype, np.floating)
                or not output.flags.writeable or np.may_share_memory(output, counts)
                or np.may_share_memory(output, source)):
            raise ValueError("Output needs separate writable floating storage with the same shape.")
    fit = motion_score(counts, source, seconds, degree=degree, start=first)
    info = dict(seconds=seconds)
    if keys is not None and nside is not None:
        info.update(keys=keys, nside=nside)
    margins = build_margins(counts, source, info, fit["scale"], variant)
    if output is None:
        output = np.empty(counts.shape, dtype=np.float32)
    for index, plane in enumerate(pooled_planes(margins, degree=2, strength=30000.)):
        output[:, index] = plane
    np.testing.assert_allclose(output.sum(axis=(0, 3), dtype=float), margins["totals"],
                               rtol=2.e-6, atol=1.e-6)
    return dict(background=output, scale=fit["scale"], noise=fit["noise"],
                scores=fit["terms"], pointing_weights=margins["row_weights"],
                direction_weights=margins["col_weights"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("counts", type=Path, help="Combined observed counts, .npy")
    parser.add_argument("source", type=Path, help="Expected counts at unit amplitude, .npy")
    parser.add_argument("metadata", type=Path, help="Group seconds, energy and Phi edges, .npz")
    parser.add_argument("output", type=Path, help="New directory for the estimate and fit summary")
    parser.add_argument("--first", type=int, required=True, help="First measured energy bin, zero-based")
    parser.add_argument("--variant", choices=VARIANTS, default="pooled")
    args = parser.parse_args()
    counts = np.load(args.counts, mmap_mode="r")
    template = np.load(args.source, mmap_mode="r")
    info = np.load(args.metadata)
    seconds, energy, phi = (info[x] for x in ("seconds", "energy", "phi"))
    if (counts.ndim != 4 or counts.shape != template.shape
            or counts.shape[:3] != (len(seconds), len(energy)-1, len(phi)-1)
            or not 0 <= args.first < len(energy)-1
            or not np.all(np.diff(energy) > 0) or not np.all(np.diff(phi) > 0)):
        parser.error("Check pointing groups, energy and scatter-angle edges against the two cubes.")
    if not np.issubdtype(counts.dtype, np.number) or not np.issubdtype(template.dtype, np.number):
        parser.error("Expected numeric count cubes.")
    if args.variant in ("graph", "both") and not {"keys", "nside"}.issubset(info.files):
        parser.error("Include keys and nside from detector_groups.py to use graph smoothing.")
    args.output.mkdir(parents=True, exist_ok=False)
    partial = args.output / "background.partial.npy"
    output = np.lib.format.open_memmap(partial, mode="w+", shape=counts.shape, dtype=np.float32)
    fit = estimate_background(counts, template, seconds, first=args.first, output=output,
                              variant=args.variant, keys=info.get("keys"), nside=info.get("nside"))
    output.flush()
    np.savez(args.output/"diagnostics.npz", scores=fit["scores"], seconds=seconds, energy=energy,
             phi=phi, pointing_weights=fit["pointing_weights"], direction_weights=fit["direction_weights"])
    summary = dict(shape=list(counts.shape), variant=args.variant, first_bin=args.first,
                   energy_min_keV=float(energy[args.first]),
                   signed_scale=float(fit["scale"]), subtracted_scale=max(0., float(fit["scale"])),
                   counting_noise=float(fit["noise"]), observed_counts=float(counts.sum(dtype=float)),
                   background_counts=float(output.sum(dtype=float)))
    if "flux" in info:
        summary["flux_300_1000_keV"] = float(info["flux"] * fit["scale"])
    partial.replace(args.output/"background.npy")
    (args.output/"fit.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
