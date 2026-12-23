"""Measure spurious continuum flux across a fixed grid of DC4 sky positions."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import astropy.units as u
from astropy.coordinates import SkyCoord
import numpy as np
from cosipy.response import FullDetectorResponse
from cosipy.spacecraftfile import SpacecraftHistory

from detector_groups import fold_groups, group_counts, grouping
from motion_fit import motion_score
from prepare_local_response import path_weights
from prepare_recovery import write_rows


def positions(validation=False):
    """Offset the twelve longitudes from the Galactic center by half a step."""
    if validation:
        return [(lon, lat) for lon in range(0, 360, 30) for lat in (-30, 0, 30)]
    return [(lon, lat) for lon in range(15, 360, 30) for lat in (-45, 0, 45)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recovery", type=Path)
    parser.add_argument("detector", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--degrees", nargs="+", type=int, default=[0, 2, 4, 6])
    parser.add_argument("--nside", type=int, default=2)
    parser.add_argument("--sectors", type=int, default=8)
    parser.add_argument("--validation", action="store_true")
    parser.add_argument("--window", action="store_true")
    parser.add_argument("--combined", action="store_true",
                        help="Average the specified degrees and start at measured bin 3.")
    args = parser.parse_args()
    if args.window:
        args.combined = True
    if not 0 <= args.first < args.step:
        parser.error("Expected 0 <= first < step.")
    args.output.mkdir(parents=True, exist_ok=True)
    inputs = json.loads((args.recovery / "inputs.json").read_text())["inputs"]
    history = SpacecraftHistory.open(inputs["orientation"]["path"])
    detector = FullDetectorResponse.open(str(args.detector))
    point = np.load(args.cache / "rates" / "pointing.npz")
    unit = float(np.load(args.cache / "rates" / "Crab_path.npz")["flux"])
    rates = np.load(args.cache / "rates" / "Crab.npy", mmap_mode="r")
    events, = (args.cache / "local").glob("Total_DC4_BG_*.npy")
    indices = np.load(events, mmap_mode="r")
    for lon, lat in positions(args.validation)[args.first::args.step]:
        start = perf_counter()
        coord = SkyCoord(lon, lat, unit=u.deg, frame="galactic")
        path = path_weights(history, detector, coord)
        groups, keys, seconds = grouping(point, path, nside=args.nside, sectors=args.sectors)
        counts, excluded = group_counts(indices, groups, rates.shape[1:])
        template = fold_groups(groups, path, rates)
        elapsed = perf_counter() - start
        rows = []
        for degree in ([args.degrees] if args.combined else args.degrees):
            begin = perf_counter()
            fit = motion_score(counts, template, seconds, degree=degree,
                               start=3 if args.combined else 0, window=args.window)
            duration = perf_counter() - begin
            for low in ((3,) if args.combined else (0, 3)):
                score, info, var = fit["terms"][low:].sum(axis=(0, 1))
                label = ("-" if args.window else "+").join(map(str, np.atleast_1d(degree)))
                rows.append(dict(longitude=lon, latitude=lat, degree=label, first_bin=low,
                                 nside=args.nside, sectors=args.sectors,
                                 low_keV=point["energy"][low], scale=score/info, flux=unit*score/info,
                                 noise=np.sqrt(var)/info, standardized=score/np.sqrt(var),
                                 rows=len(keys), excluded=excluded, visible=path["visible"].sum(),
                                 preparation_s=elapsed, fit_s=duration))
        write_rows(args.output / f"control_{lon}_{lat}.csv", rows)
        print(lon, lat, "seconds", perf_counter()-start, flush=True)
        del counts, template
    detector.close()


if __name__ == "__main__":
    main()
