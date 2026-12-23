"""Test the incident-angle correction on an interlaced grid with no injected sources."""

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
from harmonic_pointing import harmonic_exposure, projected_terms
from motion_field import event_file
from motion_fit import motion_score
from prepare_local_response import path_weights
from prepare_recovery import write_rows


def test_grid():
    """Twelve longitudes between the previous two grids, at three latitudes."""
    return [(7.5+i*30, lat) for i in range(12) for lat in (-20, 0, 20)]


def score_position(counts, template, seconds, exposure, rates, unit):
    """Separate the change in detector weights from the change in normalization."""
    baseline = motion_score(counts, template, seconds, degree=(6, 8), start=3)
    limited = motion_score(counts, template, seconds, degree=(6, 12), start=3,
                           window=True, return_weights=True)
    norm = projected_terms(limited["weights"], exposure, rates).sum()
    if not np.isfinite(norm) or norm <= 1.e-6:
        raise ValueError("No positive response in the retained modes.")
    for name, fit, conversion in (("frozen", baseline, 1.), ("limited", limited, 1.),
                                  ("pointing", limited, norm)):
        scale = fit["scale"]/conversion
        sigma = fit["noise"]/conversion
        yield dict(method=name, scale=scale, noise=sigma, normalization=conversion,
                   flux=scale*unit, standardized=scale/sigma)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recovery", type=Path)
    parser.add_argument("detector", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--step", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.first < args.step:
        parser.error("Expected 0 <= first < step.")
    args.output.mkdir(parents=True, exist_ok=True)
    inputs = json.loads((args.recovery/"inputs.json").read_text())["inputs"]
    history = SpacecraftHistory.open(inputs["orientation"]["path"])
    detector = FullDetectorResponse.open(str(args.detector))
    cache = args.cache/"rates"
    pointing = np.load(cache/"pointing.npz")
    unit = float(np.load(cache/"Crab_path.npz")["flux"])
    rates = np.load(cache/"Crab.npy", mmap_mode="r")
    indices = event_file(args.cache, "Total_DC4_BG")
    for lon, lat in test_grid()[args.first::args.step]:
        start = perf_counter()
        coord = SkyCoord(lon, lat, unit=u.deg, frame="galactic")
        path = path_weights(history, detector, coord)
        groups, keys, seconds = grouping(pointing, path, nside=8, sectors=1)
        counts, excluded = group_counts(indices, groups, rates.shape[1:])
        template = fold_groups(groups, path, rates)
        exposure = harmonic_exposure(groups, path, len(rates), 12)
        prep = perf_counter() - start
        values = list(score_position(counts, template, seconds, exposure, rates, unit))
        elapsed = perf_counter()-start
        rows = [dict(longitude=lon, latitude=lat, **value, rows=len(keys), excluded=excluded,
                     preparation_s=prep, field_seconds=elapsed) for value in values]
        write_rows(args.output/f"point_{lon}_{lat}.csv", rows)
        print(lon, lat, "seconds", elapsed, flush=True)
        del counts, template
    detector.close()


if __name__ == "__main__":
    main()
