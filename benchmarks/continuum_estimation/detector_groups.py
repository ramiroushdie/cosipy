"""Group DC4 events and source exposure by detector pointing and Earth azimuth."""

import argparse
from pathlib import Path

import healpy as hp
import numpy as np


def grouping(pointing, path, nside, sectors):
    """Return one row per occupied (Earth azimuth, apparent direction) pair."""
    if not hp.isnsideok(nside, nest=True) or sectors < 1:
        raise ValueError("Use a power-of-two nside and a positive sector count.")
    live = pointing["livetime"]
    visible = path["visible"]
    if (not np.isfinite(live).all() or not np.isfinite(visible).all()
            or (live < 0).any() or (visible < 0).any() or (visible > live).any()):
        raise ValueError("Invalid live time or visibility.")
    x, y = pointing["zenith"][:, :2].T
    angle = np.arctan2(y, x) / (2 * np.pi) % 1.
    sector = np.floor(sectors * angle).astype(int) % sectors
    incident = hp.ang2pix(nside, path["theta"], path["phi"], nest=True)
    # Occulted intervals inform the background irrespective of source direction.
    base = hp.nside2npix(nside) + 1
    combined = sector * base + np.where(visible > 0, incident + 1, 0)
    active = live > 0
    if not active.any():
        raise ValueError("No active intervals.")
    ids, inverse = np.unique(combined[active], return_inverse=True)
    keys = np.column_stack([ids // base, ids % base - 1])
    groups = np.full(len(live), -1, dtype=np.int32)
    groups[active] = inverse.ravel()
    seconds = np.bincount(groups[active], live[active])
    return groups, keys, seconds


def grouped_exposure(groups, path, npix):
    """Accumulate each incident-pixel interpolation weight within its row."""
    pixels, exposure = path["pixels"], path["exposure"]
    if (pixels.shape != exposure.shape or pixels.ndim != 2 or pixels.shape[1] != len(groups)
            or (pixels < 0).any() or (pixels >= npix).any() or (exposure < 0).any()):
        raise ValueError("Invalid incident-pixel weights.")
    np.testing.assert_allclose(exposure.sum(axis=0), path["visible"], atol=1e-8)
    active = groups >= 0
    index = groups[active][None, :] * npix + pixels[:, active]
    size = (int(groups.max()) + 1) * npix
    weights = np.bincount(index.ravel(), exposure[:, active].ravel(), minlength=size)
    np.testing.assert_allclose(weights.sum(), exposure.sum())
    return weights.reshape(-1, npix)


def group_counts(events, groups, shape, chunk_size=2_000_000):
    """Index only live events and report the number excluded from the fit."""
    cells = int(np.prod(shape))
    rows = int(groups.max()) + 1
    if cells * rows >= 2**31 or len(events) >= 2**31:
        raise ValueError("Grouped cube exceeds 32-bit indices.")
    if (events.ndim != 2 or events.shape[1] != 2 or groups.min() < -1
            or not np.issubdtype(events.dtype, np.integer)):
        raise ValueError("Invalid cached event or group layout.")
    # Reserve the first row for inactive events so they never index the last row.
    if chunk_size < 1:
        raise ValueError("Chunk size must be positive.")
    indices = np.empty(len(events), dtype=np.intp)
    for start in range(0, len(events), chunk_size):
        time, cell = events[start:start+chunk_size].T
        if (time < 0).any() or (time >= len(groups)).any() or (cell < 0).any() or (cell >= cells).any():
            raise ValueError("Cached event outside the grid.")
        row = groups[time].astype(np.intp) + 1
        indices[start:start+len(time)] = row * cells + cell
    packed = np.bincount(indices, minlength=(rows+1)*cells)
    result = packed[cells:].astype(np.int32).reshape((rows, *shape))
    return result, int(packed[:cells].sum())


def fold_groups(groups, path, rates):
    """Fold each source through the same rows as the measured events."""
    exposure = grouped_exposure(groups, path, len(rates))
    folded = exposure.astype(np.float32) @ rates.reshape(len(rates), -1)
    return folded.reshape((len(exposure), *rates.shape[1:]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("name")
    parser.add_argument("--nside", type=int, default=2)
    parser.add_argument("--sectors", type=int, default=8)
    parser.add_argument("--background", default="Total_DC4_BG")
    parser.add_argument("--extra", nargs="*", default=[])
    args = parser.parse_args()
    out = args.output / args.name
    out.mkdir(parents=True, exist_ok=True)
    local = args.cache / "local"
    rates_dir = args.cache / "rates"
    pointing = np.load(rates_dir / "pointing.npz")
    axes = np.load(local / "axes.npz")
    for key in ("energy", "phi", "nside"):
        np.testing.assert_allclose(axes[key], pointing[key], rtol=0., atol=1e-8)
    np.testing.assert_array_equal(axes["times"], pointing["time"])
    shape = (len(axes["energy"])-1, len(axes["phi"])-1, hp.nside2npix(int(axes["nside"])))
    path = np.load(rates_dir / f"{args.name}_path.npz")
    groups, keys, live = grouping(pointing, path, args.nside, args.sectors)
    print(args.name, len(live), "groups", live.sum(), "seconds", flush=True)
    for name in (args.name, *args.extra, args.background):
        tag = "background" if name == args.background else name
        matches = list(local.glob(f"{name}_*.npy"))
        if len(matches) != 1:
            raise ValueError(f"Expected one event list for {name}.")
        events = np.load(matches[0], mmap_mode="r")
        counts, excluded = group_counts(events, groups, shape)
        print(name, int(counts.sum()), "retained", excluded, "outside live time", flush=True)
        np.save(out / f"{tag}_counts.npy", counts)
        del counts, events
        if tag != "background":
            other = np.load(rates_dir / f"{name}_path.npz")
            rates = np.load(rates_dir / f"{name}.npy", mmap_mode="r")
            if rates.shape[1:] != shape:
                raise ValueError("Detector rate grid differs from the event grid.")
            folded = fold_groups(groups, other, rates)
            print(name, "predicted", folded.sum(dtype=float), flush=True)
            np.save(out / f"{tag}_model.npy", folded)
            del rates, folded
    np.savez(out / "groups.npz", keys=keys, seconds=live, groups=groups, flux=path["flux"],
             energy=axes["energy"], phi=axes["phi"], nside=args.nside, sectors=args.sectors)


if __name__ == "__main__":
    main()
