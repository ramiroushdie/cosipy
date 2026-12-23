"""Integrate and locate fixed DC4 continuum sources from the COSI source library."""

from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid


def power_integral(low, high, index):
    """Integrate (E/low)**(-index) between two positive edges, including index one."""
    log_ratio = np.log(high / low)
    z = (1. - index) * log_ratio
    ratio = np.divide(np.expm1(z), z, out=np.ones_like(z), where=z != 0)
    return low * log_ratio * ratio


def integrate_table(path, edges):
    """Integrate a LINLIN or LOGLOG table, splitting bins at every internal knot."""
    edges = np.asarray(edges, dtype=float)
    tokens = [line.split() for line in Path(path).read_text().splitlines() if line.strip()]
    modes = [row[1] for row in tokens if row[0] == "IP"]
    if modes not in (["LINLIN"], ["LOGLOG"]):
        raise ValueError("Expected exactly one LINLIN or LOGLOG interpolation rule.")
    x, y = np.array([row[1:] for row in tokens if row[0] == "DP"], dtype=float).T
    if (edges.ndim != 1 or len(edges) < 2 or not np.isfinite(edges).all()
            or not np.all(np.diff(x) > 0) or not np.all(np.diff(edges) > 0)
            or not np.isfinite(x).all() or not np.isfinite(y).all()
            or (y < 0).any() or not y.any() or edges[0] < x[0] or edges[-1] > x[-1]):
        raise ValueError("Invalid spectrum or requested energy range.")
    if x.min() <= 0:
        raise ValueError("Expected positive photon energies.")
    # MFunction::Set falls back to linear interpolation on the whole table
    # if a log ordinate is zero. Both parts of the Cyg X-1 spectrum use this.
    linear = modes[0] == "LINLIN" or y.min() == 0
    areas = []
    for low, high in zip(edges[:-1], edges[1:]):
        grid = np.r_[low, x[(x > low) & (x < high)], high]
        if linear:
            areas.append(trapezoid(np.interp(grid, x, y), grid))
        else:
            log_values = np.interp(np.log(grid), np.log(x), np.log(y))
            index = -np.diff(log_values) / np.diff(np.log(grid))
            areas.append(np.exp(log_values[:-1]) @ power_integral(grid[:-1], grid[1:], index))
    return np.array(areas)


def source_fields(path):
    """Read the subset of MEGAlib fields used by the simulation controls."""
    fields = {}
    for line in Path(path).read_text().splitlines():
        row = line.partition("#")[0].split()
        if not row or not row[0].endswith((".Flux", ".Spectrum", ".Orientation")):
            continue
        if row[0] in fields:
            raise ValueError(f"Duplicate source field {row[0]}")
        fields[row[0]] = row[1:]
    return fields


def source_position(path):
    """Return Galactic longitude, latitude. The source file gives latitude first."""
    fields = source_fields(path)
    positions = set()
    for name, values in fields.items():
        if name.endswith(".Orientation"):
            if len(values) != 4 or values[:2] != ["Galactic", "Fixed"]:
                raise ValueError("Expected a fixed Galactic source.")
            latitude, longitude = map(float, values[2:])
            if not np.isfinite(longitude) or not -90 <= latitude <= 90:
                raise ValueError("Invalid source position.")
            positions.add((longitude % 360., latitude))
    if len(positions) != 1:
        raise ValueError("All components must have the same fixed position.")
    return positions.pop()


def library_fluxes(path, edges):
    """Return the photon flux per bin and in 300–1,000 keV for a time-averaged source."""
    fields = source_fields(path)
    edges = np.asarray(edges, dtype=float)
    if (edges.ndim != 1 or len(edges) < 2 or not np.isfinite(edges).all()
            or not np.all(np.diff(edges) > 0) or edges[0] <= 0 or edges[0] > 300 or edges[-1] < 1000):
        raise ValueError("Energy bins must span the reported band.")
    fluxes = np.zeros(len(edges)-1)
    band = 0.
    for key, values in fields.items():
        if not key.endswith(".Spectrum"):
            continue
        prefix = key.removesuffix(".Spectrum")
        flux = float(fields[prefix+".Flux"][0])
        if not np.isfinite(flux) or flux <= 0:
            raise ValueError("The library flux must be positive.")
        if values[0] == "File" and len(values) == 2:
            if Path(values[1]).name != values[1]:
                raise ValueError("Use a spectrum file in the source folder.")
            table = Path(path).parent / values[1]
            areas = integrate_table(table, edges)
            piece = integrate_table(table, [300., 1000.])[0]
        elif values[0].lower() == "powerlaw" and len(values) == 4:
            low, high, index = map(float, values[1:])
            if not np.allclose([low, high], edges[[0, -1]]) or not np.isfinite(index):
                raise ValueError("Power-law bounds must match the response grid.")
            areas = edges[:-1]**(-index) * power_integral(edges[:-1], edges[1:], index)
            piece = 300.**(-index) * power_integral(300., 1000., index)
        else:
            raise ValueError(f"Unsupported continuum spectrum for {prefix}.")
        scale = flux / areas.sum()
        fluxes += areas * scale
        band += piece * scale
    if not np.isfinite(fluxes).all() or not np.isfinite(band) or band <= 0:
        raise ValueError("No positive continuum spectrum found.")
    return fluxes, band
