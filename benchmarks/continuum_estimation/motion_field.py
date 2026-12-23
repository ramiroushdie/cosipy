"""Simultaneously fit continuum sources using the same events in each pointing frame."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from detector_groups import group_counts, grouped_exposure
from harmonic_pointing import harmonic_exposure, projected_terms
from motion_fit import motion_score
from prepare_recovery import write_rows
from score_motion import load_grouped


def unmix(raw, response, covariance):
    """Solve the coupled scores and propagate their shared counting fluctuations."""
    n = len(raw)
    if (response.shape != (n, n) or covariance.shape != (n, n)
            or not all(np.isfinite(a).all() for a in (response, raw, covariance))
            or not np.allclose(covariance, covariance.T)):
        raise ValueError("Expected finite compatible scores, response and covariance.")
    condition = np.linalg.cond(response)
    if condition > 1.e7:
        raise ValueError("Indistinguishable source responses.")
    inverse = np.linalg.solve(response, np.eye(n))
    return inverse @ raw, inverse @ covariance @ inverse.T, condition


def shared_covariance(event_sets, group_maps, weights, chunk=250_000):
    """Sum one outer product per live event across different pointing partitions."""
    variables = len(weights)
    if len(group_maps) != variables or chunk < 1 or not variables:
        raise ValueError("Each measured source needs a pointing partition.")
    size = weights[0].shape[1:]
    if any(w.shape[1:] != size for w in weights):
        raise ValueError("All detector cells must share the same axes.")
    if any(g.ndim != 1 or len(g) != len(group_maps[0]) or not np.issubdtype(g.dtype, np.integer)
           or (g < -1).any() or (g >= len(w)).any() for g, w in zip(group_maps, weights)):
        raise ValueError("Invalid pointing groups.")
    matrices = [w.reshape(len(w), -1) for w in weights]
    covariance = np.zeros((variables, variables))
    used = 0
    for events in event_sets:
        if events.ndim != 2 or events.shape[1] != 2 or not np.issubdtype(events.dtype, np.integer):
            raise ValueError("Expected integer event pairs.")
        for start in range(0, len(events), chunk):
            time, cell = events[start:start+chunk].T
            if ((time < 0).any() or (time >= len(group_maps[0])).any()
                    or (cell < 0).any() or (cell >= matrices[0].shape[1]).any()):
                raise ValueError("Event index outside detector support.")
            row = group_maps[0][time]
            live = row >= 0
            values = np.empty((variables, int(live.sum())))
            for k, (groups, matrix) in enumerate(zip(group_maps, matrices)):
                indices = groups[time]
                if not np.array_equal(indices >= 0, live):
                    raise ValueError("All sources must use the same live events.")
                values[k] = matrix[indices[live], cell[live]]
            covariance += values @ values.T
            used += values.shape[1]
    return covariance, used


def project_source(weights, exposure, rates):
    """Fold another source in the target's groups, one measured energy at a time."""
    return float(projected_terms(weights, exposure, rates).sum())


def measured_response(event_sets, groups, weights):
    """Audit the cross-response matrix with source labels only after fitting."""
    response = np.zeros((len(weights), len(weights)))
    for j, events in enumerate(event_sets):
        time, cell = events.T
        for i, (row, weight) in enumerate(zip(groups, weights)):
            index = row[time]
            if (index < 0).any():
                raise ValueError("Source events outside the live intervals.")
            response[i, j] = weight.reshape(len(weight), -1)[index, cell].sum(dtype=float)
    return response


def event_file(cache, name):
    path, = (cache / "local").glob(f"{name}_*.npy")
    return np.load(path, mmap_mode="r")


def field_data(cache, directory, names):
    """Add each simulated source once before estimating any background terms."""
    info, background, events, template = load_grouped(directory)
    counts = background + events
    groups = info["groups"]
    for name in names:
        if name == directory.name:
            continue
        other, excluded = group_counts(event_file(cache, name), groups, counts.shape[1:])
        if excluded:
            raise ValueError("Source events outside the live intervals.")
        counts += other
        del other
    return info, counts, template


def fit_field(cache, group_dir, storage, output, names, compare_pointing=False):
    """Use a response matrix because each source contributes to all of the scores."""
    if len(names) < 2 or len(set(names)) != len(names):
        raise ValueError("Provide at least two distinct sources.")
    storage.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    result = []
    groups = []
    expected_total = None
    for name in names:
        info, data, template = field_data(cache, group_dir / name, names)
        if expected_total is None:
            expected_total = int(data.sum())
        if data.sum() != expected_total:
            raise ValueError("Combined event totals differ between pointing partitions.")
        fit = motion_score(data, template, info["seconds"], start=3,
                           degree=(6, 12) if compare_pointing else (6, 8),
                           window=compare_pointing, return_weights=True)
        result.append(dict(name=name, alone=fit["scale"], noise=fit["noise"], unit=float(info["flux"])))
        groups.append(info["groups"])
        np.save(storage / f"{name}.npy", fit["weights"].astype(np.float32))
        print(name, "single-source estimate", fit["scale"], flush=True)
        del fit, data, template
    weights = [np.load(storage / f"{name}.npy", mmap_mode="r") for name in names]
    response = np.zeros((len(names), len(names)))
    corrected = np.zeros_like(response)
    for j, name in enumerate(names):
        path = np.load(cache / "rates" / f"{name}_path.npz")
        rates = np.load(cache / "rates" / f"{name}.npy", mmap_mode="r")
        for i in range(len(names)):
            exposure = grouped_exposure(groups[i], path, len(rates))
            response[i, j] = project_source(weights[i], exposure, rates)
            if compare_pointing:
                integrated = harmonic_exposure(groups[i], path, len(rates), 12)
                corrected[i, j] = project_source(weights[i], integrated, rates)
        print(name, "response", response[:, j], flush=True)
        del rates
    np.testing.assert_allclose(np.diag(response), 1., atol=2.e-6)
    event_sets = (event_file(cache, name) for name in ["Total_DC4_BG", *names])
    covariance, used = shared_covariance(event_sets, groups, weights)
    if used != expected_total:
        raise ValueError("Shared covariance does not include the same live counts.")
    np.testing.assert_allclose(np.sqrt(np.diag(covariance)), [r["noise"] for r in result], rtol=1.e-6)
    raw = np.array([r["alone"] for r in result])
    comparisons = [("limited" if compare_pointing else "frozen", response)]
    if compare_pointing:
        comparisons.append(("pointing", corrected))
    fits = [(label, matrix, *unmix(raw, matrix, covariance)) for label, matrix in comparisons]
    seconds = perf_counter()-start
    # This check does not affect any score, response, amplitude or covariance.
    simulated = measured_response((event_file(cache, name) for name in names), groups, weights)
    diagnostics = []
    for label, matrix, fit, cov, condition in fits:
        if (matrix.diagonal() <= 0.).any():
            raise ValueError("A target has nonpositive response.")
        rows = []
        for i, (row, scale, variance) in enumerate(zip(result, fit, cov.diagonal())):
            rows.append(dict(**row, joint=scale, joint_noise=np.sqrt(variance), flux=row["unit"]*scale,
                             condition=condition, events=used, field_seconds=seconds))
            for j, name in enumerate(names):
                diagnostics.append(dict(method=label, target=row["name"], component=name,
                                        predicted=matrix[i, j], measured=simulated[i, j],
                                        normalized_error=(matrix[i, j]-simulated[i, j])/matrix[i, i]))
        prefix = f"{label}_" if compare_pointing else ""
        write_rows(output / f"{prefix}joint_field.csv", rows)
        np.savez(output / f"{prefix}joint_field.npz", names=names, response=matrix,
                 score_covariance=covariance, joint_covariance=cov)
        print(label, "condition", condition, "amplitudes", fit, flush=True)
    write_rows(output / "cross_response.csv", diagnostics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("group_dir", type=Path)
    parser.add_argument("storage", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("sources", nargs="+")
    parser.add_argument("--compare-pointing", action="store_true")
    args = parser.parse_args()
    fit_field(args.cache, args.group_dir, args.storage, args.output, args.sources, args.compare_pointing)


if __name__ == "__main__":
    main()
