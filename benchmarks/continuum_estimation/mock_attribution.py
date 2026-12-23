"""Attribute signed mock estimates to labeled simulation components after fitting."""

import argparse
from pathlib import Path

import numpy as np

from mock_covariance import sum_covariance
from mock_cygnus import EXTENDED, EXTRA
from mock_fit import observations, solve_energies
from mock_inputs import SOURCES, STATES
from mock_project import METHODS
from motion_field import event_file
from prepare_recovery import write_rows


def locate(name, transfer, pointing, cygnus):
    """Choose the individual source file only for this post-fit check."""
    if name == EXTRA:
        return event_file(cygnus, name)
    if name in STATES or name == "4C71p07":
        return event_file(pointing, name)
    return event_file(transfer, name)


def score_components(transfer, pointing, cache, output, label):
    """Keep fitted score weights fixed when summing individual source events."""
    targets = [cache/"targets"/name for name in EXTENDED]
    groups = [np.load(target/"pointing.npz")["groups"] for target in targets]
    weights = [np.load(target/f"{label}.npy", mmap_mode="r") for target in targets]
    values, totals = [], []
    for name in EXTENDED:
        events = locate(name, transfer, pointing, cache)
        _, score, used = sum_covariance(events, groups, weights)
        values.append(score)
        totals.append(used)
        print(name, used.sum(), score[:, 2].sum(), flush=True)
    np.savez(output/f"{label}_components.npz", sources=EXTENDED,
             values=np.stack(values, axis=2), totals=np.stack(totals, axis=1))


def decomposition(score, design, covariance, components):
    """Apply the original signed linear solve to every term separately.

    The response, score weights and covariance stay fixed. A refit on
    another observation would change the weights and counting covariance.
    """
    if components.ndim != 3 or components.shape[:2] != score.shape:
        raise ValueError("The component scores must use the same measurement grid.")
    def solve(data):
        return solve_energies(data, design, covariance)["scale"]

    applied = np.stack([solve(term) for term in components.transpose(2, 0, 1)], axis=1)
    other = solve(score-components.sum(axis=2))
    total = solve(score)
    np.testing.assert_allclose(applied.sum(axis=1)+other, total, rtol=1.e-9, atol=1.e-9)
    return total, applied, other


def audit(initial, output):
    """Compare the modeled and measured effects of including Cyg X-1."""
    rows, parts = [], []
    for method in METHODS:
        label = "frozen" if method == "frozen" else "limited"
        file = np.load(output/f"{label}_components.npz")
        np.testing.assert_array_equal(file["sources"], EXTENDED)
        measured = file["values"]
        scores, matrix, bands, cov = observations(output, method, EXTENDED)
        for names, folder in ((SOURCES, initial), (EXTENDED, output)):
            n = len(names)
            for model in ("fixed", "free"):
                keys = list(names)
                design = matrix[:, :n, :n]
                if model == "free":
                    design = np.concatenate([bands[:, :n], design[:, :, 1:]], axis=-1)
                    keys = ["Crab_below", "Crab", "Crab_above", *names[1:]]
                current = np.load(folder/"fits"/f"{method}_{n}_{model}.npz")
                np.testing.assert_array_equal(current["names"], keys)
                total, pieces, rest = decomposition(
                    scores[:, :n], design, cov[:, :n, :n], measured[:, :n])
                np.testing.assert_allclose(total, current["scale"], atol=1.e-9)
                nominal = solve_energies(matrix[:, :n, -1], design, cov[:, :n, :n])["scale"]
                if n == len(EXTENDED):
                    np.testing.assert_allclose(nominal, np.eye(len(keys))[-1], atol=1.e-9)
                for i, name in enumerate(keys):
                    key = dict(method=method, sources=n, model=model, name=name)
                    rows.append(dict(**key, scale=total[i], noise=np.sqrt(current["covariance"][i, i]),
                                     predicted_x1=nominal[i], measured_x1=pieces[i, -1],
                                     without_x1=total[i]-pieces[i, -1], remainder=rest[i]))
                    for component, value in zip(EXTENDED, pieces[i]):
                        parts.append(dict(**key, component=component, value=value))
    write_rows(output/"attribution.csv", rows)
    write_rows(output/"components.csv", parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("transfer", type=Path)
    parser.add_argument("pointing", type=Path)
    parser.add_argument("initial", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stage", choices=["frozen", "limited", "combine"], required=True)
    args = parser.parse_args()
    if args.stage == "combine":
        audit(args.initial, args.output)
    else:
        score_components(args.transfer, args.pointing, args.cache, args.output, args.stage)


if __name__ == "__main__":
    main()
