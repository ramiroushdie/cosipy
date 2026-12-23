"""Profile a bright neighbor's uncertain contribution to a faint-source score."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from mock_attribution import decomposition
from mock_fit import observations, solve_energies
from mock_project import METHODS
from mock_variable import ALL
from prepare_recovery import write_rows


def leakage_design(matrix, target, neighbor, variant, split=6):
    """Allow an error in a single cross response without changing its diagonal.

    One nuisance parameter corrects the predicted neighbor contribution in
    the target measurement. Two parameters let that error differ below and
    above a measured-energy boundary. Neither changes the map response.
    """
    if (matrix.ndim != 3 or not np.isfinite(matrix).all() or variant not in ("single", "split", "none")
            or not 0 <= target < matrix.shape[1] or not 0 <= neighbor < matrix.shape[2]
            or target == neighbor):
        raise ValueError("Expected two distinct source indices and a valid response.")
    if variant == "none":
        return matrix.copy()
    if variant == "split" and not 0 < split < len(matrix):
        raise ValueError("Split index must be inside the measured range.")
    extra = np.zeros((*matrix.shape[:2], 2 if variant == "split" else 1))
    extra[:, target, 0] = matrix[:, target, neighbor]
    if variant == "split":
        extra[split:, target, 1] = extra[split:, target, 0]
        extra[split:, target, 0] = 0.
    return np.concatenate([matrix, extra], axis=-1)


def profile(score, matrix, cov, target, neighbor, variant, split=6):
    """Measure sensitivity to the extra spectral directions at fixed count weights."""
    design = leakage_design(matrix, target, neighbor, variant, split)
    fit = solve_energies(score, design, cov)
    signed = fit["scale"]
    sigma = np.sqrt(np.diag(fit["covariance"]))
    if (sigma <= 0).any():
        raise ValueError("Invalid parameter covariance.")
    corr = fit["covariance"]/np.outer(sigma, sigma)
    extra = slice(matrix.shape[-1], None)
    return dict(design=design, signed=signed, noise=sigma, target=signed[target],
                uncertainty=sigma[target], nuisance=signed[extra], nuisance_corr=corr[target, extra],
                gap=fit["gap"], dof=fit["dof"], condition=fit["condition"])


def summarize(folder, output, fraction):
    """Use only scores, covariances and unit responses to fit all variants."""
    if not 0. < fraction <= 1.:
        raise ValueError("Invalid exposure fraction.")
    target, bright = ALL.index("cygX3"), ALL.index("cygX1_hard")
    rows, coefficients = [], []
    output.mkdir(exist_ok=True, parents=True)
    for method in METHODS:
        score, matrix, _, cov = observations(folder, method, ALL)
        for variant in ("none", "single", "split"):
            result = profile(score, matrix, cov, target, bright, variant)
            estimate = result["target"]/fraction
            noise = result["uncertainty"]/fraction
            if variant == "none":
                baseline = result
                reference = np.load(folder/"fits"/f"{method}_10_fixed.npz")
                np.testing.assert_allclose(result["signed"], reference["scale"], atol=1.e-9)
            lower = baseline["gap"]-result["gap"]
            inflation = result["uncertainty"]/baseline["uncertainty"]
            if lower < -1.e-7 or inflation < 1.-1.e-7:
                raise ValueError("Adding a nuisance direction violated nesting.")
            rows.append(dict(method=method, fraction=fraction, variant=variant, scale=estimate,
                             noise=noise, inflation=inflation, gap=result["gap"], dof=result["dof"],
                             reduction=lower, condition=result["condition"],
                             bright=result["signed"][bright]/fraction,
                             max_correlation=np.max(np.abs(result["nuisance_corr"]), initial=0.)))
            for label, value, error in zip([*ALL, "leakage", "leakage_high"],
                                          result["signed"], result["noise"]):
                coefficients.append(dict(method=method, variant=variant, fraction=fraction,
                                         name=label, scale=value/fraction, noise=error/fraction))
    write_rows(output/"overlap.csv", rows)
    write_rows(output/"parameters.csv", coefficients)
    print(pd.DataFrame(rows)[["method", "variant", "scale", "noise", "inflation",
                              "reduction", "condition"]].round(4).to_string(index=False))


def evaluate(folder, output):
    """Attribute a completed full-data fit without feeding labels into the estimator."""
    fitted = pd.read_csv(output/"overlap.csv")
    if not np.all(fitted.fraction == 1.):
        raise ValueError("Component labels refer to the full mock observation.")
    target, bright = ALL.index("cygX3"), ALL.index("cygX1_hard")
    rows, energy = [], []
    for method in METHODS:
        key = "frozen" if method == "frozen" else "limited"
        data = np.load(folder/f"{key}_catalog.npz")
        names = [name.split("_3months")[0] for name in data["names"]]
        score, matrix, _, cov = observations(folder, method, ALL)
        values = data["scores"]
        parts = np.stack([values[:, :, names.index(name)] for name in ALL], axis=-1)
        remainder = values.sum(axis=2)-parts.sum(axis=2)
        for e in range(3, len(score)):
            energy.append(dict(method=method, energy=e, observed=score[e, target],
                               predicted_x1=matrix[e, target, bright], measured_x1=parts[e, target, bright],
                               predicted_x3=matrix[e, target, target], measured_x3=parts[e, target, target],
                               predicted_maxi=matrix[e, target, -1], measured_maxi=parts[e, target, -1],
                               background=score[e, target]-values[e, target].sum()))
        for variant in ("none", "single", "split"):
            design = leakage_design(matrix, target, bright, variant)
            total, components, base = decomposition(score, design, cov, np.dstack([parts, remainder]))
            saved = fitted[(fitted.method == method) & (fitted.variant == variant)]
            np.testing.assert_allclose(saved.scale, total[target], atol=1.e-9)
            x3 = components[target, target]
            rows.append(dict(method=method, variant=variant, target=total[target], x3=x3,
                             x1=components[target, bright], maxi=components[target, -2],
                             crab=components[target, 0], other=components[target, -1],
                             background=base[target], source_off=total[target]-x3,
                             without_x1=total[target]-components[target, bright]))
    write_rows(output/"terms.csv", rows)
    write_rows(output/"energy.csv", energy)
    print(pd.DataFrame(rows).round(4).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fraction", type=float, default=1.)
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    if args.evaluate:
        evaluate(args.folder, args.output)
    else:
        summarize(args.folder, args.output, args.fraction)


if __name__ == "__main__":
    main()
