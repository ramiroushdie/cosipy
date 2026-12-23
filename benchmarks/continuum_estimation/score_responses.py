"""Report the DC4 brightness sweep separately from the fits to the original maps."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from calibrate_continuum import LEVELS


def summarize(directory):
    trials = []
    spectra = []
    for case in ("dc3", "exclusive", "full"):
        for grid in ("tutorial", "alternate"):
            if case == "dc3" and grid == "alternate":
                continue
            for degree in (0, 1):
                data = pd.read_csv(directory / f"spectrum_{case}_{grid}_{degree}.csv")
                if (list(data["shape"]) != ["band", "library", "bins"] or not (data.case == case).all()
                        or not (data.grid == grid).all() or not (data.degree == degree).all()):
                    raise ValueError("Unexpected spectrum rows.")
                np.testing.assert_allclose(data.flux / data.reference - 1, data["shift"], atol=1e-10)
                spectra.append(data)
            if case == "dc3":
                continue
            for prefix in ("response", "faint"):
                if prefix == "faint" and (case, grid) != ("full", "alternate"):
                    continue
                levels = LEVELS if prefix == "response" else LEVELS[:2]
                for seed in range(1301, 1306):
                    trial = pd.read_csv(directory / f"{prefix}_{case}_{grid}_{seed}.csv")
                    if (list(trial.fraction) != list(levels) or not (trial.seed == seed).all()
                            or not (trial.case == case).all() or not (trial.grid == grid).all()):
                        raise ValueError("Unexpected response trial.")
                    trial["degree"] = int(prefix == "faint")
                    trials.append(trial)
    data = pd.concat(trials, ignore_index=True)
    spectra = pd.concat(spectra, ignore_index=True)
    for frame in (data, spectra):
        if not np.isfinite(frame.select_dtypes(include="number")).all().all():
            raise ValueError("Nonfinite response result.")
    summary = data.groupby(["case", "grid", "degree", "fraction"]).agg(
        target=("target", "first"), median=("recovered", "median"), minimum=("recovered", "min"),
        maximum=("recovered", "max"), seconds=("seconds", "median")).reset_index()
    summary["shift"] = summary["median"] / summary.target.replace(0, np.nan) - 1
    return spectra, data, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    names = ("spectra", "response_trials", "response_summary")
    for name, table in zip(names, summarize(args.directory)):
        print(name, len(table))
        table.to_csv(args.directory / f"{name}.csv", index=False)
