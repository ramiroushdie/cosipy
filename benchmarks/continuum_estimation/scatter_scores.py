"""Resolve the Cyg X-3 pointing score by scatter angle, preserving shared events."""

import argparse
from pathlib import Path

import numpy as np

from harmonic_pointing import harmonic_exposure
from mock_attribution import locate
from mock_variable import ALL, VARIABLE
from neighbor_spectra import TARGET


def arrays(cache):
    folders = [cache/"targets"/name for name in ALL]
    groups = [np.load(folder/"pointing.npz")["groups"] for folder in folders]
    weights = [np.load(folder/"limited.npy", mmap_mode="r") for folder in folders]
    return groups, weights


def accumulate(events, groups, weights, target, chunk=350_000):
    """Count each shared event once in its measured energy and scatter-angle cell."""
    ne, na, npixel = weights[target].shape[1:]
    if (len(groups) != len(weights) or chunk < 1 or events.ndim != 2 or events.shape[1] != 2
            or any(w.shape[1:] != (ne, na, npixel) for w in weights)
            or any(g.shape != groups[target].shape or (g < -1).any() or (g >= len(w)).any()
                   for g, w in zip(groups, weights))):
        raise ValueError("Incompatible event indices, groups or detector response.")
    flat = [w.reshape(len(w), -1) for w in weights]
    scores = np.zeros(ne*na)
    cov = np.zeros((ne*na, len(groups)))
    used = np.zeros(ne*na, dtype=np.int64)
    for start in range(0, len(events), chunk):
        t, cell = events[start:start+chunk].T
        if (np.any(t < 0) or np.any(t >= len(groups[target])) or np.any(cell < 0)
                or np.any(cell >= ne*na*npixel)):
            raise ValueError("Invalid time or detector index.")
        row = groups[target][t]
        live = row >= 0
        cell = cell[live]
        which = cell//npixel
        base = flat[target][row[live], cell].astype(float)
        used += np.bincount(which, minlength=ne*na)
        scores += np.bincount(which, base, minlength=ne*na)
        for i, index in enumerate(groups):
            if i == target:
                other = base
            else:
                entries = index[t]
                if not np.array_equal(live, entries >= 0):
                    raise ValueError("Different live selections for the target scores.")
                other = flat[i][entries[live], cell]
            cov[:, i] += np.bincount(which, base*other, minlength=ne*na)
    return scores.reshape(ne, na), cov.reshape(ne, na, -1), used.reshape(ne, na)


def measure(cache, folder, output, heldout=None):
    groups, weights = arrays(cache)
    observed = np.load((heldout or cache)/"events.npy", mmap_mode="r")
    scores, cov, counts = accumulate(observed, groups, weights, TARGET)
    saved = np.load(folder/("limited_unseen.npz" if heldout else "limited_cov.npz"))
    np.testing.assert_allclose(scores.sum(axis=1), saved["scores"][:, TARGET], atol=1.e-9)
    np.testing.assert_allclose(cov.sum(axis=1), saved["covariance"][:, TARGET], atol=1.e-12)
    np.testing.assert_array_equal(counts.sum(axis=1), saved["used"])
    np.savez(output, scores=scores, covariance=cov, counts=counts, names=ALL)
    print("Verified scores and covariance", counts.sum(), flush=True)


def project(full, training, output):
    """Integrate each source once, then apply both training and full-data contrasts."""
    groups, weights = arrays(full)
    train_groups, train_weights = arrays(training)
    np.testing.assert_array_equal(groups[TARGET], train_groups[TARGET])
    pair = [weights[TARGET], train_weights[TARGET]]
    pixels = pair[0].shape[-1]
    projected = np.zeros((2, *pair[0].shape[1:3], len(ALL)))
    rates = full/"rates"
    np.testing.assert_allclose(np.load(rates/"pointing.npz")["phi"], np.arange(0., 181., 6.))
    for j, name in enumerate(ALL):
        path = dict(np.load(rates/f"{name}_path.npz"))
        for key, value in np.load(training/"rates"/f"{name}_path.npz").items():
            np.testing.assert_array_equal(value, path[key])
        other = training/"rates"/f"{name}.npy"
        if not other.samefile(rates/f"{name}.npy"):
            raise ValueError("Full and training fits need identical response tables.")
        response = np.load(other, mmap_mode="r")
        angular = harmonic_exposure(groups[TARGET], path, pixels, 12).astype(np.float32)
        for e in range(response.shape[1]):
            if not any(np.any(w[:, e]) for w in pair):
                continue
            block = np.ascontiguousarray(response[:, e].reshape(len(response), -1))
            predicted = (angular @ block).reshape(pair[0][:, e].shape)
            for k, w in enumerate(pair):
                projected[k, e, :, j] = np.einsum("gpi,gpi->p", w[:, e], predicted, dtype=float)
        del response
        print(name, projected[0, :, :, j].sum(), flush=True)
    np.savez(output, full=projected[0], train=projected[1], names=ALL)


def components(cache, transfer, pointing, cygnus, output):
    """Split the simulated contributions after fitting the combined events."""
    groups, weights = arrays(cache)
    parts = []
    for name in ALL:
        if name == VARIABLE:
            path, = (cygnus/"extra").glob(f"{name}_*.npy")
            events = np.load(path, mmap_mode="r")
        else:
            events = locate(name, transfer, pointing, cygnus)
        score, _, _ = accumulate(events, [groups[TARGET]], [weights[TARGET]], 0)
        parts.append(score)
    np.savez(output, scores=np.stack(parts, axis=-1), names=ALL)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["full", "train", "test", "project", "components"])
    for name in ("cache", "folder", "training", "split", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--heldout", type=Path)
    parser.add_argument("--labels", type=Path, nargs=3, metavar=("TRANSFER", "POINTING", "CYGNUS"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output/f"{args.stage}.npz"
    if args.stage == "project":
        project(args.cache, args.training, target)
    elif args.stage == "components":
        if not args.labels:
            parser.error("Provide the three simulation folders for the post-fit audit.")
        components(args.cache, *args.labels, target)
    elif args.stage == "full":
        measure(args.cache, args.folder, target)
    else:
        if args.stage == "test" and args.heldout is None:
            parser.error("Supply the held-out observation.")
        measure(args.training, args.split, target, args.heldout if args.stage == "test" else None)


if __name__ == "__main__":
    main()
