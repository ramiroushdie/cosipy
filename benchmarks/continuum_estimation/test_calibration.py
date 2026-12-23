"""Controls for shared-component subtraction, the dipole and calibration."""

import numpy as np
import pandas as pd
import pytest

from calibration_inputs import remove_shared
from compare_source_shapes import integrate_table, library_fluxes
from joint_recovery import fit_joint
from score_calibration import envelope_factor, limits


def cube(scale):
    return dict(tutorial_edges=np.array([100, 200, 400]), alternate_edges=np.array([100, 400]),
                phi=np.array([0, 6]), tutorial=np.full((2, 1, 12), scale),
                alternate=np.full((1, 1, 12), 2 * scale), time_counts=np.array([24 * scale]))


def test_reused_counts_must_reconcile_in_every_grid():
    total = cube(10)
    result = remove_shared(total, [cube(2), cube(3)])
    for name, values in cube(5).items():
        np.testing.assert_array_equal(result[name], values)
    np.testing.assert_array_equal(total["tutorial"], 10)
    with pytest.raises(ValueError, match="exceed"):
        remove_shared(total, [cube(11)])
    inconsistent = cube(3)
    inconsistent["time_counts"][0] -= 1
    with pytest.raises(ValueError, match="disagree"):
        remove_shared(total, [inconsistent])


def test_dipole_recovery_on_healpix():
    pytest.importorskip("scipy", minversion="1.15")
    import healpy as hp

    coordinates = np.array(hp.pix2vec(2, np.arange(48)))
    coefficients = np.random.default_rng(241).normal(0., 0.18, (12, 3))
    background = 80. * np.exp(coefficients @ coordinates)[None, ...]
    source = 60. * np.eye(12, 48)[None, ...]
    values = background + 0.45 * source
    fit = fit_joint(values, source, 1, sky_degree=1, penalty=1.)
    assert fit["scale"] == pytest.approx(0.45, abs=2e-4)
    np.testing.assert_allclose(fit["background"], background, rtol=1e-4)
    fixed = fit_joint(values, source, 1, sky_degree=1, fixed_scale=0.)
    assert fixed["objective"] > fit["objective"] + 1


def test_integrate_component_fluxes(tmp_path):
    path = tmp_path / "spectrum.dat"
    path.write_text("IP LINLIN\nDP 100 1\nDP 1100 11\nEN\n")
    np.testing.assert_allclose(integrate_table(path, [100, 300, 1000]), [400., 4550.])
    config = tmp_path / "model.source"
    config.write_text("A.Spectrum File spectrum.dat\nA.Flux 0.1\n"
                      "B.Spectrum File spectrum.dat\nB.Flux 0.2\n")
    rates, band = library_fluxes(config, [100, 500, 1100])
    assert rates.sum() == pytest.approx(0.3)
    assert band == pytest.approx(0.3 * 4550/6000)
    with pytest.raises(ValueError):
        integrate_table(path, [50, 1200])


def test_envelope_uses_paired_draws_and_inverts_score():
    table = pd.DataFrame(dict(seed=np.repeat(np.arange(10), 2), target=0.,
                              recovered=np.repeat(np.arange(10)*0.005, 2)))
    assert envelope_factor(table) == pytest.approx(9.)
    with pytest.raises(ValueError, match="Insufficient"):
        envelope_factor(table.iloc[:4])
    low, high = limits(0.2, 1.5)
    for target in (low, high):
        assert abs(0.2 - target) == pytest.approx(1.5 * (0.005 + 0.1 * target))
    assert limits(0., 1.)[0] == 0.
    with pytest.raises(ValueError, match="factor"):
        limits(0., 10.)


def test_calibration_rejects_incomplete_seed(tmp_path):
    from score_calibration import load_trials

    path = tmp_path / "trial_dc3_dipole_1101.csv"
    path.write_text("case,model,seed,fraction,target,recovered,gap\ndc3,dipole,1101,0,0,0,0\n")
    with pytest.raises(ValueError, match="Unexpected trials"):
        load_trials(tmp_path, "dc3", "dipole", [1101])


def test_zero_degree_reproduces_original_joint_fit():
    source = np.eye(8)[None] * 50
    observed = 100. + source
    original = fit_joint(observed, source, 1)
    control = fit_joint(observed, source, 1, sky_degree=0)
    np.testing.assert_array_equal(control["background"], original["background"])
    assert control["scale"] == original["scale"]
    with pytest.raises(ValueError, match="Sky degree"):
        fit_joint(observed, source, 1, sky_degree=-1)
