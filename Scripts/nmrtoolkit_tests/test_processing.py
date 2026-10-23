import numpy as np
import pytest
from nmrtoolkit.processing import transform_fid, apply_phase, fit_complex_anchor, polynomial_baseline


def test_fid_axis_sign_and_manual_phase():
    sw, obs, n = 2000., 500., 2000
    fid = np.exp(2j*np.pi*250*np.arange(n)/sw)
    x, z, window = transform_fid(fid, sw, obs, 4., 0, 0., n)
    assert x[np.argmax(abs(z))] == pytest.approx(4.5)
    assert np.allclose(window, fid)
    assert np.allclose(apply_phase(z, 90, 0), 1j*z)


def test_transform_rejects_truncation_and_bad_settings():
    with pytest.raises(ValueError, match="truncate"):
        transform_fid(np.ones(100), 1000, 500, 0, 0, .3, 64)
    with pytest.raises(ValueError, match="two points"):
        transform_fid(np.ones(100), 1000, 500, 0, 99, .3, 128)
    with pytest.raises(ValueError, match="nonnegative"):
        transform_fid(np.ones(100), 1000, 500, 0, 0, -.3, 128)


def test_quintet_reference_excludes_nearby_larger_methanol():
    x = np.linspace(3.24, 3.36, 5001)
    c, gamma, j, phase = 3.2826, .0007, 1.7, .3
    z = sum(w*gamma/(gamma+1j*(x-c-k*j/500)) for k, w in zip(range(-2, 3), np.array([1, 2, 3, 2, 1])/9))
    z = 2*z*np.exp(1j*phase) + .02 + .01j
    # A much larger distinct CH3OH singlet lies outside the fit window.
    z += 4*.0005/(.0005+1j*(x-3.3215))
    result, curves = fit_complex_anchor(x, z, 500., {"center": 3.2828, "width": .016,
        "kind": "q5", "j_hz": [1.7], "j_bounds_hz": [1.3, 2.2]})
    assert result["center"] == pytest.approx(c, abs=2e-5)
    assert result["j_hz"][0] == pytest.approx(j, abs=.02)
    assert result["phase_rad"] == pytest.approx(phase, abs=.02)
    assert np.max(curves["ppm"]) < 3.3215


def test_anchor_rejects_empty_and_wrong_model():
    x = np.linspace(0, 1, 1001)
    with pytest.raises(ValueError, match="zero anchor"):
        fit_complex_anchor(x, np.zeros(len(x)), 500, {"center": .5, "width": .1})
    noise = np.random.default_rng(2).normal(size=len(x)) + 1j*np.random.default_rng(3).normal(size=len(x))
    with pytest.raises(ValueError, match="quality check|bounds"):
        fit_complex_anchor(x, noise, 500, {"center": .5, "width": .1, "max_rms": .01})


def test_explicit_baseline_preserves_peak_and_returns_correction():
    x = np.linspace(0, 10, 2001)
    baseline = 2 + .5*(x-5)
    y = baseline+100*np.exp(-((x-5)/.05)**2)
    fitted, record = polynomial_baseline(x, y, {"degree": 1, "regions": [[0, 2], [8, 10]]})
    assert np.allclose(fitted, baseline)
    assert (y-fitted).max() == pytest.approx(100)
    assert record["corrected_component"] == "real only"
    with pytest.raises(ValueError, match="explicit"):
        polynomial_baseline(x, y, {"degree": 1})
