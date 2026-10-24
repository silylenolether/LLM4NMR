from itertools import product
import numpy as np
import pytest
from nmrtoolkit import processing
from nmrtoolkit.processing import transform_fid, apply_phase, fit_complex_anchor, polynomial_baseline
from nmrtoolkit.reading import JDFData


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


@pytest.mark.parametrize("kind,spin_couplings", [
    ("s", []), ("d", [8.]), ("t", [8., 8.]),
    ("q", [8., 8., 8.]), ("dd", [8., 3.]),
])
def test_line_patterns_match_equal_spin_state_populations(kind, spin_couplings):
    from nmrtoolkit._multiplets import COUPLINGS, line_pattern
    # Independently enumerate the equally probable spin-1/2 neighbor states.
    transitions = [sum(m * j for m, j in zip(state, spin_couplings))
                   for state in product((-.5, .5), repeat=len(spin_couplings))]
    positions, populations = np.unique(transitions, return_counts=True)
    couplings = spin_couplings if kind == "dd" else spin_couplings[:1]
    assert len(couplings) == COUPLINGS[kind]
    shifts, weights = line_pattern(kind, couplings)
    np.testing.assert_allclose(shifts, positions)
    np.testing.assert_array_equal(weights, populations / populations.sum())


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
    with pytest.raises(ValueError, match="Unsupported anchor multiplet kind"):
        fit_complex_anchor(x, np.ones(len(x)), 500,
                           {"center": .5, "width": .1, "kind": "quintet", "j_hz": [7.]})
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


INVALID_QUALITY_LIMITS = [np.nan, np.inf, -np.inf, 0., -1., True, False, np.bool_(True)]


@pytest.mark.parametrize("limit", INVALID_QUALITY_LIMITS)
def test_anchor_rms_limit_is_validated_before_optimization(monkeypatch, limit):
    def unexpected_fit(*args, **kwargs):
        pytest.fail("Invalid max_rms must be rejected before optimization")
    monkeypatch.setattr(processing, "least_squares", unexpected_fit)
    x = np.linspace(.4, .6, 1001)
    z = .003 / (.003 + 1j * (x - .5))
    with pytest.raises(ValueError, match="max_rms must be finite and positive"):
        fit_complex_anchor(x, z, 500, {"center": .5, "width": .06, "max_rms": limit})


@pytest.mark.parametrize("limit", INVALID_QUALITY_LIMITS)
def test_phase_line_limit_is_validated_before_processing(monkeypatch, limit):
    def unexpected_read(*args, **kwargs):
        pytest.fail("Invalid phase-line limit must be rejected before reading/fitting")
    monkeypatch.setattr(processing, "read_jdf", unexpected_read)
    with pytest.raises(ValueError, match="max_anchor_residual_deg must be finite and positive"):
        processing.process_1d("unused.jdf", {"skip": 0, "lb_hz": 0, "nfft": 1024,
                                             "max_anchor_residual_deg": limit})


@pytest.mark.parametrize("location", ["reference", "anchors"])
def test_recipe_validates_all_fit_limits_before_processing(monkeypatch, location):
    def unexpected_read(*args, **kwargs):
        pytest.fail("Invalid configured max_rms must be rejected before reading/fitting")
    monkeypatch.setattr(processing, "read_jdf", unexpected_read)
    config = {"skip": 0, "lb_hz": 0, "nfft": 1024}
    if location == "reference":
        config["reference"] = {"center": 7.25, "width": .04, "target_ppm": 7.26, "max_rms": np.nan}
    else:
        config["anchors"] = [{"center": 1, "width": .05},
                             {"center": 3, "width": .05, "max_rms": np.nan}]
    with pytest.raises(ValueError, match="max_rms must be finite and positive"):
        processing.process_1d("unused.jdf", config)


@pytest.mark.parametrize("change,message", [
    ({"lbhz": .3}, "Unknown processing"),
    ({"phase": {"method": "acme", "p0": 10}}, "Unknown phase"),
    ({"reference": {"center": 7.25, "width": .04, "target": 7.26}}, "Unknown reference"),
    ({"anchors": [{"center": 1, "width": .05, "j": 7}, {"center": 3, "width": .05}]}, "Unknown anchor"),
    ({"baseline": {"degree": 1, "region": [[0, 1]]}}, "Unknown baseline"),
])
def test_recipe_rejects_unknown_keys_before_processing(monkeypatch, change, message):
    monkeypatch.setattr(processing, "read_jdf", lambda path: pytest.fail("Recipe keys must be checked first"))
    with pytest.raises(ValueError, match=message):
        processing.process_1d("unused.jdf", {"skip": 0, "lb_hz": 0, "nfft": 1024, **change})


def phase_example(monkeypatch, phases):
    """Supply an FID with three independently phased, separated singlets."""
    size, sweep, obs, carrier = 8192, 2000., 500., 2.
    x = carrier + np.fft.fftshift(np.fft.fftfreq(size, 1 / sweep)) / obs
    z = sum(.003 / (.003 + 1j * (x - center)) * np.exp(1j * phase)
            for center, phase in zip([1., 2., 3.], phases))
    fid = np.fft.ifft(np.fft.ifftshift(z))
    data = JDFData({}, {"x_freq": obs * 1e6, "x_sweep": sweep, "x_offset": carrier},
                   fid, {"mode": "1d_fid"})
    monkeypatch.setattr(processing, "read_jdf", lambda path: data)
    return {"skip": 0, "lb_hz": 0., "nfft": size,
            "anchors": [{"center": center, "width": .06} for center in [1., 2., 3.]]}


@pytest.mark.parametrize("count", [2, 3])
def test_phase_diagnostics_distinguish_two_anchors_from_a_consistency_check(monkeypatch, count):
    config = phase_example(monkeypatch, [.1, .2, .3])
    if count == 2:
        config["anchors"] = [config["anchors"][0], config["anchors"][2]]
    spectrum, _ = processing.process_1d("synthetic.jdf", config)
    anchors = spectrum.metadata["diagnostics"]["anchors"]
    assert anchors["anchor_count"] == count
    assert anchors["consistency_check_available"] is (count > 2)
    assert anchors["consistency_degrees_of_freedom"] == count - 2
    np.testing.assert_allclose(anchors["phase_line_rad_per_ppm"], [.1, 0.], atol=2e-4)
    assert max(abs(value) for value in anchors["residual_degrees"]) < .01
    assert len(anchors["fits"]) == len(anchors["residual_degrees"]) == count


def test_third_anchor_exposes_phase_inconsistency_hidden_by_two_anchors(monkeypatch):
    config = phase_example(monkeypatch, [.1, 1.2, .3])
    two = {**config, "anchors": [config["anchors"][0], config["anchors"][2]]}
    spectrum, _ = processing.process_1d("synthetic.jdf", two)
    anchors = spectrum.metadata["diagnostics"]["anchors"]
    assert not anchors["consistency_check_available"]
    assert max(abs(value) for value in anchors["residual_degrees"]) < 1e-8
    with pytest.raises(ValueError, match="Phase anchors disagree"):
        processing.process_1d("synthetic.jdf", config)
