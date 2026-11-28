from itertools import product
import json
from pathlib import Path
import numpy as np
import pytest
from nmrtoolkit import processing
from nmrtoolkit.processing import (
    CALIBRATION_KEYS,
    transform_fid,
    apply_phase,
    fit_complex_anchor,
    locked_calibration,
    polynomial_baseline,
)
from nmrtoolkit.reading import JDFData


ROOT = Path(__file__).resolve().parents[2]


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
                           {"center": .5, "width": .1, "kind": "octet", "j_hz": [7.]})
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


def test_anchor_per_coupling_j_bounds_and_q5_default():
    obs = 500.0
    x = np.linspace(1.9, 2.1, 4001)
    c, gamma, j1, j2 = 2.0, 0.0008, 8.5, 2.2
    from nmrtoolkit._multiplets import line_pattern
    offs, wts = line_pattern("dd", np.array([j1, j2]) / obs)
    z = sum(w * gamma / (gamma + 1j * (x - c - off)) for off, w in zip(offs, wts))
    rec, _ = fit_complex_anchor(x, z, obs, {
        "center": 2.0, "width": 0.05, "kind": "dd", "j_hz": [8.4, 2.3],
        "j_bounds_hz": [[6.0, 11.0], [1.0, 4.0]],
    })
    assert sorted(rec["j_hz"], reverse=True) == pytest.approx([j1, j2], abs=0.02)
    with pytest.raises(ValueError, match="j_bounds_hz"):
        fit_complex_anchor(x, z, obs, {
            "center": 2.0, "width": 0.05, "kind": "dd", "j_hz": [8.4, 2.3],
            "j_bounds_hz": [[6.0, 11.0], [3.0, 5.0]],
        })
    # Default j_bounds_hz for q5 is [0.1, 5.0] Hz; singlet anchors reject j_bounds_hz.
    with pytest.raises(ValueError, match="j_bounds_hz"):
        fit_complex_anchor(x, z, obs, {"center": 2.0, "width": 0.05, "kind": "q5", "j_hz": [6.0]})
    with pytest.raises(ValueError, match="Singlet anchor cannot specify j_bounds_hz"):
        fit_complex_anchor(x, z, obs, {"center": 2.0, "width": 0.05, "j_bounds_hz": [5.0, 8.0]})


@pytest.mark.parametrize("delay", [19.6875, 2.3])
@pytest.mark.parametrize("nfft", [8192, 8193])
def test_1d_digital_filter_skip_recovers_zero_phase_even_and_odd_nfft(monkeypatch, delay, nfft):
    n_acq, sw, obs, carrier = 4096, 4000.0, 500.0, 4.0
    skip_int = int(np.ceil(delay))
    t = (np.arange(n_acq) - delay) / sw
    # Five off-bin resonances spanning +/- 0.42 * SW, fully decayed by end of acquisition.
    freqs_hz = [-1673.3, -811.7, -13.4, 629.8, 1651.9]
    amps = [1.2, 0.8, 1.5, 0.9, 1.1]
    fid = sum(a * np.exp((-np.pi * 5.0 + 2j * np.pi * f) * t) for a, f in zip(amps, freqs_hz))
    # Corrupt startup samples prior to ceil(D) to confirm they are discarded.
    fid[:skip_int] = 1e4 * (1.0 - 0.7j)
    data = JDFData(
        {},
        {"x_freq": obs * 1e6, "x_sweep": sw, "x_offset": carrier,
         "digital_filter": "TRUE", "digital_filter_status": "Np"},
        fid,
        {"mode": "1d_fid", "source_sha256": "synth_dsp", "digital_filter": {"delay_points": delay}},
    )
    monkeypatch.setattr(processing, "read_jdf", lambda _: data)
    # Omitting skip defaults to 'digital_filter' and matches explicit skip='digital_filter'.
    spec, stages = processing.process_1d("synthetic.jdf", {"lb_hz": 0.2, "nfft": nfft})
    spec_explicit_df, _ = processing.process_1d("synthetic.jdf", {"skip": "digital_filter", "lb_hz": 0.2, "nfft": nfft})
    np.testing.assert_array_equal(spec.signal, spec_explicit_df.signal)
    assert spec.metadata["settings"]["skip"] == "digital_filter"
    dsp = spec.metadata["diagnostics"]["digital_filter_phase"]
    assert dsp == {
        "applied": True,
        "delay_points": delay,
        "skipped_points": skip_int,
        "p1_deg": 360.0 * (delay - skip_int),
        "pivot": "carrier",
    }
    assert "dsp_corrected_complex" in stages
    for f in freqs_hz:
        c_ppm = carrier + f / obs
        rec, _ = fit_complex_anchor(spec.ppm, spec.signal, obs, {"center": c_ppm, "width": 0.08})
        assert abs(np.rad2deg(rec["phase_rad"])) < 0.01

    # Exact equivalence against integer skip + manual pivot-shifted p0/p1.
    dsp_p1 = 360.0 * (delay - skip_int)
    c_frac = (nfft // 2) / nfft
    explicit, _ = processing.process_1d("synthetic.jdf", {
        "skip": skip_int,
        "lb_hz": 0.2,
        "nfft": nfft,
        "phase": {"method": "manual", "p0_deg": -dsp_p1 * c_frac, "p1_deg": dsp_p1},
    })
    np.testing.assert_allclose(spec.signal, explicit.signal, atol=1e-12)


def test_1d_digital_filter_and_skip_validation_fail_closed(monkeypatch):
    monkeypatch.setattr(processing, "read_jdf", lambda _: pytest.fail("Invalid skip must fail before read_jdf"))
    for bad_skip in ["auto", -1, True, 1.5, None]:
        with pytest.raises(ValueError, match="skip"):
            processing.process_1d("unused.jdf", {"skip": bad_skip, "lb_hz": 0.0, "nfft": 128})
    for bad_extra, match in [
        ({"reference": {}}, "Missing reference"),
        ({"reference": {"center": 7.25, "width": 0.04, "target_ppm": np.nan}}, "reference.target_ppm"),
        ({"baseline": {}}, "quiet regions"),
        ({"baseline": {"degree": 4, "regions": [[0.0, 1.0]]}}, "degree 0–3"),
        ({"phase": {"method": "bogus"}}, "phase.method"),
        ({"phase": {"method": "acme", "p0_deg": 45.0}}, "cannot be combined"),
        ({"anchors": [{"center": 1.0, "width": 0.05}]}, "at least two"),
    ]:
        with pytest.raises(ValueError, match=match):
            processing.process_1d("unused.jdf", {"skip": 0, "lb_hz": 0.0, "nfft": 128, **bad_extra})

    fid = np.ones(64, dtype=complex)
    for params, df_rec, match in [
        ({"x_freq": 500e6, "x_sweep": 2000.0, "x_offset": 4.0, "digital_filter": "FALSE", "digital_filter_status": "Np"},
         {"delay_points": 19.6875}, "active digital_filter"),
        ({"x_freq": 500e6, "x_sweep": 2000.0, "x_offset": 4.0, "digital_filter": "TRUE", "digital_filter_status": "Adjusted"},
         {"delay_points": 19.6875}, "audited status Np"),
        ({"x_freq": 500e6, "x_sweep": 2000.0, "x_offset": 4.0, "digital_filter": "TRUE", "digital_filter_status": "Np"},
         {"error": "missing raw orders"}, "missing raw orders"),
        ({"x_freq": 500e6, "x_sweep": 2000.0, "x_offset": 4.0, "digital_filter": "TRUE", "digital_filter_status": "Np"},
         None, "valid raw FIR"),
    ]:
        summary = {"mode": "1d_fid"}
        if df_rec is not None:
            summary["digital_filter"] = df_rec
        monkeypatch.setattr(processing, "read_jdf", lambda _, p=params, s=summary: JDFData({}, p, fid, s))
        with pytest.raises(ValueError, match=match):
            processing.process_1d("synthetic.jdf", {"skip": "digital_filter", "lb_hz": 0.0, "nfft": 128})


def test_anchor_phase_std_matches_monte_carlo_and_zero_fill_invariance():
    rng = np.random.default_rng(2026)
    n_acq, sw, obs, carrier = 2048, 2000.0, 500.0, 4.0
    t = np.arange(n_acq) / sw
    true_phase = 0.25
    clean_fid = np.exp((-np.pi * 4.5 + 2j * np.pi * 123.4) * t + 1j * true_phase)
    c_ppm = carrier + 123.4 / obs
    cfg = {"center": c_ppm, "width": 0.08, "max_rms": 0.25}

    mc_phases = []
    analytic_stds = []
    noise_sigma = 0.015
    for _ in range(120):
        noisy = clean_fid + noise_sigma * (rng.normal(size=n_acq) + 1j * rng.normal(size=n_acq))
        x, z, _ = transform_fid(noisy, sw, obs, carrier, 0, 0.0, n_acq)
        rec, _ = fit_complex_anchor(x, z, obs, cfg, oversampling=1.0)
        mc_phases.append(rec["phase_rad"])
        analytic_stds.append(rec["phase_std_rad"])
    empirical_sd = float(np.std(mc_phases, ddof=1))
    mean_analytic_sd = float(np.mean(analytic_stds))
    assert mean_analytic_sd == pytest.approx(empirical_sd, rel=0.15)

    # Zero-filling invariance on one fixed noisy FID when oversampling = nfft / N_ret is supplied.
    sample_fid = clean_fid + noise_sigma * (rng.normal(size=n_acq) + 1j * rng.normal(size=n_acq))
    stds_corrected = []
    stds_uncorrected = []
    for factor in (1, 4, 8):
        nfft = n_acq * factor
        x, z, _ = transform_fid(sample_fid, sw, obs, carrier, 0, 0.0, nfft)
        rec_corr, _ = fit_complex_anchor(x, z, obs, cfg, oversampling=float(factor))
        rec_raw, _ = fit_complex_anchor(x, z, obs, cfg, oversampling=1.0)
        stds_corrected.append(rec_corr["phase_std_rad"])
        stds_uncorrected.append(rec_raw["phase_std_rad"])
    assert stds_corrected[1] == pytest.approx(stds_corrected[0], rel=0.05)
    assert stds_corrected[2] == pytest.approx(stds_corrected[0], rel=0.05)
    assert stds_uncorrected[2] < 0.45 * stds_uncorrected[0]


@pytest.mark.parametrize("bad_sigma", [np.nan, -0.01])
def test_anchor_sigma_sys_deg_validated_before_read_jdf(monkeypatch, bad_sigma):
    monkeypatch.setattr(processing, "read_jdf", lambda _: pytest.fail("Invalid anchor_sigma_sys_deg must fail first"))
    with pytest.raises(ValueError, match="anchor_sigma_sys_deg"):
        processing.process_1d("unused.jdf", {
            "lb_hz": 0.0, "nfft": 1024, "anchor_sigma_sys_deg": bad_sigma,
        })


def test_default_weighted_anchors_downweight_noise_and_bound_giant_peak_leverage(monkeypatch):
    rng = np.random.default_rng(77)
    n_acq, nfft, sw, obs, carrier = 8192, 16384, 4000.0, 500.0, 4.0
    t = np.arange(n_acq) / sw
    # 2 clean standards (1.0, 5.0 ppm, phase 0), 1 giant biased peak (3.0 ppm, +0.9 deg),
    # and 1 weak noisy peak (7.0 ppm) in scrambled config order.
    specs = [
        (1.0, 1.0, 0.0),
        (3.0, 80.0, np.deg2rad(0.9)),
        (5.0, 1.0, 0.0),
        (7.0, 0.025, np.deg2rad(-3.2)),
    ]
    fid = sum(
        amp * np.exp((-np.pi * 3.2 + 2j * np.pi * (c - carrier) * obs) * t + 1j * ph)
        for c, amp, ph in specs
    )
    fid = fid + 0.006 * (rng.normal(size=n_acq) + 1j * rng.normal(size=n_acq))
    data = JDFData({}, {"x_freq": obs * 1e6, "x_sweep": sw, "x_offset": carrier},
                   fid, {"mode": "1d_fid", "source_sha256": "synth_wls"})
    monkeypatch.setattr(processing, "read_jdf", lambda _: data)
    scrambled = [{"center": c, "width": 0.08, "max_rms": 0.35} for c in (7.0, 1.0, 5.0, 3.0)]

    base_cfg = {"skip": 0, "lb_hz": 0.3, "nfft": nfft, "anchors": scrambled}
    spec_default, _ = processing.process_1d("synthetic.jdf", base_cfg)
    spec_zero_floor, _ = processing.process_1d("synthetic.jdf", {**base_cfg, "anchor_sigma_sys_deg": 0.0})
    diag_wls = spec_default.metadata["diagnostics"]["anchors"]
    diag_zero = spec_zero_floor.metadata["diagnostics"]["anchors"]
    assert diag_wls["anchor_sigma_sys_deg"] == 0.3
    assert [a["center_ppm"] for a in diag_wls["sorted_anchors"]] == pytest.approx([1.0, 3.0, 5.0, 7.0], abs=1e-3)
    # Floor=0 lets the giant 3.0 ppm singlet take >98% weight; default floor=0.3 deg bounds its
    # leverage near ~1/3 while still strongly downweighting the noisy 7.0 ppm anchor.
    assert diag_zero["sorted_anchors"][1]["weight_fraction"] > 0.98
    assert diag_wls["sorted_anchors"][1]["weight_fraction"] < 0.40
    assert diag_wls["sorted_anchors"][3]["weight_fraction"] < 0.06

    # Compare default WLS against an unweighted line fit over the same anchor centers/phases.
    pos = np.array([a["center_ppm"] for a in diag_wls["sorted_anchors"]])
    ph = np.deg2rad([a["phase_deg"] for a in diag_wls["sorted_anchors"]])
    uni_line = np.polyfit(pos, ph, 1)
    err_uni_deg = abs(np.rad2deg(np.polyval(uni_line, 7.0)))
    err_wls_deg = abs(np.rad2deg(np.polyval(diag_wls["phase_line_rad_per_ppm"], 7.0)))
    assert err_wls_deg < 0.35 * err_uni_deg
    json.dumps(spec_default.metadata["diagnostics"], allow_nan=False)

    # Scale-free WLS under anchor_sigma_sys_deg=0.0: collapsed weights (including subnormal
    # x_var=5e-324) fail closed, while separated tiny/extreme-scale anchors keep full precision.
    true_slope = 0.05
    exact_anchors = [
        (3.0, 0.0),
        (4.0, true_slope),
        (1.0, true_slope * (1.0 - 3.0) + 0.06),
        (2.0, true_slope * (2.0 - 3.0) - 0.04),
    ]
    sub_fid = sum(
        np.exp((-np.pi * 2.5 + 2j * np.pi * (c - carrier) * obs) * t + 1j * ph)
        for c, ph in exact_anchors
    )
    sub_data = JDFData({}, {"x_freq": obs * 1e6, "x_sweep": sw, "x_offset": carrier},
                       sub_fid, {"mode": "1d_fid", "source_sha256": "synth_wls_sub"})
    monkeypatch.setattr(processing, "read_jdf", lambda _: sub_data)

    real_anchor = processing.fit_complex_anchor
    call_idx = [0]

    def subnormal_anchor(*args, **kwargs):
        rec, arrs = real_anchor(*args, **kwargs)
        k = call_idx[0]
        call_idx[0] += 1
        rec["center"], rec["phase_rad"] = exact_anchors[k]
        rec["phase_std_rad"] = subnormal_stds[k]
        rec["phase_std_deg"] = float(np.rad2deg(rec["phase_std_rad"]))
        return rec, arrs

    monkeypatch.setattr(processing, "fit_complex_anchor", subnormal_anchor)
    two_anchor_cfg = {
        "skip": 0, "lb_hz": 0.3, "nfft": nfft, "anchor_sigma_sys_deg": 0.0,
        "anchors": [{"center": 3.0, "width": 0.06}, {"center": 4.0, "width": 0.06}],
    }
    for collapsed_stds, err_match in (
        ([1e-161, 4.4], "collapsed onto one position"),
        ([1e-9, 4.4], "collapsed onto one position"),
        ([-0.1, 0.1], "full-rank"),
    ):
        call_idx[0] = 0
        subnormal_stds = collapsed_stds
        with pytest.raises(ValueError, match=err_match):
            processing.process_1d("synthetic.jdf", two_anchor_cfg)

    for pair_stds, expected_w in (
        ([1e-160, 2e-160], [0.8, 0.2]),
        ([1.6e-162, 2.2e-162], [2.2 ** 2 / (1.6 ** 2 + 2.2 ** 2), 1.6 ** 2 / (1.6 ** 2 + 2.2 ** 2)]),
        ([1e-200, 2e-200], [0.8, 0.2]),
        ([1e200, 2e200], [0.8, 0.2]),
    ):
        call_idx[0] = 0
        subnormal_stds = pair_stds
        spec_pair, _ = processing.process_1d("synthetic.jdf", two_anchor_cfg)
        diag_pair = spec_pair.metadata["diagnostics"]["anchors"]
        assert diag_pair["phase_line_rad_per_ppm"] == pytest.approx([true_slope, -3.0 * true_slope], rel=1e-12)
        assert [a["weight_fraction"] for a in diag_pair["sorted_anchors"]] == pytest.approx(expected_w, rel=1e-12)
        json.dumps(spec_pair.metadata["diagnostics"], allow_nan=False)

    call_idx[0] = 0
    subnormal_stds = [1e-160, 1e-160, 1e-2, 1e-2]
    four_anchor_cfg = {
        "skip": 0, "lb_hz": 0.3, "nfft": nfft, "anchor_sigma_sys_deg": 0.0,
        "anchors": [{"center": c, "width": 0.06} for c, _ in exact_anchors],
    }
    spec_sub, _ = processing.process_1d("synthetic.jdf", four_anchor_cfg)
    diag_sub = spec_sub.metadata["diagnostics"]["anchors"]
    assert diag_sub["phase_line_rad_per_ppm"] == pytest.approx([true_slope, -3.0 * true_slope], rel=1e-12)
    assert [a["weight_fraction"] for a in diag_sub["sorted_anchors"]] == pytest.approx([0.0, 0.0, 0.5, 0.5])
    json.dumps(spec_sub.metadata["diagnostics"], allow_nan=False)


@pytest.mark.parametrize("cal_nfft,target_nfft", [(4096, 4096), (4096, 8192), (4096, 8193), (4097, 8192)])
def test_locked_calibration_transfers_across_lb_and_even_odd_nfft(monkeypatch, cal_nfft, target_nfft):
    rng = np.random.default_rng(19)
    n_acq, sw, obs, carrier = 4096, 2000.0, 500.0, 3.5
    delay = 19.6875
    skip_int = int(np.ceil(delay))
    t = (np.arange(n_acq) - delay) / sw
    # Instrument axis is shifted by +0.25 ppm from target; third anchor is a smaller line
    # whose unlocked fit passes at lb_hz=0.3 but trips max_rms at lb_hz=0.0.
    peaks = [(2.25, 1.5), (3.55, 1.5), (4.85, 0.25)]
    p0_true_rad = -0.45
    slope_true_rad = 0.08  # rad per referenced ppm
    fid = sum(
        amp * np.exp((-np.pi * 2.2 + 2j * np.pi * (rc - carrier) * obs) * t
                     + 1j * (p0_true_rad + slope_true_rad * (rc - 0.25)))
        for rc, amp in peaks
    )
    noisy_fid = fid + 0.065 * (rng.normal(size=n_acq) + 1j * rng.normal(size=n_acq))
    noisy_fid[:skip_int] = -50.0 + 30.0j
    data = JDFData(
        {},
        {"x_freq": obs * 1e6, "x_sweep": sw, "x_offset": carrier,
         "digital_filter": "TRUE", "digital_filter_status": "Np"},
        noisy_fid,
        {"mode": "1d_fid", "source_sha256": "cal_sha_1", "source_filename": "synth.jdf",
         "digital_filter": {"delay_points": delay}},
    )
    monkeypatch.setattr(processing, "read_jdf", lambda _: data)
    unlocked_settings = {
        "skip": "digital_filter",
        "lb_hz": 0.3,
        "nfft": cal_nfft,
        "phase": {"method": "manual", "p0_deg": 25.0, "p1_deg": -140.0},
        "reference": {"center": 2.25, "width": 0.06, "target_ppm": 2.0, "max_rms": 0.042},
        "anchors": [
            {"center": 2.0, "width": 0.06, "max_rms": 0.042},
            {"center": 3.3, "width": 0.06, "max_rms": 0.042},
            {"center": 4.6, "width": 0.06, "max_rms": 0.042},
        ],
        "baseline": {"degree": 1, "regions": [[1.4, 1.7], [4.9, 5.15]]},
    }
    ref_spec, _ = processing.process_1d("synth.jdf", unlocked_settings)
    assert ref_spec.metadata["diagnostics"]["oversampling_factor"] == pytest.approx(cal_nfft / (n_acq - skip_int))
    cal = locked_calibration(ref_spec)
    assert set(cal) == CALIBRATION_KEYS
    assert cal["calibration_lb_hz"] == 0.3
    json.dumps(cal, allow_nan=False)

    # Cropping or mismatching spectrum.ppm vs settings.nfft is rejected by locked_calibration.
    bad_spec = processing.Spectrum1D(ref_spec.ppm[:-1], ref_spec.signal[:-1], ref_spec.obs_mhz, "1H", ref_spec.metadata)
    with pytest.raises(ValueError, match="nfft"):
        locked_calibration(bad_spec)

    # At lb_hz=0.0, unlocked processing trips max_rms=0.042 on the smaller 4.6 ppm anchor.
    with pytest.raises(ValueError, match="quality check"):
        processing.process_1d("synth.jdf", {**unlocked_settings, "lb_hz": 0.0, "nfft": target_nfft})

    # Same-lb / same-nfft replay matches unlocked bit-closely.
    if cal_nfft == target_nfft:
        same_spec, _ = processing.process_1d("synth.jdf", {
            "skip": "digital_filter",
            "lb_hz": 0.3,
            "nfft": target_nfft,
            "calibration": cal,
            "baseline": unlocked_settings["baseline"],
        })
        np.testing.assert_allclose(same_spec.ppm, ref_spec.ppm, atol=1e-13)
        np.testing.assert_allclose(same_spec.signal, ref_spec.signal, atol=1e-12)

    # Locked transfer to lb_hz=0.0 and target_nfft (with skip inherited from calibration) preserves peak centers and flat zero phase.
    locked_spec, locked_stages = processing.process_1d("synth.jdf", {
        "lb_hz": 0.0,
        "nfft": target_nfft,
        "calibration": cal,
        "baseline": unlocked_settings["baseline"],
    })
    assert {"initial_phased_complex", "referenced_ppm", "phase_refined_complex", "baseline_real"} <= set(locked_stages)
    assert locked_spec.metadata["diagnostics"]["oversampling_factor"] == pytest.approx(target_nfft / (n_acq - skip_int))
    assert locked_calibration(locked_spec) == cal
    for target_c in (2.0, 3.3, 4.6):
        rec, _ = fit_complex_anchor(locked_spec.ppm, locked_spec.signal, obs,
                                    {"center": target_c, "width": 0.06, "max_rms": 0.20})
        assert rec["center"] == pytest.approx(target_c, abs=5e-4)
        assert abs(np.rad2deg(rec["phase_rad"])) < 2.0


def test_locked_calibration_rejects_conflicts_and_mismatched_provenance(monkeypatch):
    valid_cal = {
        "source_sha256": "expected_sha",
        "skip": 20,
        "digital_filter": False,
        "nfft": 4096,
        "p0_deg": 10.0,
        "p1_deg": -20.0,
        "shift_ppm": 0.01,
        "phase_line_rad_per_ppm": [0.01, -0.02],
        "calibration_lb_hz": 0.3,
        "source": "test",
    }
    monkeypatch.setattr(processing, "read_jdf", lambda _: pytest.fail("Pre-read calibration checks must fail first"))
    for extra in [
        {"phase": {"method": "acme"}},
        {"reference": {"center": 0.0, "width": 0.05, "target_ppm": 0.0}},
        {"anchors": [{"center": 1.0, "width": 0.05}, {"center": 3.0, "width": 0.05}]},
    ]:
        with pytest.raises(ValueError, match="cannot be combined"):
            processing.process_1d("unused.jdf", {"skip": 20, "lb_hz": 0.0, "nfft": 4096, "calibration": valid_cal, **extra})
    with pytest.raises(ValueError, match="skip"):
        processing.process_1d("unused.jdf", {"skip": 19, "lb_hz": 0.0, "nfft": 4096, "calibration": valid_cal})
    with pytest.raises(ValueError, match="digital_filter"):
        processing.process_1d("unused.jdf", {"skip": "digital_filter", "lb_hz": 0.0, "nfft": 4096, "calibration": valid_cal})

    # Post-read provenance checks: mismatched source_sha256 or mismatched FIR skip.
    fid = np.ones(64, dtype=complex)
    wrong_sha = JDFData({}, {"x_freq": 500e6, "x_sweep": 2000.0, "x_offset": 4.0},
                        fid, {"mode": "1d_fid", "source_sha256": "other_sha"})
    monkeypatch.setattr(processing, "read_jdf", lambda _: wrong_sha)
    with pytest.raises(ValueError, match="source_sha256"):
        processing.process_1d("synth.jdf", {"skip": 20, "lb_hz": 0.0, "nfft": 128, "calibration": valid_cal})

    cal_dsp = {**valid_cal, "digital_filter": True, "skip": 20}
    wrong_fir = JDFData(
        {},
        {"x_freq": 500e6, "x_sweep": 2000.0, "x_offset": 4.0,
         "digital_filter": "TRUE", "digital_filter_status": "Np"},
        fid,
        {"mode": "1d_fid", "source_sha256": "expected_sha", "digital_filter": {"delay_points": 11.5}},
    )
    monkeypatch.setattr(processing, "read_jdf", lambda _: wrong_fir)
    with pytest.raises(ValueError, match="skip"):
        processing.process_1d("synth.jdf", {"skip": "digital_filter", "lb_hz": 0.0, "nfft": 128, "calibration": cal_dsp})


def test_locked_calibration_recovers_saved_spectra_without_digital_filter_phase():
    x = np.linspace(0.0, 8.0, 128)
    legacy_spec = processing.Spectrum1D(x, np.ones(128, dtype=complex), 500.0, "1H", {
        "source": {"source_sha256": "legacy_sha", "source_filename": "old.jdf"},
        "settings": {"skip": 19, "lb_hz": 0.25, "nfft": 128},
        "diagnostics": {
            "initial_phase": {"method": "acme", "p0_deg": 12.5, "p1_deg": -88.0},
            "reference": {"shift_ppm": -0.012, "source": "CHCl3"},
            "anchors": {"phase_line_rad_per_ppm": [0.02, -0.05]},
        },
    })
    cal = locked_calibration(legacy_spec)
    assert cal["skip"] == 19 and cal["digital_filter"] is False
    assert cal["shift_ppm"] == -0.012 and cal["phase_line_rad_per_ppm"] == [0.02, -0.05]

    incomplete = processing.Spectrum1D(x, np.ones(128, dtype=complex), 500.0, "1H", {
        "source": {"source_sha256": "legacy_sha"},
        "settings": {"skip": 19, "lb_hz": 0.25, "nfft": 128},
        "diagnostics": {},
    })
    with pytest.raises(ValueError, match="initial_phase"):
        locked_calibration(incomplete)

    cl047 = ROOT / "Analysis/CL-047/processing/spectrum.npz"
    if cl047.exists():
        from nmrtoolkit.storage import load_spectrum
        cal_047 = locked_calibration(load_spectrum(cl047))
        assert cal_047["skip"] == 19 and cal_047["digital_filter"] is False


def test_gbl_real_1d_digital_filter_shifts_acme_p1_and_preserves_carrier_phase():
    path = ROOT / "RawSpectra/CL-000-092426-gammalactone_PROTON-2-1.jdf"
    if not path.exists():
        pytest.skip("Project raw spectrum absent")
    spec_skip20, _ = processing.process_1d(path, {
        "skip": 20, "lb_hz": 0.3, "nfft": 65536, "phase": {"method": "acme"},
    })
    spec_dsp, _ = processing.process_1d(path, {
        "skip": "digital_filter", "lb_hz": 0.3, "nfft": 65536, "phase": {"method": "acme"},
    })
    dsp_diag = spec_dsp.metadata["diagnostics"]["digital_filter_phase"]
    assert dsp_diag["applied"] is True
    assert dsp_diag["delay_points"] == 19.6875
    assert dsp_diag["skipped_points"] == 20
    assert dsp_diag["p1_deg"] == -112.5
    ph20 = spec_skip20.metadata["diagnostics"]["initial_phase"]
    ph_dsp = spec_dsp.metadata["diagnostics"]["initial_phase"]
    assert ph_dsp["p1_deg"] - ph20["p1_deg"] == pytest.approx(112.5, abs=0.1)
    carrier_20 = ph20["p0_deg"] + 0.5 * ph20["p1_deg"]
    carrier_dsp = ph_dsp["p0_deg"] + 0.5 * ph_dsp["p1_deg"]
    assert carrier_dsp == pytest.approx(carrier_20, abs=0.1)
