import json
import numpy as np
import pytest

from nmrtoolkit import apodization
from nmrtoolkit.apodization import compare_apodization
from nmrtoolkit.reading import JDFData


def _synthetic_mixture_jdf():
    rng = np.random.default_rng(19)
    n_acq, sw, obs, carrier = 4096, 2000.0, 500.0, 3.5
    delay = 19.6875
    skip_int = int(np.ceil(delay))
    t = (np.arange(n_acq) - delay) / sw
    # Instrument axis is +0.25 ppm above target; smaller 4.85->4.60 ppm anchor
    # passes max_rms=0.042 at lb_hz>=0.3 Hz, while lb_hz=0.0 Hz trips max_rms.
    peaks = [(2.25, 1.5), (3.55, 1.5), (4.85, 0.25)]
    p0_true = -0.45
    slope_true = 0.08
    fid = sum(
        amp * np.exp((-np.pi * 2.2 + 2j * np.pi * (rc - carrier) * obs) * t
                     + 1j * (p0_true + slope_true * (rc - 0.25)))
        for rc, amp in peaks
    )
    noisy = fid + 0.065 * (rng.normal(size=n_acq) + 1j * rng.normal(size=n_acq))
    noisy[:skip_int] = -50.0 + 30.0j
    data = JDFData(
        {},
        {"x_freq": obs * 1e6, "x_sweep": sw, "x_offset": carrier,
         "digital_filter": "TRUE", "digital_filter_status": "Np"},
        noisy,
        {"mode": "1d_fid", "source_sha256": "apod_sha_1", "source_filename": "synth.jdf",
         "digital_filter": {"delay_points": delay}},
    )
    proc = {
        "skip": "digital_filter",
        "lb_hz": 0.3,
        "nfft": 8192,
        "phase": {"method": "manual", "p0_deg": 25.0, "p1_deg": -140.0},
        "reference": {"center": 2.25, "width": 0.06, "target_ppm": 2.0, "max_rms": 0.042},
        "anchors": [
            {"center": 2.0, "width": 0.06, "max_rms": 0.042},
            {"center": 3.3, "width": 0.06, "max_rms": 0.042},
            {"center": 4.6, "width": 0.06, "max_rms": 0.042},
        ],
        "baseline": {"degree": 1, "regions": [[1.4, 1.7], [4.9, 5.15]]},
    }
    meas = {
        "peaks": {"noise_regions": [[1.45, 1.65], [4.95, 5.15]], "snr": 8},
        "integrals": [
            {"label": "ref", "region": [1.92, 2.08], "baseline_regions": [[1.75, 1.85], [2.15, 2.25]], "protons": 3},
            {"label": "analyte", "region": [3.22, 3.38], "baseline_regions": [[3.05, 3.15], [3.45, 3.55]], "protons": 3},
        ],
        "normalization": {"reference": "ref", "protons": 3},
        "fits": [{
            "label": "analyte_fit",
            "region": [3.22, 3.38],
            "components": [{"label": "analyte", "center_ppm": 3.3, "fwhm_hz": 2.5}],
        }],
    }
    return data, proc, meas


def test_compare_apodization_locked_vs_unlocked_and_rephase_check(monkeypatch):
    data, proc, meas = _synthetic_mixture_jdf()
    reads = []

    def fake_read(path):
        reads.append(path)
        return data

    monkeypatch.setattr(apodization, "read_jdf", fake_read)

    # Unlocked fails on lb_hz=0.0 because the minor anchor trips max_rms.
    with pytest.raises(ValueError, match="quality check"):
        compare_apodization("synth.jdf", proc, [0.0, 0.3, 0.6], lock_calibration=False)
    assert len(reads) == 1

    # Locked succeeds across all broadenings in one read, and check_rephase records the 0.0 Hz failure without raising.
    res = compare_apodization(
        "synth.jdf",
        proc,
        [0.0, 0.3, 0.6],
        measurement_settings=meas,
        reference_lb_hz=0.3,
        lock_calibration=True,
        check_rephase=True,
    )
    assert len(reads) == 2
    assert res["locked"] is True
    assert res["reference_lb_hz"] == 0.3
    assert res["lb_hz_values"] == [0.0, 0.3, 0.6]
    assert res["calibration"]["calibration_lb_hz"] == 0.3
    json.dumps(res["rows"], allow_nan=False)

    r0, r3, r6 = res["rows"]
    assert r0["rephase_check"]["passed"] is False
    assert "quality check" in r0["rephase_check"]["error"]
    assert r3["rephase_check"] == {"passed": True, "shift_diff_hz": 0.0, "max_phase_diff_deg": 0.0}
    assert r6["rephase_check"]["passed"] is True
    assert abs(r6["rephase_check"]["shift_diff_hz"]) < 0.25
    assert r6["rephase_check"]["max_phase_diff_deg"] < 1.5

    # Broadening attenuates noise and peak height while widening FWHM and conserving relative area.
    assert r0["noise_std_mad"] > r3["noise_std_mad"] > r6["noise_std_mad"] > 0
    assert r0["integrals"]["analyte"]["fwhm_apparent_hz"] < r3["integrals"]["analyte"]["fwhm_apparent_hz"] < r6["integrals"]["analyte"]["fwhm_apparent_hz"]
    assert r0["integrals"]["analyte"]["height_above_baseline"] > r3["integrals"]["analyte"]["height_above_baseline"] > r6["integrals"]["analyte"]["height_above_baseline"]
    assert r0["integrals"]["analyte"]["normalized_H"] == pytest.approx(3.0, rel=0.05)
    assert r6["integrals"]["analyte"]["normalized_H"] == pytest.approx(3.0, rel=0.05)
    assert r0["fits"]["analyte_fit"]["converged"] and r6["fits"]["analyte_fit"]["converged"]
    c0 = r0["fits"]["analyte_fit"]["components"]["analyte"]
    c6 = r6["fits"]["analyte_fit"]["components"]["analyte"]
    assert c6["fwhm_hz"] - c0["fwhm_hz"] == pytest.approx(0.6, abs=0.15)
    assert c0["height_to_noise"] is not None and c6["height_to_noise"] is not None

    # Unlocked comparison succeeds on broadenings where anchors pass quality checks.
    unlocked = compare_apodization("synth.jdf", proc, [0.3, 0.6], lock_calibration=False)
    assert unlocked["locked"] is False
    assert unlocked["calibration"] is None
    assert unlocked["reference_lb_hz"] is None


def test_valley_to_peak_resolves_close_doublet_at_zero_lb_and_merges_at_half_hz(monkeypatch):
    rng = np.random.default_rng(42)
    n_acq, sw, obs, carrier = 8192, 1000.0, 500.0, 3.7
    t = np.arange(n_acq) / sw
    # Two equal lines separated by 0.75 Hz with intrinsic FWHM = 0.90 Hz:
    # Sparrow merge limit is sqrt(3) * 0.75 = 1.299 Hz, so lb=0.0 Hz (FWHM 0.90 Hz)
    # resolves two peaks and lb=0.5 Hz (FWHM 1.40 Hz) merges into a single peak.
    sep_hz = 0.75
    fwhm0_hz = 0.90
    c_mid = 3.73
    freqs = [(c_mid - 0.5 * sep_hz / obs - carrier) * obs,
             (c_mid + 0.5 * sep_hz / obs - carrier) * obs]
    fid = sum(np.exp((-np.pi * fwhm0_hz + 2j * np.pi * f) * t) for f in freqs)
    # Add an isolated singlet at 3.50 ppm to verify apparent FWHM linearly tracks fwhm0 + lb.
    fid += 1.5 * np.exp((-np.pi * 1.0 + 2j * np.pi * (3.50 - carrier) * obs) * t)
    fid += 0.0015 * (rng.normal(size=n_acq) + 1j * rng.normal(size=n_acq))
    data = JDFData(
        {},
        {"x_freq": obs * 1e6, "x_sweep": sw, "x_offset": carrier},
        fid,
        {"mode": "1d_fid", "source_sha256": "doublet_sha"},
    )
    monkeypatch.setattr(apodization, "read_jdf", lambda _: data)

    proc = {"skip": 0, "lb_hz": 0.2, "nfft": 32768}
    meas = {
        "peaks": {"noise_regions": [[3.1, 3.3], [4.0, 4.2]], "snr": 8},
        "integrals": [{
            "label": "singlet",
            "region": [3.46, 3.54],
            "baseline_regions": [[3.38, 3.43], [3.57, 3.62]],
        }],
    }
    res_regions = [{
        "label": "close_doublet",
        "region": [3.72, 3.74],
        "baseline_regions": [[3.69, 3.71], [3.75, 3.77]],
    }]
    out = compare_apodization(
        "doublet.jdf",
        proc,
        [0.0, 0.2, 0.5],
        measurement_settings=meas,
        resolution_regions=res_regions,
    )
    r0, r2, r5 = out["rows"]
    d0 = r0["resolution"]["close_doublet"]
    d2 = r2["resolution"]["close_doublet"]
    d5 = r5["resolution"]["close_doublet"]

    assert d0["peak_count"] == 2
    assert d0["ambiguous_extra_maxima"] is False
    assert 0.85 < d0["valley_to_peak"] < 0.97
    assert d0["dip_depth_to_noise"] > 5.0
    assert d2["peak_count"] == 2
    assert d0["valley_to_peak"] < d2["valley_to_peak"] < 1.0
    assert d5["peak_count"] == 1
    assert d5["valley_to_peak"] is None
    assert d5["dip_depth_to_noise"] is None

    assert r0["integrals"]["singlet"]["fwhm_apparent_hz"] == pytest.approx(1.0, abs=0.03)
    assert r2["integrals"]["singlet"]["fwhm_apparent_hz"] == pytest.approx(1.2, abs=0.03)
    assert r5["integrals"]["singlet"]["fwhm_apparent_hz"] == pytest.approx(1.5, abs=0.03)


def test_compare_apodization_validates_settings_before_reading_jdf(monkeypatch):
    monkeypatch.setattr(apodization, "read_jdf", lambda _: pytest.fail("Invalid inputs must fail before read_jdf"))
    valid_proc = {"skip": 20, "lb_hz": 0.3, "nfft": 1024}

    for bad_lbs in [[], [0.0, 0.0], [-0.1], [True], "0.3", [np.nan]]:
        with pytest.raises(ValueError, match="lb_hz"):
            compare_apodization("unused.jdf", valid_proc, bad_lbs)

    with pytest.raises(ValueError, match="check_rephase"):
        compare_apodization("unused.jdf", valid_proc, [0.0, 0.3], lock_calibration=False, check_rephase=True)

    with pytest.raises(ValueError, match="calibration"):
        compare_apodization("unused.jdf", {**valid_proc, "calibration": {
            "source_sha256": "s", "skip": 20, "digital_filter": False, "nfft": 1024,
            "p0_deg": 0.0, "p1_deg": 0.0, "shift_ppm": 0.0, "phase_line_rad_per_ppm": None,
            "calibration_lb_hz": 0.3, "source": "x",
        }}, [0.0, 0.3])

    with pytest.raises(ValueError, match="Unknown measurement"):
        compare_apodization("unused.jdf", valid_proc, [0.0, 0.3], measurement_settings={"bad": 1})

    with pytest.raises(ValueError, match="Unknown resolution_region"):
        compare_apodization("unused.jdf", valid_proc, [0.0, 0.3],
                            resolution_regions=[{"label": "r1", "region": [1.0, 2.0], "extra": 1}])

    with pytest.raises(ValueError, match="unique"):
        compare_apodization("unused.jdf", valid_proc, [0.0, 0.3],
                            resolution_regions=[{"label": "dup", "region": [1.0, 2.0]},
                                                {"label": "dup", "region": [2.0, 3.0]}])
