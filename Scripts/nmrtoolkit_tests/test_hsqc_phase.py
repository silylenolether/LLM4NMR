"""Analytic signal tests independent of the processor's FFT implementation."""
from copy import deepcopy
import json
import numpy as np
import pytest

from nmrtoolkit import hsqc
from nmrtoolkit.cosy import fista_reconstruct
from nmrtoolkit.heteronuclear import process_hsqc
from nmrtoolkit.reading import JDFData
from nmrtoolkit.storage import save_spectrum, load_spectrum


def fixture(indices=None):
    n1, n2 = 32, 64
    t1, t2 = np.arange(n1), np.arange(n2)
    # Off-bin frequencies, both edit signs, distinct widths, nonzero phases.
    peaks = [(1., -7.31, 10.27, .09, .07), (-.8, 8.23, -12.41, .13, .11)]
    ph1, ph2 = .31, -.72
    p, n = np.zeros((2, n1, n2), complex)
    for amp, f1, f2, r1, r2 in peaks:
        q = amp * np.exp(-r1*t1[:, None]-r2*t2) * np.exp(1j*(2*np.pi*f2*t2/n2+ph2))
        p += q * np.exp(1j*(2*np.pi*f1*t1[:, None]/n1+ph1))
        n += -1j*q * np.exp(-1j*(2*np.pi*f1*t1[:, None]/n1+ph1))
    idx = np.arange(n1) if indices is None else indices
    data = JDFData({}, dict(x_sweep=640., y_sweep=3200., x_freq=500e6,
        y_freq=100e6, x_offset=4., y_offset=80., multiplicity_edit="TRUE"),
        np.stack([p[idx], n[idx]]), dict(mode="hsqc_uniform" if len(idx)==n1 else "hsqc_nus",
        phase_sensitive_encoding={"verified": True}), idx, n1)
    settings = dict(direct_skip=0, direct_nfft=128, indirect_nfft=96,
        direct_lb_hz=0., indirect_decay=0., taper_fraction=0., iterations=100,
        reference=dict(proton_shift_ppm=.01, carbon_shift_ppm=.3, source="Synthetic"),
        phase=dict(direct=dict(p0_deg=-np.rad2deg(ph2), p1_deg=0.),
                   indirect=dict(p0_deg=-np.rad2deg(ph1), p1_deg=0.),
                   source="Independent analytic known phases; both signs are test inputs"))
    return data, settings, peaks


def analytic_transform(frequency, acquired, nfft, decay):
    # Direct exponential sums, not the implementation FFT, include the declared
    # half-weight at t=0 and the entire finite acquisition (incl truncation).
    t = np.arange(acquired)
    freq = (np.arange(nfft)-nfft//2)/nfft
    w = np.exp(-decay*t)
    w[0] *= .5
    return np.sum(w * np.exp(2j*np.pi*(frequency/acquired-freq[:, None])*t), axis=1)


def test_signed_off_grid_absorption_and_all_quadratures(monkeypatch, tmp_path):
    data, settings, peaks = fixture()
    original = data.signal.copy()
    monkeypatch.setattr(hsqc, "read_jdf", lambda _: data)
    spec, stages = process_hsqc("synthetic", settings)
    expected_r, expected_i = np.zeros((2, 96, 128), complex)
    for amp, f1, f2, r1, r2 in peaks:
        a = analytic_transform(f1, 32, 96, r1)
        b = analytic_transform(f2, 64, 128, r2)
        expected_r += amp*a[:, None]*b.real
        expected_i += amp*a[:, None]*b.imag
    np.testing.assert_allclose(stages["schedule_fft_f2_real_complex"], expected_r, rtol=2e-5, atol=2e-6)
    np.testing.assert_allclose(stages["schedule_fft_f2_imag_complex"], expected_i, rtol=2e-5, atol=2e-6)
    for name in ("schedule_fft", "conservative", "sensitive"):
        np.testing.assert_allclose(spec.maps[name], expected_r.real, rtol=2e-5, atol=2e-6)
        assert spec.maps[name].min() < -10 and spec.maps[name].max() > 10
    diagnostics = spec.metadata["diagnostics"]
    assert diagnostics["sampling"] == "uniform"
    # A fully sampled grid is never described as a thresholded reconstruction.
    assert all(v["iterations"] == 0 and v["threshold_fraction"] is None and v["penalty"] is None
               and not v["reconstructed"] for v in diagnostics["reconstruction"].values())
    np.testing.assert_array_equal(data.signal, original)
    save_spectrum(tmp_path/"signed.npz", spec)
    loaded = load_spectrum(tmp_path/"signed.npz")
    for name in spec.maps:
        np.testing.assert_array_equal(loaded.maps[name], spec.maps[name])


def test_phase_pivot_survives_cropping_and_reference_changes(monkeypatch):
    data, settings, _ = fixture()
    monkeypatch.setattr(hsqc, "read_jdf", lambda _: data)
    settings["phase"]["direct"]["p1_deg"] = 137.
    settings["phase"]["indirect"]["p1_deg"] = -57.
    full, _ = process_hsqc("synthetic", settings)
    settings["crop_ppm"] = [3.6, 4.3]
    cropped, _ = process_hsqc("synthetic", settings)
    mask = (full.ppm_x >= 3.6) & (full.ppm_x <= 4.3)
    for name in full.maps:
        np.testing.assert_array_equal(cropped.maps[name], full.maps[name][:, mask])
    del settings["crop_ppm"]
    settings["reference"].update(proton_shift_ppm=2., carbon_shift_ppm=9.)
    shifted, _ = process_hsqc("synthetic", settings)
    for name in full.maps:
        np.testing.assert_array_equal(shifted.maps[name], full.maps[name])


def test_group_fista_preserves_phase_rotation_and_negative_amplitudes():
    rng = np.random.default_rng(91)
    idx = np.sort(np.r_[0, rng.choice(np.arange(1, 64), 45, replace=False)])
    t = np.arange(64)
    z = np.zeros((64, 3, 2), complex)
    z[:, 0, 0] = np.exp(2j*np.pi*7*t/64)-.7*np.exp(-2j*np.pi*11*t/64)
    z[:, 1, 1] = .9*np.exp(2j*np.pi*13*t/64)
    z[:, 2] = z[:, 0]
    angle = .83
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    first, residual = fista_reconstruct(z[idx], idx, 64, .001, 180)
    second, residual2 = fista_reconstruct(z[idx] @ rot, idx, 64, .001, 180)
    np.testing.assert_allclose(second, first @ rot, atol=2e-6, rtol=2e-5)
    assert residual == pytest.approx(residual2, abs=1e-7)
    # Fourier coefficients independently estimated by direct inner products.
    coefficients = np.exp(-2j*np.pi*np.array([7, -11])[:, None]*t/64) @ first[:, 0, 0] / 64
    assert coefficients[0].real > .97 and coefficients[1].real < -.67
    assert np.max(abs(coefficients.imag)) < .002


def test_nus_signed_peaks_coordinates_and_reconstruction_residual(monkeypatch):
    idx = np.sort(np.r_[0, np.random.default_rng(13).choice(np.arange(1,32), 25, replace=False)])
    data, settings, peaks = fixture(idx)
    monkeypatch.setattr(hsqc, "read_jdf", lambda _: data)
    spec, _ = process_hsqc("synthetic", settings)
    for amp, f1, f2, _, _ in peaks:
        x, y = 4.01+f2*10/500, 80.3+f1
        ix = np.flatnonzero(abs(spec.ppm_x-x)<.04)
        iy = np.flatnonzero(abs(spec.ppm_y-y)<.7)
        for name in ("schedule_fft", "conservative", "sensitive"):
            box = spec.maps[name][np.ix_(iy, ix)]
            row, col = np.unravel_index(np.argmax(abs(box)), box.shape)
            assert np.sign(box[row,col]) == np.sign(amp)
            assert abs(spec.ppm_x[ix[col]]-x) < .011
            assert abs(spec.ppm_y[iy[row]]-y) < .34
    checks = spec.metadata["diagnostics"]["reconstruction"]
    assert checks["sensitive"]["measured_data_relative_residual"] < .01
    assert not checks["schedule_fft"]["reconstructed"] and checks["schedule_fft"]["threshold_fraction"] is None
    assert [checks[k]["threshold_fraction"] for k in ("conservative", "sensitive")] == [.004, .001]
    assert all(checks[k]["reconstructed"] and checks[k]["iterations"] == 100 for k in ("conservative", "sensitive"))


def test_nus_uses_physical_indices_not_acquired_row_order(monkeypatch):
    idx = np.array([0, 1, 3, 4, 6, 8, 9, 10, 12, 14, 17, 19, 20, 23, 25, 28, 30])
    data, settings, _ = fixture(idx)
    monkeypatch.setattr(hsqc, "read_jdf", lambda _: data)
    original, _ = process_hsqc("synthetic", settings)
    permutation = np.random.default_rng(84).permutation(len(idx))
    data.signal = data.signal[:, permutation]
    data.indices = data.indices[permutation]
    reordered, _ = process_hsqc("synthetic", settings)
    for name in original.maps:
        np.testing.assert_array_equal(reordered.maps[name], original.maps[name])


@pytest.mark.parametrize("change,error", [
    ({"phase": {"direct":{}, "indirect":{}, "source":""}}, "phase.source"),
    ({"first_point":{"direct":-1,"indirect":.5}}, "weights"),
    ({"unknown":1}, "Unknown"),
    ({"direct_nfft":4}, "truncate"),
    ({"phase": {"direct":{"p0_deg":np.nan,"p1_deg":0}, "indirect":{},"source":"x"}}, "finite"),
])
def test_invalid_signed_settings(monkeypatch, change, error):
    data, settings, _ = fixture()
    monkeypatch.setattr(hsqc, "read_jdf", lambda _: data)
    settings.update(deepcopy(change))
    with pytest.raises(ValueError, match=error):
        process_hsqc("synthetic", settings)


def test_unverified_pulse_convention_is_rejected(monkeypatch):
    data, settings, _ = fixture()
    data.summary["phase_sensitive_encoding"]["verified"] = False
    monkeypatch.setattr(hsqc, "read_jdf", lambda _: data)
    with pytest.raises(ValueError, match="pulse program"):
        process_hsqc("synthetic", settings)


def test_metadata_filter_delay_matches_explicit_total_phase(monkeypatch):
    data, settings, _ = fixture()
    data.summary["digital_filter"] = {"delay_points": 2.6875}
    data.parameters.update(digital_filter="TRUE", digital_filter_status="Np")
    monkeypatch.setattr(hsqc, "read_jdf", lambda _: data)
    settings["direct_skip"] = "digital_filter"
    automatic, _ = process_hsqc("synthetic", settings)
    settings["direct_skip"] = 3
    settings["phase"]["direct"]["p1_deg"] = 360*(2.6875-3)
    explicit, _ = process_hsqc("synthetic", settings)
    for name in automatic.maps:
        np.testing.assert_allclose(automatic.maps[name], explicit.maps[name], atol=2e-6)
    settings["direct_skip"] = "digital_filter"
    del data.summary["digital_filter"]
    with pytest.raises(ValueError, match="FIR delay"):
        process_hsqc("synthetic", settings)
    data.summary["digital_filter"] = {"delay_points": 2.6875}
    data.parameters["digital_filter"] = "FALSE"
    with pytest.raises(ValueError, match="active digital_filter"):
        process_hsqc("synthetic", settings)


def test_signed_cli_recipe_exports_quadratures_and_negative_map(monkeypatch, tmp_path):
    from nmrtoolkit import reading
    from nmrtoolkit.cli import run_processing
    data, settings, _ = fixture()
    monkeypatch.setattr(hsqc, "read_jdf", lambda _: data)
    monkeypatch.setattr(reading, "inspect_jdf", lambda _: data.summary)
    recipe = tmp_path / "recipe.json"
    recipe.write_text(json.dumps(dict(source="raw.jdf", mode="hsqc", processing=settings,
        plot_options=dict(map_name="sensitive", contour_fraction=.05))))
    folder = run_processing(recipe, tmp_path/"run")
    spectrum = load_spectrum(folder/"spectrum.npz")
    assert spectrum.maps["sensitive"].min() < -10
    assert spectrum.metadata["intensity_units"] == "signed absorption arbitrary units"
    with np.load(folder/"intermediates.npz") as stages:
        assert np.iscomplexobj(stages["sensitive_f2_real_complex"])
        assert np.iscomplexobj(stages["sensitive_f2_imag_complex"])
    assert (folder/"completed.json").exists() and (folder/"overview.png").stat().st_size > 1000
