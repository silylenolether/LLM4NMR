from copy import deepcopy
import numpy as np
import pytest
from scipy.fft import fft, fftshift

from nmrtoolkit import heteronuclear
from nmrtoolkit.reading import JDFData
from nmrtoolkit.storage import save_spectrum, load_spectrum


def synthetic_acquisition(kind, carrier=85.):
    grid, retained, skip = 32, 64, 4
    indices = np.sort(np.r_[0, np.random.default_rng(37).choice(np.arange(1, grid), 24, replace=False)])
    parameters = dict(x_sweep=640., y_sweep=3200., x_freq=500e6, y_freq=100e6,
                      x_offset=4., y_offset=carrier, x_sweep_clipped=600.,
                      multiplicity_edit="TRUE", multiplicity_edit_mode="up_down", pn_type="y",
                      long_range_j=8., delta=62.5, j_constant_min=128., j_constant_max=163.,
                      info={"delta": {"units": [("milli", 1, "second")]}})
    direct = np.exp(2j * np.pi * 5 * np.arange(retained + skip) / retained)
    indirect = np.exp(2j * np.pi * 4 * indices / grid)
    # Same physical carbon is encoded with opposite signs in the two HSQC echoes.
    echo0 = indirect[:, None] * direct
    echo1 = 2 * np.conj(indirect[:, None]) * direct * np.exp(.4j)
    signal = np.array([echo0, echo1]) if kind == "hsqc" else echo1
    return JDFData({}, parameters, signal, {"mode": kind + "_nus"}, indices, grid)


def settings():
    return dict(direct_skip=4, direct_nfft=128, indirect_nfft=64, iterations=60,
                reference=dict(proton_shift_ppm=.013, carbon_shift_ppm=.2,
                               source="Synthetic known proton/carbon frequencies"))


@pytest.mark.parametrize("carrier", [80., 85.])
def test_hsqc_echo_orientation_reference_and_retained_complex_data(monkeypatch, carrier):
    data = synthetic_acquisition("hsqc", carrier)
    original = data.signal.copy()
    monkeypatch.setattr(heteronuclear, "read_jdf", lambda path: data)
    spec, stages = heteronuclear.process_hsqc("synthetic.jdf", settings())
    assert list(spec.maps)[:3] == ["schedule_fft", "conservative", "sensitive"]
    assert len(spec.maps) == 9
    assert (spec.nucleus_x, spec.nucleus_y) == ("1H", "13C")
    for name, z in spec.maps.items():
        iy, ix = np.unravel_index(np.argmax(z), z.shape)
        assert spec.ppm_x[ix] == pytest.approx(4.113)
        assert spec.ppm_y[iy] == pytest.approx(carrier + 4.2)
        assert np.all(np.isfinite(z)) and np.all(z >= 0)
    for name in ("schedule_fft", "conservative", "sensitive"):
        expected = np.sqrt(spec.maps["echo0_" + name] * spec.maps["echo1_" + name])
        np.testing.assert_allclose(spec.maps[name], expected, rtol=2e-7)
    for echo in (0, 1):
        z = stages[f"echo{echo}_complex_unphased"]
        assert np.iscomplexobj(z)
        np.testing.assert_array_equal(np.abs(z), spec.maps[f"echo{echo}_sensitive"])
    np.testing.assert_array_equal(data.signal, original)
    np.testing.assert_array_equal(stages["schedule_indices"], data.indices)
    assert len(stages["full_direct_ppm"]) == 128
    assert spec.metadata["diagnostics"]["carbon_spectral_width_ppm"] == 32
    assert spec.metadata["diagnostics"]["native_f1_resolution_ppm"] == 1


def test_hmbc_negative_carbon_direction_crop_and_storage(monkeypatch, tmp_path):
    data = synthetic_acquisition("hmbc")
    monkeypatch.setattr(heteronuclear, "read_jdf", lambda path: data)
    config = settings()
    config["crop_ppm"] = [4.08, 4.15]
    spec, stages = heteronuclear.process_hmbc("synthetic.jdf", config)
    assert list(spec.maps) == ["schedule_fft", "conservative", "sensitive"]
    assert np.all(np.diff(spec.ppm_y) > 0)
    assert spec.ppm_x[0] >= 4.08 and spec.ppm_x[-1] <= 4.15
    assert len(stages["full_direct_ppm"]) > len(spec.ppm_x)
    for z in spec.maps.values():
        iy, ix = np.unravel_index(np.argmax(z), z.shape)
        assert spec.ppm_x[ix] == pytest.approx(4.113)
        assert spec.ppm_y[iy] == pytest.approx(89.2)
    assert spec.metadata["transfer_settings"]["long_range_j"] == 8.
    assert spec.metadata["transfer_units"]["delta"] == [("milli", 1, "second")]
    np.testing.assert_array_equal(stages["acquired_fid"], data.signal)
    destination = tmp_path / "hmbc.npz"
    save_spectrum(destination, spec)
    restored = load_spectrum(destination)
    for name in spec.maps:
        np.testing.assert_array_equal(restored.maps[name], spec.maps[name])
    assert restored.metadata["settings"] == config


@pytest.mark.parametrize("kind", ["hsqc", "hmbc"])
def test_reconstruction_matches_historical_threshold_and_magnitude_arithmetic(monkeypatch, kind):
    data = synthetic_acquisition(kind)
    monkeypatch.setattr(heteronuclear, "read_jdf", lambda path: data)
    spec, stages = getattr(heteronuclear, "process_" + kind)("synthetic.jdf", settings())
    prefix = "echo0_" if kind == "hsqc" else ""
    # Historical reconstructions used a Python float with complex64 acquired data.
    # NumPy float64 thresholds instead promote the solver's threshold arithmetic.
    time, _ = heteronuclear.fista_reconstruct(stages[prefix + "direct_transformed"],
                                             data.indices, data.original_grid, .004, 60)
    z = fftshift(fft(time * stages["indirect_window"][:, None],
                    n=len(spec.ppm_y), axis=0, workers=2), axes=0)
    # The original HSQC processor rounded complex values before magnitude;
    # HMBC retained the reconstructed complex precision until after magnitude.
    expected = np.abs(z.astype(np.complex64)) if kind == "hsqc" else np.abs(z)[::-1].astype(np.float32)
    np.testing.assert_array_equal(spec.maps[prefix + "conservative"], expected)


@pytest.mark.parametrize("kind,change,message", [
    ("hsqc", {"unexpected": True}, "Unknown"),
    ("hmbc", {"direct_lb_hz": 2}, "Unknown"),
    ("hsqc", {"indirect_nfft": 65}, "even"),
    ("hsqc", {"direct_lb_hz": -1}, "nonnegative"),
    ("hsqc", {"indirect_decay": np.inf}, "nonnegative"),
    ("hsqc", {"taper_fraction": 1.1}, "taper_fraction"),
    ("hmbc", {"iterations": 0}, "integer"),
    ("hsqc", {"thresholds": [.01, .01]}, "distinct"),
    ("hmbc", {"reference": {"source": "missing shifts"}}, "reference requires"),
    ("hsqc", {"reference": {"proton_shift_ppm": 0, "carbon_shift_ppm": 0, "source": ""}}, "reference.source"),
    ("hmbc", {"reference": {"proton_shift_ppm": np.nan, "carbon_shift_ppm": 0, "source": "test"}}, "finite"),
    ("hsqc", {"direct_skip": 67}, "retain"),
    ("hmbc", {"direct_nfft": 16}, "truncate"),
    ("hsqc", {"indirect_nfft": 16}, "truncate"),
    ("hmbc", {"crop_ppm": [1, 2]}, "referenced proton"),
    ("hsqc", {"crop_ppm": [4.113, 4.1131]}, "two direct points"),
])
def test_invalid_processing_settings_fail(monkeypatch, kind, change, message):
    data = synthetic_acquisition(kind)
    monkeypatch.setattr(heteronuclear, "read_jdf", lambda path: data)
    config = settings()
    config.update(deepcopy(change))
    with pytest.raises(ValueError, match=message):
        getattr(heteronuclear, "process_" + kind)("synthetic.jdf", config)


def test_processor_rejects_wrong_acquisition_and_missing_settings(monkeypatch):
    monkeypatch.setattr(heteronuclear, "read_jdf", lambda path: synthetic_acquisition("hmbc"))
    with pytest.raises(ValueError, match="validated raw HSQC"):
        heteronuclear.process_hsqc("wrong.jdf", settings())
    with pytest.raises(ValueError, match="Missing"):
        heteronuclear.process_hsqc("wrong.jdf", {})


def test_uniform_hsqc_without_phase_block_points_to_signed_processing(monkeypatch):
    data = synthetic_acquisition("hsqc")
    data.summary["mode"] = "hsqc_uniform"
    monkeypatch.setattr(heteronuclear, "read_jdf", lambda path: data)
    with pytest.raises(ValueError, match="phase block"):
        heteronuclear.process_hsqc("uniform.jdf", settings())
