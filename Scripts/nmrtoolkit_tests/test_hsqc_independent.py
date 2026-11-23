"""Independent hypercomplex tensor and NUS covariance challenges.

The oracle uses dense Fourier matrices, separate real quadratures, and no
processing helpers. This complements the physical Lorentzian tests.
"""
from copy import deepcopy

import numpy as np
import pytest

from nmrtoolkit import hsqc
from nmrtoolkit.cosy import fista_reconstruct
from nmrtoolkit.reading import JDFData


def _settings(nx=31, ny=25):
    return dict(direct_skip=0, direct_nfft=nx, indirect_nfft=ny,
                direct_lb_hz=0, indirect_decay=0, taper_fraction=0,
                first_point={"direct": 1, "indirect": 1},
                reference={"proton_shift_ppm": 0, "carbon_shift_ppm": 0,
                           "source": "synthetic carrier"},
                phase={"direct": {"p0_deg": 37, "p1_deg": -61},
                       "indirect": {"p0_deg": -23, "p1_deg": 83},
                       "source": "known synthetic rotations"})


def _matrix(nout, nin, phase):
    # Ascending centered frequency bins, including odd FFT lengths.
    f = np.arange(-(nout // 2), nout - nout // 2) / nout
    angle = (-2 * np.pi * f[:, None] * np.arange(nin)[None, :]
             + np.deg2rad(phase["p0_deg"] + phase["p1_deg"] * f[:, None]))
    return np.cos(angle), np.sin(angle)


def test_all_four_quadratures_against_dense_tensor_oracle(monkeypatch):
    rng = np.random.default_rng(918)
    n, m = 13, 17
    cr, ci, sr, si = rng.normal(size=(4, n, m))
    # Build vendor channels from four independent real arrays.
    raw = np.stack([(cr - si) + 1j * (ci + sr),
                    (ci - sr) - 1j * (cr + si)])
    original = raw.copy()
    data = JDFData({}, dict(x_sweep=5000, y_sweep=18000, x_freq=500e6,
                           y_freq=125e6, x_offset=4.5, y_offset=85), raw,
                   {"mode": "hsqc_uniform", "phase_sensitive_encoding": {"verified": True}},
                   np.arange(n), n)
    monkeypatch.setattr(hsqc, "read_jdf", lambda _: data)
    config = _settings()
    config_before = deepcopy(config)
    spectrum, stages = hsqc.process_phase_sensitive("tensor.jdf", config)
    r2, i2 = _matrix(config["direct_nfft"], m, config["phase"]["direct"])
    r1, i1 = _matrix(config["indirect_nfft"], n, config["phase"]["indirect"])
    cc = cr @ r2.T - ci @ i2.T
    sc = sr @ r2.T - si @ i2.T
    cd = cr @ i2.T + ci @ r2.T
    sd = sr @ i2.T + si @ r2.T
    expected_real = (r1 @ cc - i1 @ sc) + 1j * (r1 @ sc + i1 @ cc)
    expected_imag = (r1 @ cd - i1 @ sd) + 1j * (r1 @ sd + i1 @ cd)
    for name in ("schedule_fft", "conservative", "sensitive"):
        np.testing.assert_allclose(stages[name + "_f2_real_complex"], expected_real,
                                   rtol=2e-6, atol=2e-5)
        np.testing.assert_allclose(stages[name + "_f2_imag_complex"], expected_imag,
                                   rtol=2e-6, atol=2e-5)
        np.testing.assert_allclose(spectrum.maps[name], expected_real.real,
                                   rtol=2e-6, atol=2e-5)
    np.testing.assert_array_equal(data.signal, original)
    assert config == config_before


def test_joint_nus_is_covariant_under_frequency_dependent_phase_rotation():
    rng = np.random.default_rng(724)
    n, columns = 41, 7
    indices = np.sort(np.r_[0, rng.choice(np.arange(1, n), 25, replace=False)])
    # Include noisy signed/complex data and a zero column.
    measured = rng.normal(size=(len(indices), columns, 2)) + 1j * rng.normal(size=(len(indices), columns, 2))
    measured[:, -1] = 0
    theta = np.linspace(-2.3, 1.7, columns)
    c, s = np.cos(theta)[None, :], np.sin(theta)[None, :]
    rotated = np.stack([c * measured[..., 0] - s * measured[..., 1],
                        s * measured[..., 0] + c * measured[..., 1]], axis=-1)
    a, residual_a = fista_reconstruct(measured, indices, n, .03, 80)
    b, residual_b = fista_reconstruct(rotated, indices, n, .03, 80)
    expected = np.stack([c * a[..., 0] - s * a[..., 1],
                         s * a[..., 0] + c * a[..., 1]], axis=-1)
    # Single-precision iterative FFTs accumulate small rounding differences.
    np.testing.assert_allclose(b, expected, rtol=1e-4, atol=2e-5)
    assert residual_a == pytest.approx(residual_b, rel=1e-5, abs=1e-7)
    np.testing.assert_array_equal(a[:, -1], 0)
    negative, residual_negative = fista_reconstruct(-measured, indices, n, .03, 80)
    np.testing.assert_array_equal(negative, -a)
    assert residual_negative == residual_a
