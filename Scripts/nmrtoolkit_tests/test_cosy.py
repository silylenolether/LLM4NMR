import numpy as np
import pytest
from scipy.fft import fft, ifft
from nmrtoolkit.cosy import fista_reconstruct, find_reference_peak


def test_sparse_reconstruction_recovers_known_frequencies():
    n = 64
    expected = np.zeros((n, 2), complex)
    expected[7, 0], expected[22, 0], expected[18, 1] = 8, 3j, 5
    signal = ifft(expected, axis=0, norm="ortho")
    indices = np.sort(np.r_[0, np.random.default_rng(5).choice(np.arange(1, n), 39, replace=False)])
    reconstructed, residual = fista_reconstruct(signal[indices], indices, n, .001, 180)
    recovered = fft(reconstructed, axis=0, norm="ortho")
    assert np.argmax(abs(recovered[:, 0])) == 7
    assert np.argmax(abs(recovered[:, 1])) == 18
    assert np.linalg.norm(recovered-expected)/np.linalg.norm(expected) < .01
    assert residual < .01


def test_full_schedule_has_soft_threshold_solution_and_zeros_safe():
    n = 32
    spectrum = np.zeros((n, 1), complex)
    spectrum[3, 0] = 10
    acquired = ifft(spectrum, axis=0, norm="ortho")
    reconstructed, residual = fista_reconstruct(acquired, np.arange(n), n, .01, 20)
    assert fft(reconstructed, axis=0, norm="ortho")[3, 0] == pytest.approx(9.9, rel=1e-5)
    assert residual == pytest.approx(.01, rel=1e-4)
    zeros, error = fista_reconstruct(np.zeros((n, 1)), np.arange(n), n, .001, 10)
    assert np.all(zeros == 0) and error == 0


def test_reconstruction_schedule_and_reference_guards():
    with pytest.raises(ValueError, match="unique"):
        fista_reconstruct(np.ones((3, 1)), np.array([0, 1, 1]), 8, .001)
    x = np.linspace(8, 6, 1001)
    y = np.exp(-((x-7.26)/.01)**2)
    center, _ = find_reference_peak(x, y, 7.26, .1)
    assert center == pytest.approx(7.26, abs=1e-5)
    with pytest.raises(ValueError, match="boundary"):
        find_reference_peak(x, y, 7.34, .04)
