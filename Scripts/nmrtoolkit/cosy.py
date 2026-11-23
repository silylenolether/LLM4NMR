"""Audited JEOL magnitude COSY NUS, without imposed symmetry.

The sparse maps are processing alternatives, not evidence that every weak spot
is a real correlation. The schedule-expanded FFT is retained for comparison.
"""
from copy import deepcopy
import numpy as np
from scipy.fft import fft, ifft, fftshift, fftfreq
from ._common import crop_mask, integer, known_keys, nus_thresholds, passband, spectrometer
from .models import Spectrum2D
from .reading import read_jdf
from .storage import versions


def fista_reconstruct(acquired, indices, grid_size, threshold, iterations=180):
    """Complex L1 reconstruction with a measured-point least-squares objective.

    A unitary FFT makes the gradient Lipschitz constant one. Each F2 column gets
    lambda=threshold*max(abs(schedule_fft)); the returned residual is measured
    before the final F1 display window, not a confidence interval.
    Optional shape (increments, F2, 2) groups the two hypercomplex F2
    quadratures under one Euclidean shrinkage factor (group L1 penalty).
    This preserves covariance under F2 phase rotations and signed amplitudes.
    """
    acquired = np.asarray(acquired, dtype=np.complex64)
    indices = np.asarray(indices)
    grid_size = integer(grid_size, "grid_size", 2)
    iterations = integer(iterations, "iterations", 1)
    if (acquired.ndim not in (2, 3) or (acquired.ndim == 3 and acquired.shape[-1] != 2)
            or len(acquired) < 2 or not np.isfinite(acquired).all()
            or indices.shape != (len(acquired),) or not np.issubdtype(indices.dtype, np.integer)
            or len(np.unique(indices)) != len(indices) or indices.min() < 0
            or indices.max() >= grid_size):
        raise ValueError("Acquired rows must match unique, in-range integer schedule indices")
    if not np.isfinite(threshold) or not 0 < threshold < 1:
        raise ValueError("Reconstruction threshold fraction must be between zero and one")
    padded = np.zeros((grid_size, *acquired.shape[1:]), np.complex64)
    padded[indices] = acquired
    spectrum = fft(padded, axis=0, norm="ortho", workers=2)
    current = spectrum.copy()
    momentum = spectrum.copy()
    t = 1.
    def group_magnitude(values):
        if values.ndim == 3:
            return np.sqrt(np.sum(np.abs(values)**2, axis=-1, keepdims=True))
        return np.abs(values)
    lam = threshold * np.max(group_magnitude(spectrum), axis=0, keepdims=True)
    for _ in range(iterations):
        trial_time = ifft(momentum, axis=0, norm="ortho", workers=2)
        difference = np.zeros_like(trial_time)
        difference[indices] = trial_time[indices]-acquired
        step = momentum-fft(difference, axis=0, norm="ortho", workers=2)
        magnitude = group_magnitude(step)
        updated = step*np.maximum(1-lam/np.maximum(magnitude, 1e-30), 0)
        t_new = (1+np.sqrt(1+4*t*t))/2
        momentum = updated+(t-1)/t_new*(updated-current)
        current, t = updated, t_new
    reconstructed = ifft(current, axis=0, norm="ortho", workers=2)
    denominator = float(np.linalg.norm(acquired))
    residual = float(np.linalg.norm(reconstructed[indices]-acquired)/denominator) if denominator else 0.
    if not np.isfinite(reconstructed).all() or not np.isfinite(residual):
        raise ValueError("NUS reconstruction produced nonfinite values")
    return reconstructed, residual


def find_reference_peak(axis, magnitude, target, width):
    """Return (ppm, index) of the largest point within ``width`` of ``target``.

    The ppm is refined by a three-point parabola; the maximum must not lie on
    the edge of the search window. ``axis`` must be uniformly spaced.
    """
    if not np.isfinite([target, width]).all() or width <= 0:
        raise ValueError("Reference target/search width must be finite; width must be positive")
    selected = np.flatnonzero(np.abs(axis-target) < width)
    if len(selected) < 3:
        raise ValueError("Reference search window contains fewer than three points")
    k = int(selected[np.argmax(magnitude[selected])])
    if k in (selected[0], selected[-1]) or magnitude[k] <= 0:
        raise ValueError("Reference maximum is absent or lies on the search boundary")
    denominator = magnitude[k-1]-2*magnitude[k]+magnitude[k+1]
    adjustment = .5*(magnitude[k-1]-magnitude[k+1])/denominator if denominator else 0.
    return float(axis[k]+np.clip(adjustment, -1, 1)*(axis[1]-axis[0])), k


def process_cosy(path, settings):
    """Process only the validated two-section, listed-time proton COSY encoding."""
    known_keys(settings, {"direct_skip", "direct_nfft", "indirect_nfft", "iterations", "thresholds",
                          "crop_ppm", "reference", "reference_nfft"}, "COSY",
               required={"direct_skip", "direct_nfft", "indirect_nfft", "reference"})
    ref = known_keys(settings["reference"], {"target_ppm", "source", "search_width_ppm",
                                             "indirect_search_width_ppm"}, "COSY reference",
                     required={"target_ppm", "source"})
    if not isinstance(ref["source"], str) or not ref["source"].strip():
        raise ValueError("COSY reference.source must describe the solvent or referenced companion 1D")
    # Validated COSY runs used float64 thresholds, so FISTA iterates in complex128.
    thresholds = [np.float64(t) for t in nus_thresholds(settings.get("thresholds", [.004, .001]))]
    data = read_jdf(path)
    if data.summary["mode"] != "cosy_nus":
        raise ValueError("process_cosy requires a validated raw magnitude COSY NUS acquisition")
    p = data.parameters
    skip = integer(settings["direct_skip"], "direct_skip")
    nx = integer(settings["direct_nfft"], "direct_nfft", 2)
    ny = integer(settings["indirect_nfft"], "indirect_nfft", 2)
    iterations = integer(settings.get("iterations", 180), "iterations", 1)
    n = data.original_grid
    if data.signal.shape[1]-skip < 2 or nx < data.signal.shape[1]-skip or ny < n:
        raise ValueError("Skip/FFT sizes must retain at least two direct points and never truncate either axis")
    swx, swy, obsx, obsy, ox, oy = spectrometer(p)
    target = float(ref["target_ppm"])
    fid = data.signal[:, skip:].astype(np.complex64)
    direct_window = np.sin(np.pi*np.arange(fid.shape[1])/(fid.shape[1]-1)).astype(np.float32)
    direct = fftshift(fft(fid*direct_window, n=nx, axis=1, workers=2), axes=1)
    xraw = ox+fftshift(fftfreq(nx, 1/swx))/obsx
    xcenter, column = find_reference_peak(xraw, np.mean(np.abs(direct), axis=0), target,
                                          float(ref.get("search_width_ppm", .07)))
    nref = integer(settings.get("reference_nfft", max(16384, ny, n)), "reference_nfft", n)
    time_column = np.zeros(n, np.complex64)
    time_column[data.indices] = direct[:, column]
    indirect_projection = np.abs(fftshift(fft(time_column, n=nref)))
    # This validated magnitude COSY acquisition has opposite F1 and F2 signs.
    yref = oy-fftshift(fftfreq(nref, 1/swy))/obsy
    ycenter, _ = find_reference_peak(yref, indirect_projection, target,
                                     float(ref.get("indirect_search_width_ppm", .10)))
    dx, dy = target-xcenter, target-ycenter
    x = xraw+dx
    selected = crop_mask(x, settings.get("crop_ppm"))
    x = x[selected]
    acquired = direct[:, selected].astype(np.complex64)
    y = (oy-fftshift(fftfreq(ny, 1/swy))/obsy+dy)[::-1]
    indirect_window = np.sin(np.pi*np.arange(n)/(n-1)).astype(np.float32)
    def magnitude_map(time):
        return np.abs(fftshift(fft(time*indirect_window[:, None], n=ny, axis=0,
                                  workers=2), axes=0))[::-1].astype(np.float32)
    expanded = np.zeros((n, len(x)), np.complex64)
    expanded[data.indices] = acquired
    maps = {"schedule_fft": magnitude_map(expanded)}
    stages = {"acquired_fid": data.signal, "schedule_indices": data.indices,
              "direct_ppm": x, "direct_transformed": acquired,
              "reference_F1_ppm": yref, "reference_F1_magnitude": indirect_projection}
    checks = {}
    for name, threshold in zip(["conservative", "sensitive"], thresholds):
        reconstructed, residual = fista_reconstruct(acquired, data.indices, n, threshold, iterations)
        maps[name] = magnitude_map(reconstructed)
        stages[f"{name}_reconstructed_time"] = reconstructed
        checks[name] = dict(threshold_fraction=float(threshold), iterations=iterations,
                            measured_data_relative_residual=residual)
    metadata = dict(source=data.summary, settings=deepcopy(settings), versions=versions(),
                    diagnostics=dict(reference=dict(target_ppm=target, source=ref["source"],
                                                     direct_shift_ppm=dx, indirect_shift_ppm=dy,
                                                     direct_observed_ppm=xcenter, indirect_observed_ppm=ycenter),
                                     reconstruction=checks, schedule_indices=data.indices.tolist(),
                                     native_f1_resolution_ppm=swy/n/obsy,
                                     native_f2_resolution_ppm=swx/fid.shape[1]/obsx),
                    processing="Sine windows; direct FFT; schedule expansion; two complex L1 FISTA alternatives; magnitude F1 FFT; no symmetrization",
                    intensity_units="magnitude arbitrary units",
                    caution="Threshold agreement is a robustness check, not independent experimental confirmation; weak correlations need artifact review")
    if (band := passband(p, obsx, dx)) is not None:
        metadata["diagnostics"]["direct_filter_passband_ppm"] = band
    return Spectrum2D(x, y, maps, obsx, obsy, "1H", "1H", metadata), stages
