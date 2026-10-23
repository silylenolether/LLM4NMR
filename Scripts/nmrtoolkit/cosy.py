"""Audited JEOL magnitude COSY NUS, without imposed symmetry.

The sparse maps are processing alternatives, not evidence that every weak spot
is a real correlation. The schedule-expanded FFT is retained for comparison.
"""
from copy import deepcopy
import numpy as np
from scipy.fft import fft, ifft, fftshift, fftfreq
from .models import Spectrum2D
from .reading import read_jdf
from .processing import _integer
from .storage import versions


def fista_reconstruct(acquired, indices, grid_size, threshold, iterations=180):
    """Complex L1 reconstruction with a measured-point least-squares objective.

    A unitary FFT makes the gradient Lipschitz constant one. Each F2 column gets
    lambda=threshold*max(abs(schedule_fft)); the returned residual is measured
    before the final F1 display window, not a confidence interval.
    """
    acquired = np.asarray(acquired, dtype=np.complex64)
    indices = np.asarray(indices)
    grid_size = _integer(grid_size, "grid_size", 2)
    iterations = _integer(iterations, "iterations", 1)
    if (acquired.ndim != 2 or len(acquired) < 2 or not np.isfinite(acquired).all()
            or indices.shape != (len(acquired),) or not np.issubdtype(indices.dtype, np.integer)
            or len(np.unique(indices)) != len(indices) or indices.min() < 0
            or indices.max() >= grid_size):
        raise ValueError("Acquired rows must match unique, in-range integer schedule indices")
    if not np.isfinite(threshold) or not 0 < threshold < 1:
        raise ValueError("Reconstruction threshold fraction must be between zero and one")
    padded = np.zeros((grid_size, acquired.shape[1]), np.complex64)
    padded[indices] = acquired
    spectrum = fft(padded, axis=0, norm="ortho", workers=2)
    current = spectrum.copy()
    momentum = spectrum.copy()
    t = 1.
    lam = threshold * np.max(np.abs(spectrum), axis=0, keepdims=True)
    for _ in range(iterations):
        trial_time = ifft(momentum, axis=0, norm="ortho", workers=2)
        difference = np.zeros_like(trial_time)
        difference[indices] = trial_time[indices]-acquired
        step = momentum-fft(difference, axis=0, norm="ortho", workers=2)
        magnitude = np.abs(step)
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


def _reference_peak(axis, magnitude, target, width):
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
    allowed = {"direct_skip", "direct_nfft", "indirect_nfft", "iterations", "thresholds",
               "crop_ppm", "reference", "reference_nfft"}
    if unknown := set(settings)-allowed:
        raise ValueError(f"Unknown COSY settings: {sorted(unknown)}")
    data = read_jdf(path)
    if data.summary["mode"] != "cosy_nus":
        raise ValueError("process_cosy requires a validated raw magnitude COSY NUS acquisition")
    p = data.parameters
    skip = _integer(settings["direct_skip"], "direct_skip")
    nx = _integer(settings["direct_nfft"], "direct_nfft", 2)
    ny = _integer(settings["indirect_nfft"], "indirect_nfft", 2)
    iterations = _integer(settings.get("iterations", 180), "iterations", 1)
    n = data.original_grid
    if data.signal.shape[1]-skip < 2 or nx < data.signal.shape[1]-skip or ny < n:
        raise ValueError("Skip/FFT sizes must retain at least two direct points and never truncate either axis")
    swx, swy = float(p["x_sweep"]), float(p["y_sweep"])
    obsx, obsy = float(p["x_freq"])/1e6, float(p["y_freq"])/1e6
    if not np.isfinite([swx, swy, obsx, obsy]).all() or min(swx, swy, obsx, obsy) <= 0:
        raise ValueError("COSY sweep widths and observation frequencies must be positive")
    thresholds = np.asarray(settings.get("thresholds", [.004, .001]), dtype=float)
    if thresholds.shape != (2,) or not np.isfinite(thresholds).all() or not np.all((thresholds > 0) & (thresholds < 1)) or thresholds[0] == thresholds[1]:
        raise ValueError("Supply two distinct threshold fractions between zero and one")
    thresholds = sorted(thresholds, reverse=True)
    ref = settings["reference"]
    if not isinstance(ref.get("source"), str) or not ref["source"].strip():
        raise ValueError("COSY reference.source must describe the solvent or referenced companion 1D")
    target = float(ref["target_ppm"])
    fid = data.signal[:, skip:].astype(np.complex64)
    direct_window = np.sin(np.pi*np.arange(fid.shape[1])/(fid.shape[1]-1)).astype(np.float32)
    direct = fftshift(fft(fid*direct_window, n=nx, axis=1, workers=2), axes=1)
    xraw = float(p["x_offset"])+fftshift(fftfreq(nx, 1/swx))/obsx
    xcenter, column = _reference_peak(xraw, np.mean(np.abs(direct), axis=0), target,
                                       float(ref.get("search_width_ppm", .07)))
    nref = _integer(settings.get("reference_nfft", max(16384, ny, n)), "reference_nfft", n)
    time_column = np.zeros(n, np.complex64)
    time_column[data.indices] = direct[:, column]
    indirect_projection = np.abs(fftshift(fft(time_column, n=nref)))
    # This validated magnitude COSY acquisition has opposite F1 and F2 signs.
    yref = float(p["y_offset"])-fftshift(fftfreq(nref, 1/swy))/obsy
    ycenter, _ = _reference_peak(yref, indirect_projection, target,
                                  float(ref.get("indirect_search_width_ppm", .10)))
    dx, dy = target-xcenter, target-ycenter
    x = xraw+dx
    crop = settings.get("crop_ppm", [float(x[0]), float(x[-1])])
    if len(crop) != 2 or not np.isfinite(crop).all() or not x[0] <= crop[0] < crop[1] <= x[-1]:
        raise ValueError("crop_ppm must be increasing bounds inside the referenced direct axis")
    selected = (x >= crop[0]) & (x <= crop[1])
    if np.count_nonzero(selected) < 2:
        raise ValueError("COSY crop contains fewer than two direct points")
    x = x[selected]
    acquired = direct[:, selected].astype(np.complex64)
    y = (float(p["y_offset"])-fftshift(fftfreq(ny, 1/swy))/obsy+dy)[::-1]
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
    if "x_sweep_clipped" in p:
        half = float(p["x_sweep_clipped"])/obsx/2
        metadata["diagnostics"]["direct_filter_passband_ppm"] = [p["x_offset"]-half+dx, p["x_offset"]+half+dx]
    return Spectrum2D(x, y, maps, obsx, obsy, "1H", "1H", metadata), stages
