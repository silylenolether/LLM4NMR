"""Audited JEOL NUS HSQC echo magnitudes and HMBC magnitude processing.

Legacy HSQC retains both P/N echoes separately and their geometric-mean
magnitudes; it does not implement an absorptive, multiplicity-edited
reconstruction. A recipe ``phase`` block selects the signed path in hsqc.py.
"""
from copy import deepcopy
import numpy as np
from scipy.fft import fft, fftshift, fftfreq

from ._common import crop_mask, end_taper, integer, known_keys, nus_thresholds, passband, spectrometer
from .cosy import fista_reconstruct
from .hsqc import process_phase_sensitive
from .models import Spectrum2D
from .reading import read_jdf
from .storage import versions

# Historical private name, still imported by local validation scripts.
_taper = end_taper


def _process(path, settings, kind):
    hsqc = kind == "hsqc"
    allowed = {"direct_skip", "direct_nfft", "indirect_nfft", "reference",
               "thresholds", "iterations", "crop_ppm"}
    if hsqc:
        allowed |= {"direct_lb_hz", "indirect_decay", "taper_fraction"}
    known_keys(settings, allowed, kind.upper(),
               required={"direct_skip", "direct_nfft", "indirect_nfft", "reference"})
    skip = integer(settings["direct_skip"], "direct_skip")
    nx = integer(settings["direct_nfft"], "direct_nfft", 2)
    ny = integer(settings["indirect_nfft"], "indirect_nfft", 2)
    if hsqc and ny % 2:
        raise ValueError("HSQC indirect_nfft must be even for the validated echo reflection")
    iterations = integer(settings.get("iterations", 180), "iterations", 1)
    # Python floats retain the audited float32 FISTA threshold arithmetic.
    thresholds = nus_thresholds(settings.get("thresholds", [.004, .001]))
    ref = settings["reference"]
    ref_keys = {"proton_shift_ppm", "carbon_shift_ppm", "source"}
    if not isinstance(ref, dict) or set(ref) != ref_keys:
        raise ValueError("reference requires proton_shift_ppm, carbon_shift_ppm and source")
    if not isinstance(ref["source"], str) or not ref["source"].strip():
        raise ValueError("reference.source must describe the chosen H/C reference")
    dx, dy = float(ref["proton_shift_ppm"]), float(ref["carbon_shift_ppm"])
    if not np.isfinite([dx, dy]).all():
        raise ValueError("Reference shifts must be finite ppm values")
    if hsqc:
        lb = float(settings.get("direct_lb_hz", 2.))
        decay = float(settings.get("indirect_decay", .2))
        taper = float(settings.get("taper_fraction", .2))
        if not np.isfinite([lb, decay, taper]).all() or lb < 0 or decay < 0 or not 0 <= taper <= 1:
            raise ValueError("HSQC broadening/decay must be nonnegative and taper_fraction between zero and one")

    data = read_jdf(path)
    if hsqc and data.summary["mode"] == "hsqc_uniform":
        raise ValueError("Uniformly sampled HSQC is supported only by signed processing; "
                         "add a calibrated phase block (see Docs/nmrtoolkit/HSQC_PROCESSING.md)")
    if data.summary["mode"] != kind + "_nus":
        raise ValueError(f"process_{kind} requires a validated raw {kind.upper()} NUS acquisition")
    p = data.parameters
    n = integer(data.original_grid, "original_grid", 2)
    retained = data.signal.shape[-1] - skip
    if retained < 2 or nx < retained or ny < n:
        raise ValueError("Skip/FFT sizes must retain at least two direct points and never truncate either axis")
    swx, swy, obsx, obsy, ox, oy = spectrometer(p)
    x = ox + fftshift(fftfreq(nx, 1 / swx)) / obsx + dx
    selected = crop_mask(x, settings.get("crop_ppm"))
    full_x = x
    x = x[selected]
    if hsqc:
        time = np.arange(retained) / swx
        wx = np.exp(-np.pi * lb * time) * end_taper(retained, taper)
        wy = np.exp(-np.pi * decay * np.arange(n) / n) * end_taper(n, taper)
        y = oy + fftshift(fftfreq(ny, 1 / swy)) / obsy + dy
        echo_fids = data.signal
        windows = dict(direct_lb_hz=lb, indirect_decay=decay, taper_fraction=taper,
                       indirect_definition="exp(-pi * indirect_decay * grid_index / grid_size)")
    else:
        # Match the audited double-precision direct transform before complex64 storage.
        wx = np.sin(np.pi * np.arange(retained) / (retained - 1))
        wy = np.sin(np.pi * np.arange(n) / (n - 1)).astype(np.float32)
        y = (oy - fftshift(fftfreq(ny, 1 / swy)) / obsy + dy)[::-1]
        echo_fids = [data.signal]
        windows = dict(direct="sine over retained acquired points", indirect="sine over physical grid")
    stages = {"acquired_fid": data.signal, "schedule_indices": data.indices,
              "full_direct_ppm": full_x, "direct_ppm": x, "indirect_ppm": y,
              "direct_window": wx, "indirect_window": wy}
    maps, checks = {}, {}
    names = ("schedule_fft", "conservative", "sensitive")
    for echo, fid in enumerate(echo_fids):
        direct = fftshift(fft(fid[:, skip:] * wx, n=nx, axis=1, workers=2), axes=1)
        acquired = direct[:, selected].astype(np.complex64)
        prefix = f"echo{echo}_" if hsqc else ""
        stages[prefix + "direct_transformed"] = acquired
        expanded = np.zeros((n, len(x)), np.complex64)
        expanded[data.indices] = acquired
        for name, threshold in zip(names, [None, *thresholds]):
            if threshold is None:
                reconstructed = expanded
            else:
                reconstructed, residual = fista_reconstruct(acquired, data.indices, n, threshold, iterations)
                checks[prefix + name] = dict(threshold_fraction=float(threshold), iterations=iterations,
                                             measured_data_relative_residual=residual)
            z = fftshift(fft(reconstructed * wy[:, None], n=ny, axis=0, workers=2), axes=0)
            if hsqc:
                z = z.astype(np.complex64)
                if echo:
                    # Reflect centered Fourier bins, preserving the even-grid Nyquist bin.
                    z = z[(-np.arange(ny)) % ny]
                maps[prefix + name] = np.abs(z).astype(np.float32)
            else:
                # Preserve audited magnitude-before-reversal arithmetic as well as orientation.
                maps[name] = np.abs(z)[::-1].astype(np.float32)
                z = z[::-1]
            if name == "sensitive":
                stages[prefix + "complex_unphased"] = z
    if hsqc:
        combined = {name: np.sqrt(maps["echo0_" + name] * maps["echo1_" + name]) for name in names}
        maps = {**combined, **maps}
    diagnostics = dict(reference=deepcopy(ref), reconstruction=checks,
                       native_f2_resolution_ppm=swx / retained / obsx,
                       native_f1_resolution_ppm=swy / n / obsy,
                       carbon_spectral_width_ppm=swy / obsy,
                       carbon_axis_limits_ppm=[float(y[0]), float(y[-1])],
                       carbon_carrier_ppm=oy + dy,
                       carbon_folding="Signals outside this periodic F1 window can fold by its spectral width",
                       schedule_indices=data.indices.tolist(),
                       maximum_acquired_t1_s=float(np.max(data.indices) / swy),
                       nominal_grid_t1_s=n / swy, windows=windows)
    if (band := passband(p, obsx, dx)) is not None:
        diagnostics["direct_filter_passband_ppm"] = band
    transfer_keys = ("multiplicity_edit", "multiplicity_edit_mode", "pn_type", "j_constant",
                     "long_range_j", "delta", "j_constant_min", "j_constant_max")
    transfer = {key: p[key] for key in transfer_keys if key in p}
    transfer_units = {key: p["info"][key]["units"] for key in transfer
                      if key in p.get("info", {}) and "units" in p["info"][key]}
    metadata = dict(source=data.summary, settings=deepcopy(settings), diagnostics=diagnostics,
                    versions=versions(), transfer_settings=transfer, transfer_units=transfer_units,
                    intensity_units="magnitude arbitrary units",
                    processing=("Separate P/N echoes; F1 echo1 reflection; geometric-mean magnitudes"
                                if hsqc else "Sine windows; negative F1 frequency direction; magnitude"),
                    caution="Unsymmetrized magnitudes; no edited multiplicity or quantitative crosspeak volumes. "
                            "Echoes and reconstruction alternatives are checks within one acquisition.")
    return Spectrum2D(x, y, maps, obsx, obsy, "1H", "13C", metadata), stages


def process_hsqc(path, settings):
    """Process edited P/N HSQC; a phase block selects signed absorption.

    Recipes without a phase block retain the historical magnitude processing.
    """
    if "phase" in settings:
        return process_phase_sensitive(path, settings)
    return _process(path, settings, "hsqc")


def process_hmbc(path, settings):
    """Process the audited two-plane JEOL proton/carbon HMBC NUS encoding."""
    return _process(path, settings, "hmbc")
