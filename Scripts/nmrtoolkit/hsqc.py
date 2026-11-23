"""Phase-sensitive JEOL edited P/N HSQC. See Docs/nmrtoolkit/HSQC_THEORY.md.

Complex numbers in the raw channels describe F2 quadrature, not F1 quadrature.
They must be converted before a phase-sensitive indirect Fourier transform.
"""
from copy import deepcopy
import numpy as np
from scipy.fft import fft, fftshift, fftfreq

from ._common import crop_mask, end_taper, integer, known_keys, nus_thresholds, passband, spectrometer
from .cosy import fista_reconstruct
from .models import Spectrum2D
from .reading import read_jdf
from .storage import versions


def pn_to_hypercomplex(channels):
    """JEOL hsqc.jxp: P=section0-i*section1, N=i*(section2-i*section3).

    The nested 0/90-degree carbon pulse phases require the +i rotation of N.
    Return cosine and sine F1 channels, each still complex along F2.
    No positivity, peak identity, conjugation of raw FIDs, or TPPI is imposed.
    """
    a = np.asarray(channels)
    if a.ndim != 3 or a.shape[0] != 2 or not np.isfinite(a).all():
        raise ValueError("P/N channels must be finite with shape (2, increments, direct points)")
    p, n = a[0], 1j * a[1]
    return (p + n) / 2, (p - n) / (2j)


def phase_vector(size, config):
    """exp(+i*(p0+p1*f/SW)); p0 is at carrier, p1 spans the full sweep.

    Use unreferenced FFT bin fractions, so cropping and ppm reference changes
    cannot move the phase pivot. This differs from the 1D index/N convention.
    """
    known_keys(config, {"p0_deg", "p1_deg"}, "HSQC axis phase",
               required={"p0_deg", "p1_deg"})
    p0, p1 = float(config["p0_deg"]), float(config["p1_deg"])
    if not np.isfinite([p0, p1]).all():
        raise ValueError("HSQC phase angles must be finite")
    return np.exp(1j * np.deg2rad(p0 + p1 * fftshift(fftfreq(size))))


def process_phase_sensitive(path, settings):
    """Reconstruct signed absorption maps with all four quadratures retained.

    Phase corrections are explicit and acquisition-specific. A positive
    calibration reference fixes the otherwise arbitrary overall sign.
    The legacy magnitude processor is available through process_hsqc without
    a phase block; existing recipes retain their numerical meaning.
    """
    known_keys(settings, {"direct_skip", "direct_nfft", "indirect_nfft", "reference",
                          "thresholds", "iterations", "crop_ppm", "direct_lb_hz",
                          "indirect_decay", "taper_fraction", "phase", "first_point"},
               "phase-sensitive HSQC", required={"direct_skip", "direct_nfft",
               "indirect_nfft", "reference", "phase"})
    phase = known_keys(settings["phase"], {"direct", "indirect", "source"}, "HSQC phase",
                       required={"direct", "indirect", "source"})
    if not isinstance(phase["source"], str) or not phase["source"].strip():
        raise ValueError("HSQC phase.source must identify the calibration and independent checks")
    automatic_delay = settings["direct_skip"] == "digital_filter"
    if isinstance(settings["direct_skip"], str) and not automatic_delay:
        raise ValueError("direct_skip must be a nonnegative integer or 'digital_filter'")
    skip = None if automatic_delay else integer(settings["direct_skip"], "direct_skip")
    nx = integer(settings["direct_nfft"], "direct_nfft", 2)
    ny = integer(settings["indirect_nfft"], "indirect_nfft", 2)
    iterations = integer(settings.get("iterations", 180), "iterations", 1)
    thresholds = nus_thresholds(settings.get("thresholds", [.004, .001]))
    px, py = phase_vector(nx, phase["direct"]), phase_vector(ny, phase["indirect"])
    ref = known_keys(settings["reference"], {"proton_shift_ppm", "carbon_shift_ppm", "source"},
                     "HSQC reference", required={"proton_shift_ppm", "carbon_shift_ppm", "source"})
    dx, dy = float(ref["proton_shift_ppm"]), float(ref["carbon_shift_ppm"])
    if not np.isfinite([dx, dy]).all() or not isinstance(ref["source"], str) or not ref["source"].strip():
        raise ValueError("HSQC reference requires finite shifts and a source")
    lb = float(settings.get("direct_lb_hz", 2.))
    decay = float(settings.get("indirect_decay", .2))
    taper = float(settings.get("taper_fraction", .2))
    first = known_keys(settings.get("first_point", {"direct": .5, "indirect": .5}),
                       {"direct", "indirect"}, "HSQC first_point", required={"direct", "indirect"})
    fx, fy = float(first["direct"]), float(first["indirect"])
    if (not np.isfinite([lb, decay, taper, fx, fy]).all() or lb < 0 or decay < 0
            or not 0 <= taper <= 1 or not 0 <= fx <= 1 or not 0 <= fy <= 1):
        raise ValueError("HSQC windows require nonnegative decay, taper and first-point weights in [0,1]")

    data = read_jdf(path)
    if data.summary["mode"] not in {"hsqc_nus", "hsqc_uniform"}:
        raise ValueError("Phase-sensitive processing requires a validated raw JEOL P/N HSQC")
    if not data.summary.get("phase_sensitive_encoding", {}).get("verified", False):
        raise ValueError("Embedded HSQC pulse program does not establish the validated P/N phase convention")
    p, n = data.parameters, data.original_grid
    delay_record = {"applied": False, "basis": "Explicit skip; phase.direct includes the total remaining phase"}
    if automatic_delay:
        if p.get("digital_filter") != "TRUE" or p.get("digital_filter_status") != "Np":
            raise ValueError("Automatic FIR compensation requires active digital_filter=TRUE and audited status Np")
        delay = data.summary.get("digital_filter", {}).get("delay_points")
        if delay is None or not np.isfinite(delay) or delay < 0:
            raise ValueError("direct_skip=digital_filter requires valid raw FIR delay metadata")
        skip = int(np.ceil(delay))
        dsp_p1 = 360 * (delay - skip)
        px *= np.exp(1j * np.deg2rad(dsp_p1 * fftshift(fftfreq(nx))))
        delay_record = dict(applied=True, delay_points=delay, skipped_points=skip,
                            p1_deg=dsp_p1, basis="Raw FIR metadata; phase.direct is the residual correction")
    retained = data.signal.shape[-1] - skip
    if retained < 2 or nx < retained or ny < n:
        raise ValueError("Skip/FFT sizes must retain at least two direct points and never truncate either axis")
    swx, swy, obsx, obsy, ox, oy = spectrometer(p)
    full_x = ox + fftshift(fftfreq(nx, 1 / swx)) / obsx + dx
    y = oy + fftshift(fftfreq(ny, 1 / swy)) / obsy + dy
    selected = crop_mask(full_x, settings.get("crop_ppm"))
    x = full_x[selected]
    wx = np.exp(-np.pi * lb * np.arange(retained) / swx) * end_taper(retained, taper)
    wx[0] *= fx
    wy = np.exp(-np.pi * decay * np.arange(n) / n) * end_taper(n, taper)
    wy[0] *= fy
    c, s = pn_to_hypercomplex(data.signal[:, :, skip:])
    c = (fftshift(fft(c * wx, n=nx, axis=1, workers=2), axes=1) * px)[:, selected]
    s = (fftshift(fft(s * wx, n=nx, axis=1, workers=2), axes=1) * px)[:, selected]
    # The two independent imaginary units cannot be collapsed by fft2().
    acquired = (c.real + 1j * s.real).astype(np.complex64)
    companion = (c.imag + 1j * s.imag).astype(np.complex64)
    stages = dict(acquired_fid=data.signal, schedule_indices=data.indices,
                  full_direct_ppm=full_x, direct_ppm=x, indirect_ppm=y,
                  direct_window=wx, indirect_window=wy,
                  cosine_direct_phased=c, sine_direct_phased=s,
                  f1_acquired=acquired, f1_f2_imag_acquired=companion)
    maps, checks = {}, {}
    measured = np.stack([acquired, companion], axis=-1)
    # A fully sampled grid needs no inference: all three maps are the grid FFT.
    uniform = len(data.indices) == n
    for name, threshold in zip(("schedule_fft", "conservative", "sensitive"), (None, *thresholds)):
        reconstructed = threshold is not None and not uniform
        if reconstructed:
            time, residual = fista_reconstruct(measured, data.indices, n, threshold, iterations)
        else:
            time = np.zeros((n, len(x), 2), np.complex64)
            time[data.indices] = measured
            residual = 0.
        checks[name] = dict(reconstructed=reconstructed, measured_data_relative_residual=residual,
            threshold_fraction=threshold if reconstructed else None,
            iterations=iterations if reconstructed else 0,
            penalty="Group L1 over both complex F2 quadratures; no positivity constraint" if reconstructed else None)
        quadratures = []
        for k, component in enumerate(("f2_real", "f2_imag")):
            z = fftshift(fft(time[:, :, k] * wy[:, None], n=ny, axis=0, workers=2), axes=0) * py[:, None]
            quadratures.append(z)
            # Retain all hypercomplex frequency components, including F1 dispersion.
            stages[name + "_" + component + "_complex"] = z.astype(np.complex64)
        maps[name] = quadratures[0].real.astype(np.float32)
        # Quadrature norm is only a phase-invariant diagnostic, not a signed map.
        maps["quadrature_norm_" + name] = np.sqrt(np.abs(quadratures[0])**2 + np.abs(quadratures[1])**2).astype(np.float32)
    # Keep the three signed maps first in the viewer.
    maps = {**{k: maps[k] for k in ("schedule_fft", "conservative", "sensitive")},
            **{k: v for k, v in maps.items() if k.startswith("quadrature_norm_")}}
    diagnostics = dict(reference=deepcopy(ref), phase=deepcopy(phase), digital_filter_phase=delay_record,
        sampling="uniform" if uniform else "nonuniform", reconstruction=checks,
        native_f2_resolution_ppm=swx / retained / obsx, native_f1_resolution_ppm=swy / n / obsy,
        schedule_indices=data.indices.tolist(), maximum_acquired_t1_s=float(np.max(data.indices) / swy),
        nominal_grid_t1_s=n / swy,
        carbon_spectral_width_ppm=swy / obsy, carbon_axis_limits_ppm=[float(y[0]), float(y[-1])],
        carbon_carrier_ppm=oy + dy,
        carbon_folding="Signals outside this periodic F1 window can fold by its spectral width",
        windows=dict(direct_lb_hz=lb, indirect_decay=decay, taper_fraction=taper, first_point=deepcopy(first),
                     indirect_definition="exp(-pi * indirect_decay * grid_index / grid_size)"))
    if (band := passband(p, obsx, dx)) is not None:
        diagnostics["direct_filter_passband_ppm"] = band
    transfer = {k: p[k] for k in ("multiplicity_edit", "multiplicity_edit_mode", "pn_type",
                                  "edit_multiplier", "j_constant") if k in p}
    transfer_units = {k: p["info"][k]["units"] for k in transfer
                      if k in p.get("info", {}) and "units" in p["info"][k]}
    metadata = dict(source=data.summary, settings=deepcopy(settings), versions=versions(),
        diagnostics=diagnostics, intensity_units="signed absorption arbitrary units",
        processing="JEOL P/N to cosine/sine; phased F2; complex F1 NUS; phased absorption",
        phase_convention="exp(+i*(p0_deg+p1_deg*f/SW)); carrier pivot; before cropping/referencing",
        transfer_settings=transfer, transfer_units=transfer_units,
        map_kinds={k: "quadrature norm" if k.startswith("quadrature_norm_") else "signed absorption" for k in maps},
        caution="Global sign follows the stated phase calibration. Edited CH/CH3 and CH2 have opposite signs; transfer imperfections and overlaps require local review. NUS alternatives are not independent experiments; crosspeak volumes are not qNMR.")
    return Spectrum2D(x, y, maps, obsx, obsy, "1H", "13C", metadata), stages
