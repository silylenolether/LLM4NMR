"""1D exponential apodization comparison with locked calibration by default."""
import numpy as np
from scipy.signal import find_peaks

from ._common import known_keys, ppm_range
from .measurements import (COMPONENT_KEYS, FIT_KEYS, INTEGRAL_KEYS, MEASUREMENT_KEYS,
                           PEAK_KEYS, _mask, flank_baseline, included_segments, measure)
from .processing import (_nonnegative_float, _process_1d_loaded,
                         _validate_processing_settings, locked_calibration)
from .reading import read_jdf

RESOLUTION_KEYS = {"label", "region", "baseline_regions", "min_prominence", "min_distance_hz"}


def _validate_inputs(processing_settings, lb_hz_values, measurement_settings,
                     reference_lb_hz, lock_calibration, check_rephase, resolution_regions):
    _validate_processing_settings(processing_settings)
    if "calibration" in processing_settings:
        raise ValueError("compare_apodization manages calibration; omit 'calibration' from processing_settings")
    if not isinstance(lock_calibration, (bool, np.bool_)) or not isinstance(check_rephase, (bool, np.bool_)):
        raise ValueError("lock_calibration and check_rephase must be booleans")
    if check_rephase and not lock_calibration:
        raise ValueError("check_rephase requires lock_calibration=True")
    if isinstance(lb_hz_values, (str, bytes)):
        raise ValueError("lb_hz_values must be a sequence of numbers")
    lbs = [_nonnegative_float(v, "lb_hz") for v in lb_hz_values]
    if not lbs or len(set(lbs)) != len(lbs):
        raise ValueError("lb_hz_values must be a nonempty sequence of distinct nonnegative numbers")
    checked_ref = _nonnegative_float(
        processing_settings["lb_hz"] if reference_lb_hz is None else reference_lb_hz, "reference_lb_hz"
    )
    ref_lb = checked_ref if lock_calibration else None
    if measurement_settings is not None:
        known_keys(measurement_settings, MEASUREMENT_KEYS, "measurement")
        if measurement_settings.get("peaks") is not None:
            known_keys(measurement_settings["peaks"], PEAK_KEYS, "peaks")
        for item in measurement_settings.get("integrals", []):
            known_keys(item, INTEGRAL_KEYS, "integral", required={"label", "region", "baseline_regions"})
        if measurement_settings.get("normalization") is not None:
            known_keys(measurement_settings["normalization"], {"reference", "protons"},
                       "normalization", required={"reference"})
        for item in measurement_settings.get("couplings", []):
            known_keys(item, {"label", "peaks_ppm"}, "coupling", required={"peaks_ppm"})
        seen_fits, fits = set(), measurement_settings.get("fits", [])
        for idx, fit in enumerate(fits):
            known_keys(fit, FIT_KEYS, "fit", required={"region", "components"})
            flabel = fit.get("label", f"fit_{idx + 1}" if len(fits) > 1 else "fit")
            if not isinstance(flabel, str) or not flabel.strip() or flabel in seen_fits:
                raise ValueError("Fit labels must be unique nonempty strings")
            seen_fits.add(flabel)
            for comp in fit["components"]:
                known_keys(comp, COMPONENT_KEYS, "fit component", required={"label", "center_ppm"})
    seen_res = set()
    for entry in resolution_regions or []:
        known_keys(entry, RESOLUTION_KEYS, "resolution_region", required={"label", "region"})
        rlabel = entry["label"]
        if not isinstance(rlabel, str) or not rlabel.strip() or rlabel in seen_res:
            raise ValueError("Resolution region labels must be unique nonempty strings")
        seen_res.add(rlabel)
        if entry.get("min_prominence") is not None:
            _nonnegative_float(entry["min_prominence"], "min_prominence")
        if entry.get("min_distance_hz") is not None:
            _nonnegative_float(entry["min_distance_hz"], "min_distance_hz")
    return lbs, ref_lb


def _net_phase_rad(spec, fft_ppm):
    n = len(fft_ppm)
    diag = spec.metadata["diagnostics"]
    init = diag["initial_phase"]
    phi = np.deg2rad(init["p0_deg"] + init["p1_deg"] * (np.arange(n) / n))
    line = (diag["calibration"]["phase_line_rad_per_ppm"] if "calibration" in diag
            else (diag["anchors"]["phase_line_rad_per_ppm"] if "anchors" in diag else None))
    return phi - np.polyval(line, fft_ppm + diag["reference"]["shift_ppm"]) if line is not None else phi


def _integral_summary(spec, item, noise):
    x, y, obs = spec.ppm, spec.real, spec.obs_mhz
    region, exclusions, b = item["region"], item["exclude_regions"], item["baseline"]
    y_net = y - (b["anchor_intensity"][0] + b["slope"] * (x - b["anchor_ppm"][0]))
    inc_idx = np.flatnonzero(_mask(x, region, exclusions))
    h = float(np.max(y_net[inc_idx])) if len(inc_idx) else None
    fwhm_hz = None
    if h is not None and h > 0:
        peak_x, half = float(x[inc_idx[int(np.argmax(y_net[inc_idx]))]]), 0.5 * h
        for seg_lo, seg_hi in included_segments(region, exclusions):
            if seg_lo <= peak_x <= seg_hi:
                inner = (x > seg_lo) & (x < seg_hi)
                xx = np.r_[seg_lo, x[inner], seg_hi]
                yy = np.r_[np.interp(seg_lo, x, y_net), y_net[inner], np.interp(seg_hi, x, y_net)]
                pk = int(np.argmin(np.abs(xx - peak_x)))
                left, right = np.flatnonzero(yy[:pk] <= half), np.flatnonzero(yy[pk + 1:] <= half)
                if len(left) and len(right):
                    j, k = int(left[-1]), pk + 1 + int(right[0])
                    dl, dr = yy[j + 1] - yy[j], yy[k - 1] - yy[k]
                    xl = xx[j] if dl == 0 else xx[j] + (half - yy[j]) / dl * (xx[j + 1] - xx[j])
                    xr = xx[k] if dr == 0 else xx[k - 1] + (yy[k - 1] - half) / dr * (xx[k] - xx[k - 1])
                    fwhm_hz = float((xr - xl) * obs)
                break
    norm_h = item.get("normalized_H")
    sens = [v.get("normalized_H") for v in item["sensitivity"]]
    span_h = float(max(sens) - min(sens)) if norm_h is not None and all(v is not None for v in sens) else None
    return {
        "net_area": float(item["net_area"]),
        "normalized_H": float(norm_h) if norm_h is not None else None,
        "sensitivity_span_H": span_h,
        "fwhm_apparent_hz": fwhm_hz,
        "height_above_baseline": h,
        "height_to_noise": float(h / noise) if (h is not None and noise is not None and noise > 0) else None,
    }


def _resolution_summary(spec, entry, noise):
    x, y, obs = spec.ppm, spec.real, spec.obs_mhz
    region = ppm_range(entry["region"], x, "region")
    y_corr = y - flank_baseline(x, y, region, entry)[0] if entry.get("baseline_regions") is not None else y
    sel = _mask(x, region)
    if sel.sum() < 3:
        raise ValueError(f"Resolution region {entry['label']} needs at least three samples")
    x_sub, y_sub = x[sel], y_corr[sel]
    min_prom = (float(entry["min_prominence"]) if entry.get("min_prominence") is not None
                else (3.0 * noise if noise is not None and noise > 0 else 0.0))
    min_dist = float(entry.get("min_distance_hz") or 0.0)
    peaks, props = find_peaks(y_sub, prominence=min_prom)
    candidates = sorted(((int(i), float(p)) for i, p in zip(peaks, props["prominences"]) if y_sub[i] > 0),
                        key=lambda ip: (y_sub[ip[0]], ip[1]), reverse=True)
    kept = []
    for idx, _ in candidates:
        if all(abs(x_sub[idx] - x_sub[k]) * obs >= min_dist for k in kept):
            kept.append(idx)
    n = len(kept)
    if n < 2:
        return {"peak_count": n, "peaks_ppm": [float(x_sub[i]) for i in sorted(kept)],
                "valley_to_peak": None, "dip_depth_to_noise": None,
                "ambiguous_extra_maxima": False, "note": "fewer than two resolved maxima"}
    i1, i2 = sorted(kept[:2])
    h_min, valley = float(min(y_sub[i1], y_sub[i2])), float(np.min(y_sub[i1 : i2 + 1]))
    return {
        "peak_count": n,
        "peaks_ppm": [float(x_sub[i1]), float(x_sub[i2])],
        "valley_to_peak": float(valley / h_min),
        "dip_depth_to_noise": float((h_min - valley) / noise) if (noise is not None and noise > 0) else None,
        "ambiguous_extra_maxima": n > 2,
    }


def compare_apodization(path, processing_settings, lb_hz_values, *, measurement_settings=None,
                        reference_lb_hz=None, lock_calibration=True, check_rephase=False,
                        resolution_regions=None):
    """Compare candidate 1D exponential broadenings without auto-ranking."""
    lbs, ref_lb = _validate_inputs(processing_settings, lb_hz_values, measurement_settings,
                                   reference_lb_hz, lock_calibration, check_rephase, resolution_regions)
    data = read_jdf(path)
    cal = ref_spec = ref_fft_ppm = None
    phase_eval_idx = slice(None)
    if lock_calibration:
        ref_spec, ref_stages = _process_1d_loaded(data, {**processing_settings, "lb_hz": ref_lb})
        cal = locked_calibration(ref_spec)
        ref_fft_ppm = ref_stages["fft_ppm"]
        if anchors_diag := ref_spec.metadata["diagnostics"].get("anchors"):
            centers = [f["center"] for f in anchors_diag["fits"]]
            phase_eval_idx = np.searchsorted(ref_spec.ppm, centers).clip(0, len(ref_spec.ppm) - 1)
        locked_base = {k: v for k, v in processing_settings.items() if k not in ("phase", "reference", "anchors")}
        locked_base["calibration"] = cal

    spectra, rows = [], []
    for lb in lbs:
        spec = ((ref_spec if lb == ref_lb else _process_1d_loaded(data, {**locked_base, "lb_hz": lb})[0])
                if lock_calibration else _process_1d_loaded(data, {**processing_settings, "lb_hz": lb})[0])
        spectra.append(spec)
        rephase_record = None
        if lock_calibration and check_rephase:
            if lb == ref_lb:
                rephase_record = {"passed": True, "shift_diff_hz": 0.0, "max_phase_diff_deg": 0.0}
            else:
                try:
                    u_spec, u_stages = _process_1d_loaded(data, {**processing_settings, "lb_hz": lb})
                except ValueError as exc:
                    rephase_record = {"passed": False, "error": str(exc)}
                else:
                    u_shift = u_spec.metadata["diagnostics"]["reference"]["shift_ppm"]
                    phi_diff = np.angle(np.exp(1j * (_net_phase_rad(u_spec, u_stages["fft_ppm"])[phase_eval_idx]
                                                     - _net_phase_rad(spec, ref_fft_ppm)[phase_eval_idx])))
                    rephase_record = {"passed": True,
                                      "shift_diff_hz": float((u_shift - cal["shift_ppm"]) * ref_spec.obs_mhz),
                                      "max_phase_diff_deg": float(np.max(np.abs(np.rad2deg(phi_diff))))}

        measured = measure(spec, measurement_settings) if measurement_settings is not None else None
        noise = measured["peaks"]["noise_std_mad"] if measured and measured["peaks"] is not None else None
        integrals_out, fits_out = {}, {}
        if measured is not None:
            for item in measured["integrals"]:
                integrals_out[item["label"]] = _integral_summary(spec, item, noise)
            raw_fits = measurement_settings.get("fits", [])
            for idx, (cfg, fit) in enumerate(zip(raw_fits, measured["fits"])):
                flabel = cfg.get("label", f"fit_{idx + 1}" if len(raw_fits) > 1 else "fit")
                inc, comp_curves = fit["curves"]["included_mask"], fit["curves"]["components"]
                comps_out = {}
                for comp in fit["components"]:
                    clabel = comp["label"]
                    ch = float(np.max(comp_curves[clabel][inc]))
                    comps_out[clabel] = {
                        "area": float(comp["area"]), "included_area": float(comp["included_area"]),
                        "total_area": float(comp["total_area"]), "fwhm_hz": float(comp["fwhm_hz"]),
                        "gaussian_fwhm_hz": comp["gaussian_fwhm_hz"], "j_hz": list(comp["j_hz"]),
                        "height_above_baseline": ch,
                        "height_to_noise": float(ch / noise) if (noise is not None and noise > 0) else None,
                    }
                fits_out[flabel] = {"converged": bool(fit["converged"]),
                                    "warnings": list(fit["warnings"]), "components": comps_out}
        res_out = {e["label"]: _resolution_summary(spec, e, noise) for e in (resolution_regions or [])}
        rows.append({"lb_hz": lb, "noise_std_mad": noise, "integrals": integrals_out,
                     "fits": fits_out, "resolution": res_out, "rephase_check": rephase_record})

    return {"lb_hz_values": lbs, "reference_lb_hz": ref_lb, "locked": bool(lock_calibration),
            "calibration": cal, "spectra": spectra, "rows": rows}
