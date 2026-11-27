"""Explicit 1D processing; complex data and every consequential stage survive."""
from copy import deepcopy
import numpy as np
import nmrglue as ng
from scipy.optimize import least_squares
from .models import Spectrum1D
from ._common import integer, known_keys, positive
from ._multiplets import COUPLINGS, line_pattern
from .jeol_metadata import fir_correction
from .reading import read_jdf
from .storage import versions

ANCHOR_KINDS = tuple(COUPLINGS)
ANCHOR_KEYS = {"center", "width", "kind", "j_hz", "center_bounds", "j_bounds_hz", "gamma_ppm", "max_rms"}
CALIBRATION_KEYS = {
    "source_sha256",
    "skip",
    "digital_filter",
    "nfft",
    "p0_deg",
    "p1_deg",
    "shift_ppm",
    "phase_line_rad_per_ppm",
    "calibration_lb_hz",
    "source",
}
PROCESSING_KEYS = {
    "skip",
    "lb_hz",
    "nfft",
    "phase",
    "reference",
    "anchors",
    "baseline",
    "max_anchor_residual_deg",
    "anchor_sigma_sys_deg",
    "calibration",
}


def _finite_float(value, name):
    if isinstance(value, (bool, np.bool_, str)):
        raise ValueError(f"{name} must be a finite number")
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not np.isfinite(out):
        raise ValueError(f"{name} must be a finite number")
    return out


def _nonnegative_float(value, name):
    out = _finite_float(value, name)
    if out < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return out


def transform_fid(fid, sw_hz, obs_mhz, offset_ppm, skip, lb_hz, nfft):
    """FFT of real-minus-imaginary JEOL data; positive frequency increases ppm."""
    fid = np.asarray(fid, dtype=complex)
    skip, nfft = integer(skip, "skip"), integer(nfft, "nfft", 2)
    if fid.ndim != 1 or len(fid) < skip + 2 or not np.isfinite(fid).all():
        raise ValueError("FID must be finite and leave at least two points after skip")
    if nfft < len(fid) - skip:
        raise ValueError("nfft cannot truncate acquired points; choose nfft >= len(FID)-skip")
    if not np.isfinite([sw_hz, obs_mhz, offset_ppm, lb_hz]).all() or sw_hz <= 0 or obs_mhz <= 0 or lb_hz < 0:
        raise ValueError("Sweep/frequency must be positive, broadening nonnegative, and settings finite")
    time = np.arange(len(fid) - skip) / sw_hz
    windowed = fid[skip:] * np.exp(-np.pi * lb_hz * time)
    z = np.fft.fftshift(np.fft.fft(windowed, nfft))
    x = offset_ppm + np.fft.fftshift(np.fft.fftfreq(nfft, 1 / sw_hz)) / obs_mhz
    return x, z, windowed


def apply_phase(signal, p0_deg=0.0, p1_deg=0.0):
    """nmrglue convention: exp(i*(p0 + p1*index/N)), phase in degrees."""
    if not np.isfinite([p0_deg, p1_deg]).all():
        raise ValueError("Phase corrections must be finite")
    return ng.proc_base.ps(np.asarray(signal, dtype=complex), p0=p0_deg, p1=p1_deg)


def fit_complex_anchor(ppm, signal, obs_mhz, config, *, oversampling=1.0):
    """Fit a configured first-order Lorentz multiplet plus complex linear baseline.

    Estimates phase and reference position. ``kind`` is one of ANCHOR_KINDS;
    q5 (1:2:3:2:1) suits residual MeOD/DMSO.
    For td/dt/tt, the two ``j_hz`` values follow the order of the letters.
    """
    oversampling = positive(oversampling, "oversampling")
    tolerance = positive(config.get("max_rms", .08), "max_rms")
    center, width = float(config["center"]), float(config["width"])
    kind = config.get("kind", "s")
    if kind not in ANCHOR_KINDS:
        raise ValueError(f"Unsupported anchor multiplet kind: {kind}")
    js = np.asarray(config.get("j_hz", []), dtype=float)
    if len(js) != COUPLINGS[kind] or not np.isfinite(js).all() or np.any(js <= 0):
        raise ValueError(f"{kind} requires {COUPLINGS[kind]} positive j_hz values")
    if not np.isfinite([center, width, obs_mhz]).all() or width <= 0 or obs_mhz <= 0:
        raise ValueError("Anchor width and frequency must be positive and finite")
    x, z = np.asarray(ppm, dtype=float), np.asarray(signal, dtype=complex)
    if x.ndim != 1 or x.shape != z.shape or not np.all(np.diff(x) > 0) or not np.isfinite(z).all():
        raise ValueError("Anchor input must have an ascending axis and matching finite complex signal")
    mask = np.abs(x - center) < width
    xx, zz = x[mask], z[mask]
    if len(xx) < max(20, 2 * (8 + len(js))):
        raise ValueError("Anchor window contains too few points")
    scale = float(np.max(np.abs(zz)))
    if scale <= np.finfo(float).tiny:
        raise ValueError("Cannot fit an empty/zero anchor")
    zz = zz / scale
    # Express the local baseline slope across a unit-width window for conditioning.
    t = (xx - center) / width
    njs = len(js)
    lo_c, hi_c = config.get("center_bounds", [center - width * .65, center + width * .65])
    if not xx[0] <= lo_c < hi_c <= xx[-1]:
        raise ValueError("center_bounds must lie within the anchor window")
    raw_jb = config.get("j_bounds_hz", [.1, 5.] if kind in ("d3", "q5") else [.1, 30.])
    try:
        jb = np.asarray(raw_jb, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("j_bounds_hz must be [lo, hi] or one [lo, hi] pair per coupling") from exc
    if jb.shape == (2,):
        if not np.isfinite(jb).all() or not 0 < jb[0] < jb[1]:
            raise ValueError("Initial couplings must lie inside positive j_bounds_hz")
        j_pairs = np.broadcast_to(jb, (njs, 2))
    elif njs > 0 and jb.shape == (njs, 2):
        if not np.isfinite(jb).all() or not np.all((0 < jb[:, 0]) & (jb[:, 0] < jb[:, 1])):
            raise ValueError("Initial couplings must lie inside positive j_bounds_hz")
        j_pairs = jb
    else:
        raise ValueError("j_bounds_hz must be [lo, hi] or one [lo, hi] pair per coupling")
    if njs > 0 and (np.any(js <= j_pairs[:, 0]) or np.any(js >= j_pairs[:, 1])):
        raise ValueError("Initial couplings must lie inside positive j_bounds_hz")
    gmin = max(float(np.median(np.diff(xx))) * .05, 1e-7)
    gmax = width * .8
    def calc(q):
        c, gamma, amplitude, phase = q[:4]
        offsets, weights = line_pattern(kind, q[4:4+njs] / obs_mhz)
        lines = sum(w * gamma / (gamma + 1j * (xx - c - off)) for off, w in zip(offsets, weights))
        return amplitude * lines * np.exp(1j * phase) + q[-4] + 1j*q[-3] + (q[-2]+1j*q[-1])*t
    def residual(q):
        error = calc(q) - zz
        return np.r_[error.real, error.imag]
    lower = [lo_c, gmin, 0, -2*np.pi] + j_pairs[:, 0].tolist() + [-20]*4
    upper = [hi_c, gmax, 100, 2*np.pi] + j_pairs[:, 1].tolist() + [20]*4
    peak = float(xx[np.argmax(np.abs(zz))])
    trials = []
    for initial_center in dict.fromkeys([center, peak]):
        initial_center = np.clip(initial_center, lo_c + 1e-10, hi_c - 1e-10)
        initial_gamma = np.clip(config.get("gamma_ppm", .001), gmin*1.1, gmax*.9)
        at_peak = int(np.argmin(np.abs(xx-initial_center)))
        q0 = [initial_center, initial_gamma, 1.5, float(np.angle(zz[at_peak]))] + js.tolist() + [0]*4
        trials.append(least_squares(residual, q0, bounds=(lower, upper), max_nfev=2500,
                                    ftol=1e-10, xtol=1e-10, gtol=1e-10))
    fit = min(trials, key=lambda f: np.dot(f.fun, f.fun))
    q = fit.x
    rms = float(np.sqrt(np.mean(fit.fun**2)))
    if not fit.success or not np.isfinite(rms) or rms > tolerance:
        raise ValueError(f"Anchor {center:g} ppm fit failed quality check: success={fit.success}, normalized RMS={rms:.4g}, limit={tolerance:g}")
    active = np.flatnonzero(fit.active_mask).tolist()
    if active:
        raise ValueError(f"Anchor {center:g} ppm fit reached parameter bounds {active}; review its window and model")
    # Values within 0.1% of a center/J bound indicate a constrained solution too.
    critical = [0] + list(range(4, 4+njs))
    for k in critical:
        margin = (upper[k]-lower[k]) * .001
        if q[k]-lower[k] < margin or upper[k]-q[k] < margin:
            raise ValueError(f"Anchor {center:g} ppm fit is too close to a center/coupling bound")
    m_obs, n_par = fit.jac.shape
    dof = m_obs - n_par
    phase_std_rad = None
    phase_std_deg = None
    if dof > 0 and np.isfinite(fit.jac).all():
        _, s, vt = np.linalg.svd(fit.jac, full_matrices=False)
        if s.size == n_par and s[0] > 0 and s[-1] > max(m_obs, n_par) * np.finfo(float).eps * s[0]:
            s2 = float(np.dot(fit.fun, fit.fun) / dof)
            var_phase = float(oversampling * s2 * np.sum((vt[:, 3] / s) ** 2))
            if np.isfinite(var_phase) and var_phase >= 0:
                phase_std_rad = float(np.sqrt(var_phase))
                phase_std_deg = float(np.rad2deg(phase_std_rad))
    record = dict(center=float(q[0]), gamma_ppm=float(q[1]), phase_rad=float(np.angle(np.exp(1j*q[3]))),
                  phase_std_rad=phase_std_rad, phase_std_deg=phase_std_deg,
                  oversampling_factor=float(oversampling),
                  j_hz=q[4:4+njs].tolist(), area=float(q[2]*np.pi*q[1]*scale),
                  linewidth_hz=float(2*q[1]*obs_mhz), normalized_rms=rms, kind=kind,
                  success=bool(fit.success), window=[center-width, center+width], config=deepcopy(config))
    return record, {"ppm": xx, "observed": z[mask], "model": calc(q)*scale,
                    "residual": (zz-calc(q))*scale}


def polynomial_baseline(ppm, real, config):
    """Fit only declared quiet regions; return correction separately for plotting."""
    degree = integer(config.get("degree", 0), "baseline degree")
    if degree > 3:
        raise ValueError("Use baseline degree 0–3 and inspect the resulting correction")
    regions = config.get("regions", [])
    if not regions:
        raise ValueError("Baseline correction requires explicit quiet regions")
    x, y = np.asarray(ppm, dtype=float), np.asarray(real, dtype=float)
    mask = np.zeros(len(x), dtype=bool)
    for lo, hi in regions:
        if not np.isfinite([lo, hi]).all() or not x[0] <= lo < hi <= x[-1]:
            raise ValueError("Baseline regions must be increasing and inside the spectrum")
        region = (x >= lo) & (x <= hi)
        if np.count_nonzero(region) < 5:
            raise ValueError("Each quiet baseline region needs at least five data points")
        mask |= region
    if np.count_nonzero(mask) < max(10, degree+1):
        raise ValueError("Too few baseline samples")
    if degree == 0:
        correction = np.full(len(x), np.median(y[mask]))
        coefficients = [float(correction[0])]
        origin = 0.
    else:
        origin = float(np.mean(x[mask]))
        coefficients = np.polynomial.polynomial.polyfit(x[mask]-origin, y[mask], degree)
        correction = np.polynomial.polynomial.polyval(x-origin, coefficients)
        coefficients = coefficients.tolist()
    return correction, dict(degree=degree, regions=regions, origin_ppm=origin,
                            coefficients_ascending=coefficients, corrected_component="real only",
                            quiet_region_noise_sd=float(np.std(y[mask]-correction[mask])))


def _validate_calibration(cal):
    known_keys(cal, CALIBRATION_KEYS, "calibration", required=CALIBRATION_KEYS)
    sha = cal["source_sha256"]
    if not isinstance(sha, str) or not sha.strip():
        raise ValueError("calibration.source_sha256 must be a nonempty string")
    cal_skip = integer(cal["skip"], "calibration.skip", 0)
    if not isinstance(cal["digital_filter"], (bool, np.bool_)):
        raise ValueError("calibration.digital_filter must be a boolean")
    cal_nfft = integer(cal["nfft"], "calibration.nfft", 2)
    p0_deg = _finite_float(cal["p0_deg"], "calibration.p0_deg")
    p1_deg = _finite_float(cal["p1_deg"], "calibration.p1_deg")
    shift_ppm = _finite_float(cal["shift_ppm"], "calibration.shift_ppm")
    cal_lb = _nonnegative_float(cal["calibration_lb_hz"], "calibration.calibration_lb_hz")
    source = cal["source"]
    if not isinstance(source, str) or not source.strip():
        raise ValueError("calibration.source must be a nonempty string")
    raw_line = cal["phase_line_rad_per_ppm"]
    if raw_line is None:
        phase_line = None
    else:
        if isinstance(raw_line, (str, bytes)) or len(raw_line) != 2:
            raise ValueError("calibration.phase_line_rad_per_ppm must be [slope, intercept] or None")
        phase_line = [
            _finite_float(raw_line[0], "calibration.phase_line_rad_per_ppm[0]"),
            _finite_float(raw_line[1], "calibration.phase_line_rad_per_ppm[1]"),
        ]
    return {
        "source_sha256": sha,
        "skip": int(cal_skip),
        "digital_filter": bool(cal["digital_filter"]),
        "nfft": int(cal_nfft),
        "p0_deg": p0_deg,
        "p1_deg": p1_deg,
        "shift_ppm": shift_ppm,
        "phase_line_rad_per_ppm": phase_line,
        "calibration_lb_hz": cal_lb,
        "source": source,
    }


def locked_calibration(spectrum):
    """Extract a self-contained, JSON-serializable calibration from a processed 1D spectrum."""
    meta = spectrum.metadata
    diagnostics = meta.get("diagnostics", {})
    if "calibration" in diagnostics:
        return _validate_calibration(diagnostics["calibration"])
    source_info = meta.get("source", {})
    sha = source_info.get("source_sha256")
    if not isinstance(sha, str) or not sha.strip():
        raise ValueError("locked_calibration requires source.source_sha256 in spectrum metadata")
    settings = meta.get("settings", {})
    dsp = diagnostics.get("digital_filter_phase")
    if dsp is not None:
        skip = integer(dsp["skipped_points"], "skip", 0)
        digital_filter = bool(dsp["applied"])
    else:
        skip = integer(settings["skip"], "skip", 0)
        digital_filter = False
    grid_nfft = len(spectrum.ppm)
    if grid_nfft < 2:
        raise ValueError("locked_calibration requires a valid spectrum grid")
    nfft = integer(settings["nfft"], "nfft", 2) if "nfft" in settings else grid_nfft
    if nfft != grid_nfft:
        raise ValueError("locked_calibration requires settings.nfft to match len(spectrum.ppm)")
    init_phase = diagnostics["initial_phase"]
    ref = diagnostics["reference"]
    anchors_diag = diagnostics.get("anchors")
    phase_line = (
        [float(v) for v in anchors_diag["phase_line_rad_per_ppm"]]
        if anchors_diag is not None and anchors_diag.get("phase_line_rad_per_ppm") is not None
        else None
    )
    cal_lb = _nonnegative_float(settings["lb_hz"], "lb_hz")
    filename = source_info.get("source_filename") or "spectrum"
    return _validate_calibration({
        "source_sha256": sha,
        "skip": int(skip),
        "digital_filter": digital_filter,
        "nfft": int(nfft),
        "p0_deg": float(init_phase["p0_deg"]),
        "p1_deg": float(init_phase["p1_deg"]),
        "shift_ppm": float(ref["shift_ppm"]),
        "phase_line_rad_per_ppm": phase_line,
        "calibration_lb_hz": cal_lb,
        "source": f"locked from {filename} (lb_hz={cal_lb:g})",
    })


def _validate_processing_settings(settings):
    known_keys(settings, PROCESSING_KEYS, "processing", required={"skip", "lb_hz", "nfft"})
    raw_skip = settings["skip"]
    use_dsp = raw_skip == "digital_filter"
    if isinstance(raw_skip, str):
        if not use_dsp:
            raise ValueError("skip must be a nonnegative integer or 'digital_filter'")
        fixed_skip = None
    else:
        fixed_skip = integer(raw_skip, "skip", 0)
    lb_hz = _nonnegative_float(settings["lb_hz"], "lb_hz")
    nfft = integer(settings["nfft"], "nfft", 2)
    limit = positive(settings.get("max_anchor_residual_deg", 10.), "max_anchor_residual_deg")
    raw_sigma_sys = settings.get("anchor_sigma_sys_deg")
    sigma_sys_deg = None if raw_sigma_sys is None else _nonnegative_float(raw_sigma_sys, "anchor_sigma_sys_deg")
    if "calibration" in settings:
        if any(k in settings for k in ("phase", "reference", "anchors")):
            raise ValueError("calibration cannot be combined with phase, reference, or anchors")
        cal = _validate_calibration(settings["calibration"])
        if cal["digital_filter"] != use_dsp or (not use_dsp and cal["skip"] != fixed_skip):
            raise ValueError("calibration skip and digital_filter mode must match processing settings")
    else:
        cal = None
    reference = settings.get("reference")
    anchors = settings.get("anchors", [])
    if reference:
        known_keys(reference, ANCHOR_KEYS | {"target_ppm", "source"}, "reference",
                   required={"center", "width", "target_ppm"})
        positive(reference.get("max_rms", .08), "max_rms")
    for config in anchors or []:
        known_keys(config, ANCHOR_KEYS, "anchor", required={"center", "width"})
        positive(config.get("max_rms", .08), "max_rms")
    if "phase" in settings:
        known_keys(settings["phase"], {"method", "p0_deg", "p1_deg"}, "phase")
    if settings.get("baseline"):
        known_keys(settings["baseline"], {"degree", "regions"}, "baseline")
    return {
        "use_dsp": use_dsp,
        "fixed_skip": fixed_skip,
        "lb_hz": lb_hz,
        "nfft": nfft,
        "limit": limit,
        "sigma_sys_deg": sigma_sys_deg,
        "cal": cal,
    }


def _process_1d_loaded(data, settings, *, _checked=None):
    checked = _validate_processing_settings(settings) if _checked is None else _checked
    if data.summary["mode"] != "1d_fid":
        raise ValueError("process_1d requires a complex 1D proton FID")
    p = data.parameters
    obs = float(p["x_freq"]) / 1e6
    use_dsp = checked["use_dsp"]
    nfft = checked["nfft"]
    lb_hz = checked["lb_hz"]
    limit = checked["limit"]
    sigma_sys_deg = checked["sigma_sys_deg"]
    cal = checked["cal"]
    if use_dsp:
        fir = fir_correction(p, data.summary.get("digital_filter"))
        resolved_skip = fir["skip"]
    else:
        fir = None
        resolved_skip = checked["fixed_skip"]
    if cal is not None:
        if cal["source_sha256"] != data.summary.get("source_sha256"):
            raise ValueError("calibration.source_sha256 does not match the input acquisition")
        if cal["digital_filter"] != use_dsp or cal["skip"] != resolved_skip:
            raise ValueError("calibration skip and digital_filter mode must match processing settings")
    x, z, windowed = transform_fid(data.signal, p["x_sweep"], obs, p["x_offset"],
                                   resolved_skip, lb_hz, nfft)
    oversampling = float(nfft / (len(data.signal) - resolved_skip))
    stages = {"fid": data.signal, "windowed_fid": windowed, "fft_ppm": x.copy(), "fft_complex": z.copy()}
    if use_dsp:
        z = z * np.exp(1j * np.deg2rad(fir["p1_deg"] * np.fft.fftshift(np.fft.fftfreq(nfft))))
        stages["dsp_corrected_complex"] = z.copy()
        dsp_record = {
            "applied": True,
            "delay_points": fir["delay_points"],
            "skipped_points": fir["skip"],
            "p1_deg": fir["p1_deg"],
            "pivot": "carrier",
        }
    else:
        dsp_record = {
            "applied": False,
            "skipped_points": resolved_skip,
            "p1_deg": 0.0,
        }
    if cal is not None:
        cal_nfft = cal["nfft"]
        p0_adj = float(cal["p0_deg"] + cal["p1_deg"] * ((cal_nfft // 2) / cal_nfft - (nfft // 2) / nfft))
        z = apply_phase(z, p0_adj, cal["p1_deg"])
        stages["initial_phased_complex"] = z.copy()
        x = x + cal["shift_ppm"]
        stages["referenced_ppm"] = x.copy()
        if cal["phase_line_rad_per_ppm"] is not None:
            z = z * np.exp(-1j * np.polyval(cal["phase_line_rad_per_ppm"], x))
        stages["phase_refined_complex"] = z.copy()
        diagnostics = {
            "oversampling_factor": oversampling,
            "digital_filter_phase": dsp_record,
            "initial_phase": dict(method="locked", p0_deg=p0_adj, p1_deg=cal["p1_deg"]),
            "reference": dict(shift_ppm=cal["shift_ppm"], source=cal["source"]),
            "calibration": deepcopy(cal),
        }
    else:
        phase_config = settings.get("phase", {"method": "manual", "p0_deg": 0, "p1_deg": 0})
        method = phase_config.get("method", "manual")
        if method == "acme":
            if np.max(abs(z)) == 0:
                raise ValueError("Cannot autophase an all-zero spectrum")
            z, phases = ng.proc_autophase.autops(z, "acme", return_phases=True, disp=False)
            phase_record = dict(method="acme", p0_deg=float(phases[0]), p1_deg=float(phases[1]))
        elif method == "manual":
            p0, p1 = phase_config.get("p0_deg", 0.), phase_config.get("p1_deg", 0.)
            z = apply_phase(z, p0, p1)
            phase_record = dict(method="manual", p0_deg=float(p0), p1_deg=float(p1))
        else:
            raise ValueError("phase.method must be 'acme' or 'manual'")
        stages["initial_phased_complex"] = z.copy()
        diagnostics = {
            "oversampling_factor": oversampling,
            "digital_filter_phase": dsp_record,
            "initial_phase": phase_record,
        }
        reference = settings.get("reference")
        if reference:
            target = float(reference["target_ppm"])
            if not np.isfinite(target):
                raise ValueError("Reference target must be finite")
            record, arrays = fit_complex_anchor(x, z, obs, reference, oversampling=oversampling)
            shift = target-record["center"]
            diagnostics["reference"] = dict(**record, target_ppm=target, shift_ppm=shift,
                                             source=reference.get("source", "configured reference"))
            stages.update({f"reference_{k}": a for k, a in arrays.items()})
            x = x+shift
        else:
            diagnostics["reference"] = {"shift_ppm": 0., "source": "uncorrected instrument axis"}
        stages["referenced_ppm"] = x.copy()
        anchors = settings.get("anchors", [])
        if anchors:
            if len(anchors) < 2:
                raise ValueError("Linear phase refinement needs at least two separated anchors")
            fits = []
            for i, config in enumerate(anchors):
                fit, arrays = fit_complex_anchor(x, z, obs, config, oversampling=oversampling)
                fits.append(fit)
                stages.update({f"anchor_{i}_{k}": a for k, a in arrays.items()})
            positions = np.array([f["center"] for f in fits])
            order = np.argsort(positions)
            pos_sorted = positions[order]
            if np.min(np.diff(pos_sorted)) <= .02:
                raise ValueError("Phase anchors must have distinct centers separated by >0.02 ppm")
            phases = np.unwrap([fits[i]["phase_rad"] for i in order])
            if sigma_sys_deg is None:
                weighting = "uniform"
                line = np.polyfit(pos_sorted, phases, 1)
                w_norm = np.full(len(fits), 1.0 / len(fits))
            else:
                weighting = "inverse_variance"
                stds = [fits[i]["phase_std_rad"] for i in order]
                if any(s is None or not np.isfinite(s) for s in stds):
                    raise ValueError("Inverse-variance anchor weighting requires full-rank anchor fits with finite phase_std_rad")
                sigma_rad_sorted = np.asarray(stds, dtype=float)
                denom = sigma_rad_sorted ** 2 + np.deg2rad(sigma_sys_deg) ** 2
                if not np.all(np.isfinite(denom)) or np.any(denom <= 0):
                    raise ValueError("Inverse-variance anchor weighting requires positive total phase variance; set anchor_sigma_sys_deg > 0")
                w = 1.0 / denom
                w_norm = w / np.sum(w)
                x_bar = float(np.sum(w_norm * pos_sorted))
                p_bar = float(np.sum(w_norm * phases))
                slope = float(
                    np.sum(w_norm * (pos_sorted - x_bar) * (phases - p_bar))
                    / np.sum(w_norm * (pos_sorted - x_bar) ** 2)
                )
                line = np.array([slope, p_bar - slope * x_bar])
            residuals = phases-np.polyval(line, pos_sorted)
            residual_deg = np.rad2deg(residuals)
            if np.max(np.abs(residual_deg)) > limit:
                raise ValueError("Phase anchors disagree with one linear correction; review their models")
            z = z*np.exp(-1j*np.polyval(line, x))
            weighted_rms_deg = float(np.sqrt(np.sum(w_norm * (residual_deg ** 2))))
            sorted_anchors = [
                {
                    "center_ppm": float(pos_sorted[rank]),
                    "phase_deg": float(np.rad2deg(phases[rank])),
                    "phase_std_deg": fits[idx]["phase_std_deg"],
                    "weight_fraction": float(w_norm[rank]),
                    "residual_deg": float(residual_deg[rank]),
                }
                for rank, idx in enumerate(order)
            ]
            diagnostics["anchors"] = dict(
                fits=fits,
                phase_line_rad_per_ppm=line.tolist(),
                residual_degrees=residual_deg.tolist(),
                anchor_count=len(fits),
                consistency_check_available=len(fits) > 2,
                consistency_degrees_of_freedom=len(fits) - 2,
                weighting=weighting,
                anchor_sigma_sys_deg=sigma_sys_deg,
                weighted_rms_deg=weighted_rms_deg,
                sorted_anchors=sorted_anchors,
            )
        stages["phase_refined_complex"] = z.copy()
    if settings.get("baseline"):
        baseline, record = polynomial_baseline(x, z.real, settings["baseline"])
        stages["baseline_real"] = baseline
        z = z-baseline
        diagnostics["baseline"] = record
    if not np.isfinite(z).all():
        raise ValueError("Processing produced nonfinite spectrum values")
    metadata = dict(source=data.summary, settings=deepcopy(settings), diagnostics=diagnostics,
                    versions=versions(), intensity_units="arbitrary units",
                    phase_convention="nmrglue degrees; anchor correction exp(-i*linear_phase(ppm))",
                    quantitative_caution="Relative integrals require proton counts and suitable acquisition/regions; not calibrated qNMR")
    return Spectrum1D(x, z, obs, "1H", metadata), stages


def process_1d(path, settings):
    """Read/transform/phase/reference/refine/baseline a raw JEOL proton FID.

    Reference fitting occurs before anchors, so anchor centers use the final ppm
    convention. No solvent, startup skip, or baseline is guessed from a filename.
    """
    checked = _validate_processing_settings(settings)
    data = read_jdf(path)
    return _process_1d_loaded(data, settings, _checked=checked)
