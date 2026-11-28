"""Local 1D multiplet line-shape deconvolution and Lorentzian/Voigt comparison.

Defaults to Voigt components sharing one tube-wide Gaussian shim width
(``gaussian_fwhm_hz``, default 0.5 Hz in ``[0.01, 5.0]`` Hz) across all free
Voigt components in the window. Pass ``shape="lorentzian"`` at the fit level or
on individual broad/exchangeable components, ``fixed=True`` for frozen
out-of-window templates, ``baseline_degree=2`` on curved wings, and
``satellites`` for coupled spin-1/2 isotopologue branches.
"""
from copy import deepcopy
import numpy as np
from scipy.optimize import least_squares
from scipy.special import voigt_profile

from ._common import (bounds_pair, finite, included_segments, integer, known_keys,
                      nonnegative, positive, ppm_range, region_mask)
from .models import Spectrum1D
from ._multiplets import COUPLINGS, MULTIPLICITIES, line_pattern
from .processing import ANCHOR_KEYS, fit_complex_anchor

FIT_KEYS = {
    "label", "region", "exclude_regions", "shape", "fwhm_bounds_hz",
    "gaussian_fwhm_hz", "gaussian_fwhm_bounds_hz", "fixed_gaussian",
    "baseline_degree", "max_nfev", "components",
}
COMPONENT_KEYS = {
    "label", "shape", "multiplicity", "center_ppm", "center_bounds_ppm",
    "fwhm_hz", "fwhm_bounds_hz", "gaussian_fwhm_hz", "j_hz", "j_bounds_hz",
    "fixed_j", "area", "fixed", "satellites",
}
SATELLITE_KEYS = {"j_hz", "total_fraction", "j_bounds_hz", "isotope_shift_ppm"}
FIT_MULTIPLICITIES = MULTIPLICITIES

_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(32)


def _flag(value, name):
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a boolean")
    return bool(value)


def validate_fit_config(fit):
    """Validate fit/component/satellite keys and shapes before reading raw data."""
    known_keys(fit, FIT_KEYS, "fit", required={"region", "components"})
    if fit.get("shape", "voigt") not in ("lorentzian", "voigt"):
        raise ValueError("Supported fit shapes are lorentzian and voigt")
    for comp in fit["components"]:
        known_keys(comp, COMPONENT_KEYS, "fit component", required={"label", "center_ppm"})
        if comp.get("shape", "voigt") not in ("lorentzian", "voigt"):
            raise ValueError("Supported fit shapes are lorentzian and voigt")
        if (sats := comp.get("satellites")) is not None:
            if not isinstance(sats, (list, tuple)) or not sats:
                raise ValueError(f"{comp['label']} satellites must be a nonempty list")
            for sat in sats:
                known_keys(sat, SATELLITE_KEYS, "satellite", required={"j_hz", "total_fraction"})


def _multiplet_profile(xx, center, shifts, weights, obs, fwhm_hz, gaussian_fwhm_hz):
    gamma = fwhm_hz / (2 * obs)
    sigma = 0.0 if gaussian_fwhm_hz is None else gaussian_fwhm_hz / (2 * np.sqrt(2 * np.log(2)) * obs)
    line = np.zeros_like(xx)
    for shift, weight in zip(shifts, weights):
        delta = xx - center - shift / obs
        if sigma > 0.0:
            line += weight * voigt_profile(delta, sigma, gamma)
        else:
            line += weight * gamma / (np.pi * (delta * delta + gamma * gamma))
    return line


def _integrate_multiplet(segments, center, shifts, weights, obs, fwhm_hz, gaussian_fwhm_hz):
    """Integrate the continuous unit-area multiplet profile over ``segments``."""
    if not segments:
        return 0.0
    gamma = fwhm_hz / (2 * obs)
    sigma = 0.0 if gaussian_fwhm_hz is None else gaussian_fwhm_hz / (2 * np.sqrt(2 * np.log(2)) * obs)
    line_centers = center + shifts / obs
    total = 0.0
    if sigma <= 0.0:
        for lo, hi in segments:
            total += float(np.sum(
                weights * (np.arctan((hi - line_centers) / gamma) - np.arctan((lo - line_centers) / gamma))
            ) / np.pi)
    else:
        w = float(np.hypot(sigma, gamma))
        for c_m, weight in zip(line_centers, weights):
            line_int = 0.0
            for lo, hi in segments:
                t0, t1 = np.arctan((lo - c_m) / w), np.arctan((hi - c_m) / w)
                edges = np.linspace(t0, t1, 9)
                mid = 0.5 * (edges[:-1] + edges[1:])[:, None]
                half = 0.5 * (edges[1:] - edges[:-1])
                th = mid + half[:, None] * _GL_NODES[None, :]
                vals = voigt_profile(w * np.tan(th), sigma, gamma) * (w / (np.cos(th) ** 2))
                line_int += float(np.dot(half, vals @ _GL_WEIGHTS))
            total += float(weight) * line_int
    return float(np.clip(total, 0.0, 1.0))


def fit_lineshape(spectrum, config):
    """Fit first-order Voigt/Lorentzian components plus a local polynomial baseline."""
    validate_fit_config(config)
    fit_shape = config.get("shape", "voigt")
    baseline_degree = integer(config.get("baseline_degree", 1), "baseline_degree", 0)
    if baseline_degree > 2:
        raise ValueError("baseline_degree must be an integer in {0, 1, 2}")
    default_fwhm_bounds = (bounds_pair(config["fwhm_bounds_hz"], "fwhm_bounds_hz", positive_lower=True)
                           if "fwhm_bounds_hz" in config else [0.1, 30.0])
    explicit_fit_gauss = any(k in config for k in ("gaussian_fwhm_hz", "gaussian_fwhm_bounds_hz", "fixed_gaussian"))

    x, y, obs = spectrum.ppm, spectrum.real, spectrum.obs_mhz
    region = ppm_range(config["region"], x)
    exclusions = [ppm_range(r, x, "exclude_regions") for r in config.get("exclude_regions", [])]
    inside = region_mask(x, region)
    xx, yy = x[inside], y[inside]
    included = region_mask(xx, region, exclusions)
    if included.sum() < 8:
        raise ValueError("A fit needs at least eight included spectrum samples")
    scale = float(np.max(np.abs(yy[included])))
    if scale <= 0:
        raise ValueError("Cannot fit a zero signal")
    mid = np.mean(region)
    u = (xx - mid) / (0.5 * (region[1] - region[0]))
    p2_basis = 0.5 * (3.0 * u * u - 1.0)
    specs = config.get("components", [])
    if not specs:
        raise ValueError("Each fit needs explicit components")

    slot_values, free_slots, slot_to_param = [], [], {}
    initial, lower, upper, names, components = [], [], [], [], []

    def fixed_slot(val):
        idx = len(slot_values)
        slot_values.append(float(val))
        return idx

    def free_slot(name, val, bounds):
        val = finite(val, name)
        lo, hi = (float(b) for b in bounds)
        if np.isnan(lo) or np.isnan(hi) or lo >= hi or not (lo <= val <= hi):
            raise ValueError(f"Invalid starting value or bounds for {name}")
        idx = len(slot_values)
        slot_values.append(val)
        free_slots.append(idx)
        slot_to_param[idx] = len(initial)
        initial.append(val); lower.append(lo); upper.append(hi); names.append(name)
        return idx

    seen = set()
    for spec in specs:
        label = spec["label"]
        if label in seen:
            raise ValueError("Fit component labels must be unique")
        seen.add(label)
        fixed = _flag(spec.get("fixed", False), f"{label}.fixed")
        shape = spec.get("shape", fit_shape)
        multiplicity = spec.get("multiplicity", "s")
        if multiplicity not in FIT_MULTIPLICITIES:
            raise ValueError(f"Supported multiplicities: {', '.join(FIT_MULTIPLICITIES)}")
        n_j = COUPLINGS[multiplicity]
        js = np.atleast_1d(spec.get("j_hz", [])).astype(float)
        if len(js) != n_j or not np.isfinite(js).all() or np.any(js <= 0):
            raise ValueError(f"{label} needs {n_j} positive j_hz values")
        center = finite(spec["center_ppm"], f"{label}.center_ppm")
        if fixed:
            width = positive(spec.get("fwhm_hz", 1.0), f"{label}.fwhm_hz")
            if any(k in spec for k in ("center_bounds_ppm", "fwhm_bounds_hz", "j_bounds_hz")):
                raise ValueError(f"{label} with fixed=True cannot specify parameter bounds")
            if "fixed_j" in spec and not _flag(spec["fixed_j"], f"{label}.fixed_j"):
                raise ValueError(f"{label} with fixed=True cannot set fixed_j=False")
            if "area" not in spec or spec["area"] is None:
                raise ValueError(f"{label} with fixed=True requires an explicit nonnegative area")
            area = nonnegative(spec["area"], f"{label}.area")
            if shape == "lorentzian":
                if "gaussian_fwhm_hz" in spec:
                    raise ValueError(f"{label} cannot combine shape='lorentzian' with gaussian_fwhm_hz")
                gauss_mode, gauss_slot = None, None
            else:
                if "gaussian_fwhm_hz" not in spec or spec["gaussian_fwhm_hz"] is None:
                    raise ValueError(f"{label} with fixed=True and shape='voigt' requires explicit gaussian_fwhm_hz")
                gauss_mode = "component"
                gauss_slot = fixed_slot(nonnegative(spec["gaussian_fwhm_hz"], f"{label}.gaussian_fwhm_hz"))
            fixed_j = True
            center_slot = fixed_slot(center)
            area_slot = fixed_slot(area / scale)
            width_slot = fixed_slot(width)
        else:
            if "gaussian_fwhm_hz" in spec:
                raise ValueError(
                    f"{label}: set gaussian_fwhm_hz at the fit level (shared across Voigt components), "
                    "or fixed=True for a frozen template"
                )
            gauss_mode, gauss_slot = ("shared", None) if shape == "voigt" else (None, None)
            c_bounds = ppm_range(spec.get("center_bounds_ppm", region), x, "center_bounds_ppm")
            if c_bounds[0] < region[0] or c_bounds[1] > region[1]:
                raise ValueError("Component center bounds must lie within the fit region")
            w_bounds = bounds_pair(spec.get("fwhm_bounds_hz", default_fwhm_bounds),
                                   f"{label}.fwhm_bounds_hz", positive_lower=True)
            default_w = float(np.clip(1.0, w_bounds[0], w_bounds[1]))
            width = finite(spec.get("fwhm_hz", default_w), f"{label}.fwhm_hz")
            fixed_j = _flag(spec.get("fixed_j", False), f"{label}.fixed_j")
            if "area" in spec and spec["area"] is not None:
                area = finite(spec["area"], f"{label}.area")
            else:
                area = max(float(np.max(yy[included]) - np.median(yy[included])), scale * 0.01) * np.pi * width / (2 * obs)
            center_slot = free_slot(f"{label}.center_ppm", center, c_bounds)
            area_slot = free_slot(f"{label}.area_scaled", area / scale, [0.0, np.inf])
            width_slot = free_slot(f"{label}.fwhm_hz", width, w_bounds)

        if n_j == 0 and spec.get("j_bounds_hz") is not None:
            raise ValueError(f"{label} singlet cannot specify j_bounds_hz")
        if fixed_j:
            if not fixed and spec.get("j_bounds_hz") is not None:
                raise ValueError(f"{label} with fixed_j=True cannot specify j_bounds_hz")
            j_slots = [fixed_slot(j) for j in js]
        elif n_j:
            jb = np.asarray(spec.get("j_bounds_hz", [0.1, 30.0]), dtype=float)
            if jb.shape == (2,):
                jb = np.tile(jb, (n_j, 1))
            if jb.shape != (n_j, 2) or not np.isfinite(jb).all() or np.any((jb[:, 0] <= 0) | (jb[:, 0] >= jb[:, 1])):
                raise ValueError("j_bounds_hz needs a positive lower/upper pair or one pair per J")
            j_slots = [free_slot(f"{label}.J{i + 1}_hz", j, jb[i]) for i, j in enumerate(js)]
        else:
            j_slots = []

        raw_sats = spec.get("satellites")
        c_sats = []
        if raw_sats is not None:
            for s_idx, sat in enumerate(raw_sats):
                sat_j = positive(sat["j_hz"], f"{label}.sat{s_idx + 1}.j_hz")
                frac = finite(sat["total_fraction"], f"{label}.sat{s_idx + 1}.total_fraction")
                if not (0.0 < frac < 1.0):
                    raise ValueError(f"{label} satellite total_fraction must lie in (0, 1)")
                iso_ppm = finite(sat.get("isotope_shift_ppm", 0.0), f"{label}.sat{s_idx + 1}.isotope_shift_ppm")
                if sat.get("j_bounds_hz") is not None:
                    if fixed:
                        raise ValueError(f"{label} with fixed=True cannot optimize satellite j_hz")
                    sjb = bounds_pair(sat["j_bounds_hz"], f"{label}.sat{s_idx + 1}.j_bounds_hz", positive_lower=True)
                    sat_j_slot = free_slot(f"{label}.sat{s_idx + 1}_j_hz", sat_j, sjb)
                    sat_fixed_j = False
                else:
                    sat_j_slot = fixed_slot(sat_j)
                    sat_fixed_j = True
                c_sats.append({"j_slot": sat_j_slot, "fixed_j": sat_fixed_j,
                               "total_fraction": frac, "isotope_shift_ppm": iso_ppm})
        sum_f = float(sum(s["total_fraction"] for s in c_sats))
        if sum_f >= 1.0:
            raise ValueError(f"{label} satellite total_fraction sum must be less than 1")
        components.append({
            "label": label, "shape": shape, "multiplicity": multiplicity,
            "fixed": fixed, "fixed_j": fixed_j, "gauss_mode": gauss_mode,
            "center_slot": center_slot, "area_slot": area_slot, "width_slot": width_slot,
            "gauss_slot": gauss_slot, "j_slots": j_slots,
            "satellites": c_sats, "satellite_sum_fraction": sum_f,
        })

    participating = [c for c in components if c["gauss_mode"] == "shared"]
    shared_gauss_slot = None
    sg_fixed = False
    sg_bounds = None
    if participating:
        sg_fixed = _flag(config.get("fixed_gaussian", False), "fixed_gaussian")
        if sg_fixed:
            if "gaussian_fwhm_bounds_hz" in config and config["gaussian_fwhm_bounds_hz"] is not None:
                raise ValueError("fixed_gaussian=True cannot be combined with gaussian_fwhm_bounds_hz")
            sg_fwhm = nonnegative(config.get("gaussian_fwhm_hz", 0.5), "gaussian_fwhm_hz")
            shared_gauss_slot = fixed_slot(sg_fwhm)
        else:
            sg_bounds = bounds_pair(config.get("gaussian_fwhm_bounds_hz", [0.01, 5.0]),
                                    "gaussian_fwhm_bounds_hz", positive_lower=True)
            default_g = float(np.clip(0.5, sg_bounds[0], sg_bounds[1]))
            sg_fwhm = finite(config.get("gaussian_fwhm_hz", default_g), "gaussian_fwhm_hz")
            shared_gauss_slot = free_slot("gaussian_fwhm_hz", sg_fwhm, sg_bounds)
        for c in participating:
            c["gauss_slot"] = shared_gauss_slot
    elif explicit_fit_gauss:
        raise ValueError("Fit-level gaussian settings require at least one free voigt component")

    offset_slot = free_slot("baseline.offset", float(np.median(yy[included]) / scale), [-np.inf, np.inf])
    slope_slot = free_slot("baseline.slope", 0.0, [-np.inf, np.inf]) if baseline_degree >= 1 else None
    quad_slot = free_slot("baseline.quad", 0.0, [-np.inf, np.inf]) if baseline_degree == 2 else None
    baseline_params = [slot_to_param[s] for s in (offset_slot, slope_slot, quad_slot) if s is not None]
    if included.sum() <= len(initial):
        raise ValueError("Fit needs more included samples than fitted parameters")

    template = np.asarray(slot_values, dtype=float)
    free_idx = np.asarray(free_slots, dtype=int)

    def unpack(p):
        v = template.copy()
        v[free_idx] = p
        return v

    def evaluate(p):
        v = unpack(p)
        total_curves = {}
        for c in components:
            shifts, weights = line_pattern(c["multiplicity"], v[c["j_slots"]])
            center_val, width_val, area_scaled = v[c["center_slot"]], v[c["width_slot"]], v[c["area_slot"]]
            gauss_val = float(v[c["gauss_slot"]]) if c["gauss_slot"] is not None else None
            curve = area_scaled * _multiplet_profile(xx, center_val, shifts, weights, obs, width_val, gauss_val)
            if c["satellites"]:
                denom = 2.0 * (1.0 - c["satellite_sum_fraction"])
                for s in c["satellites"]:
                    j_sat, iso_ppm = v[s["j_slot"]], s["isotope_shift_ppm"]
                    branch_scale = area_scaled * s["total_fraction"] / denom
                    c_lo = center_val + iso_ppm - 0.5 * j_sat / obs
                    c_hi = center_val + iso_ppm + 0.5 * j_sat / obs
                    curve = curve + branch_scale * (
                        _multiplet_profile(xx, c_lo, shifts, weights, obs, width_val, gauss_val)
                        + _multiplet_profile(xx, c_hi, shifts, weights, obs, width_val, gauss_val)
                    )
            total_curves[c["label"]] = curve
        baseline = np.full_like(xx, v[offset_slot])
        if slope_slot is not None:
            baseline = baseline + v[slope_slot] * (xx - mid)
        if quad_slot is not None:
            baseline = baseline + v[quad_slot] * p2_basis
        return baseline, total_curves

    def residual(p):
        baseline, total_curves = evaluate(p)
        return (baseline + sum(total_curves.values()) - yy / scale)[included]

    maximum = integer(config.get("max_nfev", 2000), "max_nfev", 1)
    result = least_squares(residual, initial, bounds=(lower, upper), x_scale="jac", max_nfev=maximum,
                           ftol=1e-10, xtol=1e-10, gtol=1e-10)
    vals = unpack(result.x)
    baseline, total_curves = evaluate(result.x)
    baseline *= scale
    curves = {label: curve * scale for label, curve in total_curves.items()}
    fitted = baseline + sum(curves.values())
    warnings, active_bounds = [], []
    if not result.success:
        warnings.append("Optimizer did not converge: " + result.message)
    for name, value, lo, hi in zip(names, result.x, lower, upper):
        tol = 1e-4 * (hi - lo) if np.isfinite(lo) and np.isfinite(hi) else 1e-8 * max(1, abs(value))
        if value - lo <= tol or hi - value <= tol:
            active_bounds.append(name)
            warnings.append(f"Parameter at or near bound: {name}")

    jac = result.jac
    col_norms = np.linalg.norm(jac, axis=0)
    max_col = float(np.max(col_norms)) if len(col_norms) else 0.0
    eps = np.finfo(float).eps
    rank_deficient = (not np.all(np.isfinite(jac)) or max_col <= 0.0
                      or bool(np.any(col_norms <= max(jac.shape) * eps * max_col)))
    if not rank_deficient:
        j_hat = jac / col_norms
        _, s_vals, vt = np.linalg.svd(j_hat, full_matrices=False)
        if len(s_vals) < jac.shape[1] or s_vals[-1] <= max(j_hat.shape) * eps * s_vals[0] or not np.isfinite(s_vals[0] / s_vals[-1]):
            rank_deficient = True

    if rank_deficient:
        warnings.append("Rank-deficient fit: overlapping components or line parameters are not independently determined")
        diagnostics = {"condition_number": None, "active_bounds": active_bounds,
                       "max_baseline_area_correlation": None, "correlations_available": False}
    else:
        cond = float(s_vals[0] / s_vals[-1])
        scaled_vt = vt / s_vals[:, None]
        cov_unscaled = scaled_vt.T @ scaled_vt
        diag_cov = np.diag(cov_unscaled)
        corr = np.clip(cov_unscaled / np.sqrt(np.outer(diag_cov, diag_cov)), -1.0, 1.0)
        area_params = [slot_to_param[c["area_slot"]] for c in components if c["area_slot"] in slot_to_param]
        max_base_corr = (float(max(abs(corr[a_idx, b_idx]) for a_idx in area_params for b_idx in baseline_params))
                         if area_params else None)
        watch_params = list(baseline_params)
        if shared_gauss_slot in slot_to_param:
            watch_params.append(slot_to_param[shared_gauss_slot])
        for c in components:
            if c["area_slot"] not in slot_to_param:
                continue
            a_idx = slot_to_param[c["area_slot"]]
            for other_idx in watch_params:
                other_name = names[other_idx]
                r_val = float(corr[a_idx, other_idx])
                threshold = 0.90 if (baseline_degree == 2 and other_name == "baseline.quad") else 0.95
                if abs(r_val) >= threshold:
                    warnings.append(
                        f"Strong parameter correlation (r={r_val:+.3f}) between {c['label']}.area "
                        f"and {other_name}; area may trade against background/width"
                    )
        diagnostics = {"condition_number": cond, "active_bounds": active_bounds,
                       "max_baseline_area_correlation": max_base_corr, "correlations_available": True}

    shared_gaussian_record = None
    if shared_gauss_slot is not None:
        shared_gaussian_record = {
            "fwhm_hz": float(vals[shared_gauss_slot]),
            "fixed": sg_fixed,
            "bounds_hz": list(sg_bounds) if sg_bounds is not None else None,
            "participating_components": [c["label"] for c in participating],
            "at_bound": "gaussian_fwhm_hz" in active_bounds,
        }

    segments = included_segments(region, exclusions)
    output_components = []
    for c in components:
        js = vals[c["j_slots"]]
        shifts, weights = line_pattern(c["multiplicity"], js)
        center_val, width_val = float(vals[c["center_slot"]]), float(vals[c["width_slot"]])
        area_parent = float(vals[c["area_slot"]] * scale)
        gauss_out = float(vals[c["gauss_slot"]]) if c["gauss_slot"] is not None else None
        inc_parent = float(area_parent * _integrate_multiplet(segments, center_val, shifts, weights, obs, width_val, gauss_out))
        sum_f = c["satellite_sum_fraction"]
        sat_area = float(area_parent * sum_f / (1.0 - sum_f)) if c["satellites"] else 0.0
        sat_inc_area = 0.0
        sat_records = []
        for s in c["satellites"]:
            j_sat, iso_ppm = float(vals[s["j_slot"]]), float(s["isotope_shift_ppm"])
            branch_area = float(area_parent * s["total_fraction"] / (2.0 * (1.0 - sum_f)))
            c_lo = float(center_val + iso_ppm - 0.5 * j_sat / obs)
            c_hi = float(center_val + iso_ppm + 0.5 * j_sat / obs)
            sat_inc_area += branch_area * (
                _integrate_multiplet(segments, c_lo, shifts, weights, obs, width_val, gauss_out)
                + _integrate_multiplet(segments, c_hi, shifts, weights, obs, width_val, gauss_out)
            )
            sat_records.append({
                "j_hz": j_sat, "total_fraction": float(s["total_fraction"]),
                "isotope_shift_ppm": iso_ppm, "branch_area": branch_area,
                "branch_centers_ppm": [c_lo, c_hi], "fixed_j": s["fixed_j"],
            })
        output_components.append({
            "label": c["label"], "shape": c["shape"], "multiplicity": c["multiplicity"],
            "center_ppm": center_val, "area": area_parent, "included_area": inc_parent,
            "satellite_area": sat_area, "total_area": float(area_parent + sat_area),
            "total_included_area": float(inc_parent + sat_inc_area) if c["satellites"] else inc_parent,
            "fwhm_hz": width_val, "gaussian_fwhm_hz": gauss_out, "fixed": c["fixed"],
            "j_hz": js.tolist(), "fixed_j": c["fixed_j"], "satellites": sat_records,
            "line_ppm": (center_val + shifts / obs).tolist(), "line_weights": weights.tolist(),
        })

    rms = float(np.sqrt(np.mean((yy - fitted)[included] ** 2)))
    return {
        "label": config.get("label", "fit"), "region": region, "exclude_regions": exclusions,
        "shape": fit_shape, "baseline_degree": baseline_degree,
        "shared_gaussian": shared_gaussian_record, "diagnostics": diagnostics,
        "components": output_components, "converged": bool(result.success), "message": result.message,
        "evaluations": result.nfev, "rms": rms, "normalized_rms": float(rms / scale),
        "warnings": warnings,
        "curves": {"ppm": xx, "observed": yy, "baseline": baseline, "fitted": fitted,
                   "residual": yy - fitted, "components": curves, "included_mask": included},
    }


def _spectrum_oversampling(spectrum):
    meta = spectrum.metadata if isinstance(spectrum.metadata, dict) else {}
    diag = meta.get("diagnostics") or {}
    if diag.get("oversampling_factor") is not None:
        return positive(diag["oversampling_factor"], "oversampling_factor"), "diagnostics"
    source, settings = meta.get("source") or {}, meta.get("settings") or {}
    dsp = diag.get("digital_filter_phase") or {}
    valid = source.get("valid_points")
    skip = dsp.get("skipped_points", settings.get("skip"))
    nfft = settings.get("nfft")
    if all(isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_)) for v in (valid, skip, nfft)):
        retained = int(valid) - int(skip)
        if retained >= 2 and int(nfft) >= retained:
            return float(int(nfft) / retained), "metadata"
    return 1.0, "default_unit"


def _local_phase(spectrum, config, phase_rad, phase_anchor):
    """Correct a copy once, retaining the source and quality of the local phase."""
    if not isinstance(spectrum, Spectrum1D):
        raise TypeError("Local fitting requires Spectrum1D")
    validate_fit_config(config)
    region = ppm_range(config["region"], spectrum.ppm)
    if phase_rad is not None and phase_anchor is not None:
        raise ValueError("Supply phase_rad or phase_anchor, not both")
    if phase_anchor is not None:
        known_keys(phase_anchor, ANCHOR_KEYS, "phase anchor", required={"center", "width"})
        if not region[0] <= phase_anchor["center"] <= region[1]:
            raise ValueError("Local phase anchor center must lie within the fit region")
        oversampling, oversampling_source = _spectrum_oversampling(spectrum)
        anchor, curves = fit_complex_anchor(spectrum.ppm, spectrum.signal, spectrum.obs_mhz,
                                            phase_anchor, oversampling=oversampling)
        phase_rad = anchor["phase_rad"]
        record = {"method": "complex Lorentzian anchor", "anchor": anchor, "curves": curves,
                  "oversampling_factor": oversampling, "oversampling_source": oversampling_source}
    else:
        record = {"method": "supplied phase" if phase_rad is not None else "no additional correction"}
        phase_rad = 0.0 if phase_rad is None else finite(phase_rad, "phase_rad")
    record.update(phase_rad=phase_rad, convention="signal * exp(-1j * phase_rad)")
    corrected = Spectrum1D(spectrum.ppm, spectrum.signal * np.exp(-1j * phase_rad),
                           spectrum.obs_mhz, spectrum.nucleus)
    return corrected, record


def fit_local_lineshape(spectrum, config, *, phase_rad=None, phase_anchor=None):
    """Apply one constant local phase correction, then fit the real profile."""
    corrected, phase = _local_phase(spectrum, config, phase_rad, phase_anchor)
    result = fit_lineshape(corrected, config)
    result["local_phase"] = phase
    return result


def compare_lineshapes(spectrum, config, *, phase_rad=None, phase_anchor=None):
    """Compare real Lorentzian and shared-shim Voigt fits on identical locally phased data."""
    corrected, phase = _local_phase(spectrum, config, phase_rad, phase_anchor)
    default_fixed_shape = config.get("shape", "voigt")
    fits = {}
    for shape in ("lorentzian", "voigt"):
        trial = deepcopy(config)
        if shape == "lorentzian":
            for k in ("gaussian_fwhm_hz", "gaussian_fwhm_bounds_hz", "fixed_gaussian"):
                trial.pop(k, None)
        trial["shape"] = shape
        for component in trial["components"]:
            if isinstance(component, dict) and _flag(component.get("fixed", False),
                                                     f"{component.get('label', 'component')}.fixed"):
                component.setdefault("shape", default_fixed_shape)
                continue
            component["shape"] = shape
        fits[shape] = fit_lineshape(corrected, trial)
    comparisons = []
    for lorentz, voigt in zip(fits["lorentzian"]["components"], fits["voigt"]["components"]):
        row = {"label": lorentz["label"]}
        for key in ("area", "included_area"):
            left, right = lorentz[key], voigt[key]
            row.update({"lorentzian_" + key: left, "voigt_" + key: right,
                        key + "_change_percent": 100 * (right / left - 1) if left > 0 else None})
        comparisons.append(row)
    return {"local_phase": phase, "fits": fits, "comparison": comparisons}
