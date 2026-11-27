"""Explicit 1D measurements and small local line-shape fits, without assignments.

Areas are intensity * ppm. A fitted component's ``area`` is its central-parent
full model area (with ``included_area`` restricted to the measured window minus
declared exclusions); when ``satellites`` are declared, ``satellite_area``,
``total_area``, and ``total_included_area`` report the coupled isotopomer branches
and combined totals. Noise-derived peak prominence ratios and window sensitivity
are not confidence intervals. Multiplet fits assume first-order line positions
and intensities.
"""
from copy import deepcopy
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import find_peaks
from scipy.special import voigt_profile

from ._common import known_keys, ppm_range
from .models import Spectrum1D
from ._multiplets import COUPLINGS, line_pattern
from .processing import ANCHOR_KEYS, fit_complex_anchor

MEASUREMENT_KEYS = {"peaks", "integrals", "normalization", "couplings", "fits", "boundary_shift_ppm"}
PEAK_KEYS = {"regions", "noise_regions", "snr", "prominence", "min_distance_hz"}
INTEGRAL_KEYS = {"label", "region", "baseline_regions", "exclude_regions", "protons"}
FIT_KEYS = {"label", "region", "exclude_regions", "components", "max_nfev",
            "shared_gaussian", "fwhm_bounds_hz", "baseline_degree"}
SHARED_GAUSSIAN_KEYS = {"fwhm_hz", "bounds_hz", "fixed"}
COMPONENT_KEYS = {"label", "shape", "multiplicity", "center_ppm", "center_bounds_ppm", "fwhm_hz",
                  "fwhm_bounds_hz", "gaussian_fwhm_hz", "gaussian_fwhm_bounds_hz", "share_gaussian",
                  "j_hz", "j_bounds_hz", "fixed_j", "area", "fixed", "satellites"}
SATELLITE_KEYS = {"j_hz", "total_fraction", "fixed_j", "j_bounds_hz",
                  "isotope_shift_ppm", "fixed_isotope_shift", "isotope_shift_bounds_ppm"}
FIT_MULTIPLICITIES = tuple(COUPLINGS)


def _bool_flag(value, name):
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a boolean")
    return bool(value)


def _finite_float(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite number")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not np.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


def _bounds_pair(bounds, name, *, positive=False):
    try:
        lo_raw, hi_raw = bounds
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a [low, high] pair") from exc
    lo = _finite_float(lo_raw, name)
    hi = _finite_float(hi_raw, name)
    if positive and min(lo, hi) <= 0:
        raise ValueError(f"{name} must be positive")
    return [lo, hi]


def _mask(x, region, exclusions=()):
    result = (x >= region[0]) & (x <= region[1])
    for lo, hi in exclusions:
        result &= ~((x >= lo) & (x <= hi))
    return result


def included_segments(region, exclusions):
    """Split a (low, high) window into the intervals left after removing exclusions."""
    segments = [region]
    for elo, ehi in sorted(exclusions):
        next_segments = []
        for lo, hi in segments:
            if ehi <= lo or elo >= hi:
                next_segments.append((lo, hi))
            else:
                if elo > lo:
                    next_segments.append((lo, elo))
                if ehi < hi:
                    next_segments.append((ehi, hi))
        segments = next_segments
    return segments


def integrate_region(x, y, region, exclusions=()):
    """Trapezoidal area of y over region minus exclusions, interpolating every interval edge."""
    total = 0.0
    for lo, hi in included_segments(region, exclusions):
        inside = (x > lo) & (x < hi)
        xx = np.r_[lo, x[inside], hi]
        yy = np.r_[np.interp(lo, x, y), y[inside], np.interp(hi, x, y)]
        total += float(np.trapezoid(yy, xx))
    return total


def _exclusions(config, x):
    return [ppm_range(r, x, "exclude_regions") for r in config.get("exclude_regions", [])]


def flank_baseline(x, y, region, config):
    """Line through the median levels of ``config["baseline_regions"]`` (two flanks bracketing region).

    Returns the baseline over the whole axis and a record of its anchors and slope.
    """
    regions = config.get("baseline_regions")
    if regions is None or len(regions) != 2:
        raise ValueError("Each integral needs two explicit baseline_regions bracketing its region")
    regions = sorted(ppm_range(r, x, "baseline_regions") for r in regions)
    if regions[0][1] > region[0] or regions[1][0] < region[1]:
        raise ValueError("Baseline regions must lie outside and bracket the integration region")
    centers, levels = [], []
    for r in regions:
        select = _mask(x, r)
        if select.sum() < 3:
            raise ValueError("Each baseline region needs at least three samples")
        centers.append(float(np.median(x[select])))
        levels.append(float(np.median(y[select])))
    slope = (levels[1] - levels[0]) / (centers[1] - centers[0])
    baseline = levels[0] + slope * (x - centers[0])
    return baseline, {"method": "line through median flank levels", "regions": regions,
                      "anchor_ppm": centers, "anchor_intensity": levels, "slope": slope}


def noise_mad(spectrum, noise_regions):
    """Detrended-MAD noise standard-deviation estimate across ``noise_regions``, or None if empty."""
    if not isinstance(spectrum, Spectrum1D):
        raise TypeError("noise_mad requires Spectrum1D")
    x, y = spectrum.ppm, spectrum.real
    regions = [ppm_range(r, x, "noise_regions") for r in noise_regions]
    if not regions:
        return None
    residuals = []
    for r in regions:
        sel = _mask(x, r)
        if sel.sum() < 5:
            raise ValueError("Each noise region needs at least five samples")
        xx = x[sel] - np.mean(x[sel])
        residuals.extend(y[sel] - np.polyval(np.polyfit(xx, y[sel], 1), xx))
    a = np.asarray(residuals, dtype=float)
    return float(np.median(np.abs(a - np.median(a))) / 0.6744897501960817)


def _peak_measurements(spectrum, config):
    known_keys(config, PEAK_KEYS, "peaks")
    x, y = spectrum.ppm, spectrum.real
    noise_regions = [ppm_range(r, x, "noise_regions") for r in config.get("noise_regions", [])]
    noise = noise_mad(spectrum, noise_regions)
    snr = float(config.get("snr", 5))
    if snr <= 0 or not np.isfinite(snr):
        raise ValueError("snr must be finite and positive")
    prominence = config.get("prominence")
    if prominence is None:
        if noise is None or noise <= 0:
            raise ValueError("Peak picking needs noise_regions with measurable noise, or explicit prominence")
        prominence = snr * noise
    prominence = float(prominence)
    if prominence <= 0 or not np.isfinite(prominence):
        raise ValueError("prominence must be finite and positive")
    min_distance = float(config.get("min_distance_hz", 1))
    if min_distance < 0 or not np.isfinite(min_distance):
        raise ValueError("min_distance_hz must be finite and nonnegative")
    regions = [ppm_range(r, x) for r in config.get("regions", [[x[0], x[-1]]])]
    allowed = np.zeros(len(x), dtype=bool)
    for r in regions:
        allowed |= _mask(x, r)
    peaks, properties = find_peaks(y, prominence=prominence)
    # Enforce spacing in physical units, including on nonuniform ppm axes.
    candidates = sorted(zip(peaks, properties["prominences"]), key=lambda p: p[1], reverse=True)
    kept = []
    for index, prom in candidates:
        if allowed[index] and all(abs(x[index] - x[k]) * spectrum.obs_mhz >= min_distance for k, _ in kept):
            kept.append((index, prom))
    return {"noise_std_mad": noise, "noise_regions": noise_regions,
            "threshold_prominence": prominence, "regions": regions,
            "method": "positive local maxima, prominence threshold; noise detrended then MAD",
            "peaks": [{"ppm": float(x[i]), "intensity": float(y[i]),
                       "prominence": float(p), "prominence_to_noise": float(p / noise) if noise else None}
                      for i, p in sorted(kept)]}


_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(32)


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
                t0 = np.arctan((lo - c_m) / w)
                t1 = np.arctan((hi - c_m) / w)
                edges = np.linspace(t0, t1, 9)
                mid = 0.5 * (edges[:-1] + edges[1:])[:, None]
                half = 0.5 * (edges[1:] - edges[:-1])
                th = mid + half[:, None] * _GL_NODES[None, :]
                vals = voigt_profile(w * np.tan(th), sigma, gamma) * (w / (np.cos(th) ** 2))
                line_int += float(np.dot(half, vals @ _GL_WEIGHTS))
            total += float(weight) * line_int
    return float(np.clip(total, 0.0, 1.0))


def fit_lineshape(spectrum, config):
    """Fit first-order Lorentzian/Voigt components plus a local polynomial baseline.

    ``config`` takes FIT_KEYS; each component takes COMPONENT_KEYS. Returns fitted
    components, diagnostics, warnings, and the curves used for residual plots.
    """
    known_keys(config, FIT_KEYS, "fit", required={"region", "components"})
    raw_deg = config.get("baseline_degree", 1)
    if isinstance(raw_deg, (bool, np.bool_)) or not isinstance(raw_deg, (int, np.integer)) or raw_deg not in (0, 1, 2):
        raise ValueError("baseline_degree must be an integer in {0, 1, 2}")
    baseline_degree = int(raw_deg)
    if "fwhm_bounds_hz" in config:
        default_fwhm_bounds = _bounds_pair(config["fwhm_bounds_hz"], "fwhm_bounds_hz", positive=True)
        if default_fwhm_bounds[0] >= default_fwhm_bounds[1]:
            raise ValueError("Invalid starting value or bounds for fwhm_bounds_hz")
    else:
        default_fwhm_bounds = [.1, 30]
    raw_sg = config.get("shared_gaussian")
    has_shared_gaussian = raw_sg is not None
    sg_fwhm = None
    sg_fixed = False
    sg_bounds = None
    if has_shared_gaussian:
        if not isinstance(raw_sg, dict):
            raise ValueError("shared_gaussian must be a dict")
        known_keys(raw_sg, SHARED_GAUSSIAN_KEYS, "shared_gaussian", required={"fwhm_hz"})
        sg_fwhm = _finite_float(raw_sg["fwhm_hz"], "shared_gaussian.fwhm_hz")
        sg_fixed = _bool_flag(raw_sg.get("fixed", False), "shared_gaussian.fixed")
        if sg_fixed:
            if sg_fwhm < 0.0:
                raise ValueError("shared_gaussian.fwhm_hz must be nonnegative when fixed")
            if "bounds_hz" in raw_sg and raw_sg["bounds_hz"] is not None:
                sg_bounds = _bounds_pair(raw_sg["bounds_hz"], "shared_gaussian.bounds_hz", positive=False)
                if sg_bounds[0] < 0.0 or sg_bounds[0] >= sg_bounds[1] or not (sg_bounds[0] <= sg_fwhm <= sg_bounds[1]):
                    raise ValueError("Invalid shared_gaussian bounds_hz for fixed fwhm_hz")
        else:
            sg_bounds = _bounds_pair(raw_sg.get("bounds_hz", [0.01, 5.0]), "shared_gaussian.bounds_hz", positive=True)
            if sg_bounds[0] >= sg_bounds[1] or not (sg_bounds[0] <= sg_fwhm <= sg_bounds[1]):
                raise ValueError("Invalid starting value or bounds for shared.gaussian_fwhm_hz")
    x, y, obs = spectrum.ppm, spectrum.real, spectrum.obs_mhz
    region = ppm_range(config["region"], x)
    exclusions = _exclusions(config, x)
    inside = _mask(x, region)
    xx, yy = x[inside], y[inside]
    included = _mask(xx, region, exclusions)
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
    initial, lower, upper, names, components = [], [], [], [], []

    def parameter(name, value, bounds):
        value = float(value)
        lo, hi = (float(v) for v in bounds)
        if not np.isfinite(value) or np.isnan(lo) or np.isnan(hi) or lo >= hi or not lo <= value <= hi:
            raise ValueError(f"Invalid starting value or bounds for {name}")
        index = len(initial)
        initial.append(value); lower.append(lo); upper.append(hi); names.append(name)
        return index

    seen = set()
    for spec in specs:
        known_keys(spec, COMPONENT_KEYS, "fit component", required={"label", "center_ppm"})
        label = spec["label"]
        if label in seen:
            raise ValueError("Fit component labels must be unique")
        seen.add(label)
        fixed = _bool_flag(spec.get("fixed", False), f"{label}.fixed")
        explicit_shape = "shape" in spec
        default_shape = "voigt" if has_shared_gaussian else "lorentzian"
        shape = spec["shape"] if explicit_shape else default_shape
        if shape not in ("lorentzian", "voigt"):
            raise ValueError("Supported fit shapes are lorentzian and voigt")
        if (explicit_shape or fixed) and shape == "lorentzian":
            if "gaussian_fwhm_hz" in spec or "gaussian_fwhm_bounds_hz" in spec:
                raise ValueError(f"{label} cannot combine lorentzian shape with component gaussian_fwhm settings")
        if has_shared_gaussian:
            if shape == "lorentzian":
                if "share_gaussian" in spec and _bool_flag(spec["share_gaussian"], f"{label}.share_gaussian"):
                    raise ValueError(f"{label} cannot combine shape='lorentzian' with share_gaussian=True")
                gaussian_source = None
            else:
                share_g = _bool_flag(spec.get("share_gaussian", not fixed), f"{label}.share_gaussian")
                if fixed and share_g:
                    raise ValueError(f"{label} with fixed=True cannot participate in shared_gaussian")
                if share_g:
                    if "gaussian_fwhm_hz" in spec or "gaussian_fwhm_bounds_hz" in spec:
                        raise ValueError(
                            f"{label} participates in shared_gaussian; "
                            "remove component gaussian_fwhm settings or set share_gaussian=False"
                        )
                    gaussian_source = "shared"
                else:
                    gaussian_source = "component"
        else:
            if "share_gaussian" in spec and spec["share_gaussian"] is not None:
                if _bool_flag(spec["share_gaussian"], f"{label}.share_gaussian"):
                    raise ValueError(f"{label} sets share_gaussian=True without fit-level shared_gaussian")
            gaussian_source = "component" if shape == "voigt" else None
        multiplicity = spec.get("multiplicity", "s")
        if multiplicity not in FIT_MULTIPLICITIES:
            raise ValueError(f"Supported multiplicities: {', '.join(FIT_MULTIPLICITIES)}")
        n_j = COUPLINGS[multiplicity]
        js = np.atleast_1d(spec.get("j_hz", [])).astype(float)
        if len(js) != n_j or not np.isfinite(js).all() or np.any(js <= 0):
            raise ValueError(f"{label} needs {n_j} positive j_hz values")
        center = _finite_float(spec["center_ppm"], f"{label}.center_ppm")
        width = _finite_float(spec.get("fwhm_hz", 1), f"{label}.fwhm_hz")
        if fixed:
            if width <= 0:
                raise ValueError(f"{label} fwhm_hz must be positive")
            if any(k in spec for k in ("center_bounds_ppm", "fwhm_bounds_hz", "gaussian_fwhm_bounds_hz", "j_bounds_hz")):
                raise ValueError(f"{label} with fixed=True cannot specify parameter bounds")
            if "fixed_j" in spec and not _bool_flag(spec["fixed_j"], f"{label}.fixed_j"):
                raise ValueError(f"{label} with fixed=True cannot set fixed_j=False")
            if "area" not in spec or spec["area"] is None:
                raise ValueError(f"{label} with fixed=True requires an explicit nonnegative area")
            area = _finite_float(spec["area"], f"{label}.area")
            if area < 0:
                raise ValueError(f"{label} area must be nonnegative")
            fixed_j = True
            bounds = None
            width_bounds = None
        else:
            bounds = ppm_range(spec.get("center_bounds_ppm", region), x, "center_bounds_ppm")
            if bounds[0] < region[0] or bounds[1] > region[1]:
                raise ValueError("Component center bounds must lie within the fit region")
            width_bounds = _bounds_pair(spec.get("fwhm_bounds_hz", default_fwhm_bounds),
                                        f"{label}.fwhm_bounds_hz", positive=True)
            fixed_j = _bool_flag(spec.get("fixed_j", False), f"{label}.fixed_j")
            if "area" in spec and spec["area"] is not None:
                area = _finite_float(spec["area"], f"{label}.area")
            else:
                # Seed a positive full-profile area; the fit can reduce it to zero.
                area = max(float(np.max(yy[included]) - np.median(yy[included])), scale * .01) * np.pi * width / (2 * obs)
        c = {"label": label, "shape": shape, "multiplicity": multiplicity,
             "gaussian_source": gaussian_source,
             "fixed": fixed, "fixed_j": fixed_j, "initial_j": js,
             "fixed_center_ppm": center if fixed else None,
             "fixed_area_scaled": (area / scale) if fixed else None,
             "fixed_fwhm_hz": width if fixed else None,
             "fixed_gaussian_fwhm_hz": None,
             "center": None if fixed else parameter(label + ".center_ppm", center, bounds),
             "area": None if fixed else parameter(label + ".area_scaled", area / scale, [0, np.inf]),
             "width": None if fixed else parameter(label + ".fwhm_hz", width, width_bounds)}
        if gaussian_source == "component":
            if fixed:
                if "gaussian_fwhm_hz" not in spec or spec["gaussian_fwhm_hz"] is None:
                    raise ValueError(f"{label} with fixed=True and shape='voigt' requires explicit gaussian_fwhm_hz")
                g_fixed = _finite_float(spec["gaussian_fwhm_hz"], f"{label}.gaussian_fwhm_hz")
                if g_fixed < 0:
                    raise ValueError(f"{label} gaussian_fwhm_hz must be nonnegative")
                c["fixed_gaussian_fwhm_hz"] = g_fixed
            else:
                gb = _bounds_pair(spec.get("gaussian_fwhm_bounds_hz", [.1, 30]),
                                  f"{label}.gaussian_fwhm_bounds_hz", positive=True)
                g_start = _finite_float(spec.get("gaussian_fwhm_hz", 1), f"{label}.gaussian_fwhm_hz")
                c["gaussian"] = parameter(label + ".gaussian_fwhm_hz", g_start, gb)
        c["j"] = []
        if not c["fixed_j"]:
            jb = np.asarray(spec.get("j_bounds_hz", [.1, 30]), dtype=float)
            if jb.shape == (2,):
                jb = np.tile(jb, (n_j, 1))
            if jb.shape != (n_j, 2) or np.any(jb <= 0):
                raise ValueError("j_bounds_hz needs a positive lower/upper pair or one pair per J")
            for i, j in enumerate(js):
                c["j"].append(parameter(f"{label}.J{i + 1}_hz", j, jb[i]))
        raw_sats = spec.get("satellites")
        c_sats = []
        if raw_sats is not None:
            if not isinstance(raw_sats, (list, tuple)) or len(raw_sats) == 0:
                raise ValueError(f"{label} satellites must be a nonempty list")
            for s_idx, sat in enumerate(raw_sats):
                if not isinstance(sat, dict):
                    raise ValueError(f"{label} satellite entry must be a dict")
                known_keys(sat, SATELLITE_KEYS, "satellite", required={"j_hz", "total_fraction"})
                sat_j = _finite_float(sat["j_hz"], f"{label}.sat{s_idx + 1}.j_hz")
                if sat_j <= 0:
                    raise ValueError(f"{label} satellite j_hz must be positive")
                frac = _finite_float(sat["total_fraction"], f"{label}.sat{s_idx + 1}.total_fraction")
                if not (0.0 < frac < 1.0):
                    raise ValueError(f"{label} satellite total_fraction must lie in (0, 1)")
                fixed_sat_j = _bool_flag(sat.get("fixed_j", True), f"{label}.sat{s_idx + 1}.fixed_j")
                if fixed and (not fixed_sat_j or "j_bounds_hz" in sat):
                    raise ValueError(f"{label} with fixed=True cannot optimize or bound satellite j_hz")
                j_param = None
                if fixed_sat_j:
                    if "j_bounds_hz" in sat and sat["j_bounds_hz"] is not None:
                        sjb = _bounds_pair(sat["j_bounds_hz"], f"{label}.sat{s_idx + 1}.j_bounds_hz", positive=True)
                        if sjb[0] >= sjb[1] or not (sjb[0] <= sat_j <= sjb[1]):
                            raise ValueError(f"Invalid j_bounds_hz for fixed satellite j_hz on {label}")
                else:
                    if "j_bounds_hz" not in sat or sat["j_bounds_hz"] is None:
                        raise ValueError(f"{label} satellite with fixed_j=False requires explicit j_bounds_hz")
                    sjb = _bounds_pair(sat["j_bounds_hz"], f"{label}.sat{s_idx + 1}.j_bounds_hz", positive=True)
                    j_param = parameter(f"{label}.sat{s_idx + 1}_j_hz", sat_j, sjb)
                iso_ppm = _finite_float(sat.get("isotope_shift_ppm", 0.0),
                                        f"{label}.sat{s_idx + 1}.isotope_shift_ppm")
                fixed_iso = _bool_flag(sat.get("fixed_isotope_shift", True),
                                       f"{label}.sat{s_idx + 1}.fixed_isotope_shift")
                if fixed and (not fixed_iso or "isotope_shift_bounds_ppm" in sat):
                    raise ValueError(f"{label} with fixed=True cannot optimize or bound satellite isotope_shift_ppm")
                iso_param = None
                if fixed_iso:
                    if "isotope_shift_bounds_ppm" in sat and sat["isotope_shift_bounds_ppm"] is not None:
                        ib = _bounds_pair(sat["isotope_shift_bounds_ppm"],
                                          f"{label}.sat{s_idx + 1}.isotope_shift_bounds_ppm", positive=False)
                        if ib[0] >= ib[1] or not (ib[0] <= iso_ppm <= ib[1]):
                            raise ValueError(f"Invalid isotope_shift_bounds_ppm for fixed satellite shift on {label}")
                else:
                    if "isotope_shift_bounds_ppm" not in sat or sat["isotope_shift_bounds_ppm"] is None:
                        raise ValueError(
                            f"{label} satellite with fixed_isotope_shift=False requires explicit isotope_shift_bounds_ppm"
                        )
                    ib = _bounds_pair(sat["isotope_shift_bounds_ppm"],
                                      f"{label}.sat{s_idx + 1}.isotope_shift_bounds_ppm", positive=False)
                    iso_param = parameter(f"{label}.sat{s_idx + 1}_isotope_shift_ppm", iso_ppm, ib)
                c_sats.append({
                    "j_hz": sat_j, "total_fraction": frac, "fixed_j": fixed_sat_j, "j_param": j_param,
                    "isotope_shift_ppm": iso_ppm, "fixed_isotope_shift": fixed_iso, "iso_param": iso_param,
                })
        sum_f = float(sum(s["total_fraction"] for s in c_sats))
        if sum_f >= 1.0:
            raise ValueError(f"{label} satellite total_fraction sum must be less than 1")
        c["satellites"] = c_sats
        c["satellite_sum_fraction"] = sum_f
        components.append(c)

    participating_labels = [c["label"] for c in components if c["gaussian_source"] == "shared"]
    shared_gauss_index = None
    if has_shared_gaussian and not sg_fixed and participating_labels:
        shared_gauss_index = parameter("shared.gaussian_fwhm_hz", sg_fwhm, sg_bounds)
    offset_index = parameter("baseline.offset", float(np.median(yy[included]) / scale), [-np.inf, np.inf])
    slope_index = parameter("baseline.slope", 0, [-np.inf, np.inf]) if baseline_degree >= 1 else None
    quad_index = parameter("baseline.quad", 0, [-np.inf, np.inf]) if baseline_degree == 2 else None
    baseline_indices = [idx for idx in (offset_index, slope_index, quad_index) if idx is not None]
    if included.sum() <= len(initial):
        raise ValueError("Fit needs more included samples than fitted parameters")

    def _component_gauss_hz(c, p):
        if c["gaussian_source"] == "shared":
            return float(p[shared_gauss_index]) if shared_gauss_index is not None else sg_fwhm
        if c["gaussian_source"] == "component":
            return c["fixed_gaussian_fwhm_hz"] if c["fixed"] else float(p[c["gaussian"]])
        return None

    def evaluate(p):
        parent_curves = {}
        total_curves = {}
        for c in components:
            js = p[c["j"]] if c["j"] else c["initial_j"]
            shifts, weights = line_pattern(c["multiplicity"], js)
            center_val = c["fixed_center_ppm"] if c["fixed"] else p[c["center"]]
            width_val = c["fixed_fwhm_hz"] if c["fixed"] else p[c["width"]]
            gauss_val = _component_gauss_hz(c, p)
            area_scaled = c["fixed_area_scaled"] if c["fixed"] else p[c["area"]]
            parent = area_scaled * _multiplet_profile(xx, center_val, shifts, weights, obs, width_val, gauss_val)
            parent_curves[c["label"]] = parent
            if c["satellites"]:
                sat_curve = np.zeros_like(xx)
                denom = 2.0 * (1.0 - c["satellite_sum_fraction"])
                for s in c["satellites"]:
                    j_sat = p[s["j_param"]] if s["j_param"] is not None else s["j_hz"]
                    iso_ppm = p[s["iso_param"]] if s["iso_param"] is not None else s["isotope_shift_ppm"]
                    branch_scale = area_scaled * s["total_fraction"] / denom
                    c_lo = center_val + iso_ppm - 0.5 * j_sat / obs
                    c_hi = center_val + iso_ppm + 0.5 * j_sat / obs
                    sat_curve += branch_scale * (
                        _multiplet_profile(xx, c_lo, shifts, weights, obs, width_val, gauss_val)
                        + _multiplet_profile(xx, c_hi, shifts, weights, obs, width_val, gauss_val)
                    )
                total_curves[c["label"]] = parent + sat_curve
            else:
                total_curves[c["label"]] = parent
        if baseline_degree == 0:
            baseline = np.full_like(xx, p[offset_index])
        elif baseline_degree == 1:
            baseline = p[offset_index] + p[slope_index] * (xx - mid)
        else:
            baseline = p[offset_index] + p[slope_index] * (xx - mid) + p[quad_index] * p2_basis
        return baseline, parent_curves, total_curves

    def residual(p):
        baseline, _, total_curves = evaluate(p)
        return (baseline + sum(total_curves.values()) - yy / scale)[included]

    maximum = int(config.get("max_nfev", 2000))
    if maximum < 1:
        raise ValueError("max_nfev must be positive")
    result = least_squares(residual, initial, bounds=(lower, upper), x_scale="jac", max_nfev=maximum,
                           ftol=1e-10, xtol=1e-10, gtol=1e-10)
    baseline, parent_curves, total_curves = evaluate(result.x)
    baseline *= scale
    parent_curves = {label: curve * scale for label, curve in parent_curves.items()}
    curves = {label: curve * scale for label, curve in total_curves.items()}
    fitted = baseline + sum(curves.values())
    warnings = []
    if not result.success:
        warnings.append("Optimizer did not converge: " + result.message)
    active_bounds = []
    for name, value, lo, hi in zip(names, result.x, lower, upper):
        tol = 1e-4 * (hi - lo) if np.isfinite(lo) and np.isfinite(hi) else 1e-8 * max(1, abs(value))
        if value - lo <= tol or hi - value <= tol:
            active_bounds.append(name)
            warnings.append(f"Parameter at or near bound: {name}")

    jac = result.jac
    col_norms = np.linalg.norm(jac, axis=0)
    max_col = float(np.max(col_norms)) if len(col_norms) else 0.0
    eps = np.finfo(float).eps
    rank_deficient = (
        not np.all(np.isfinite(jac))
        or max_col <= 0.0
        or bool(np.any(col_norms <= max(jac.shape) * eps * max_col))
    )
    if not rank_deficient:
        j_hat = jac / col_norms
        _, s_vals, vt = np.linalg.svd(j_hat, full_matrices=False)
        tol_svd = max(j_hat.shape) * eps * s_vals[0]
        if len(s_vals) < jac.shape[1] or s_vals[-1] <= tol_svd or not np.isfinite(s_vals[0] / s_vals[-1]):
            rank_deficient = True

    if rank_deficient:
        warnings.append("Rank-deficient fit: overlapping components or line parameters are not independently determined")
        diagnostics = {
            "condition_number": None,
            "active_bounds": active_bounds,
            "max_baseline_area_correlation": None,
            "correlations_available": False,
        }
    else:
        cond = float(s_vals[0] / s_vals[-1])
        scaled_vt = vt / s_vals[:, None]
        cov_unscaled = scaled_vt.T @ scaled_vt
        diag_cov = np.diag(cov_unscaled)
        corr = np.clip(cov_unscaled / np.sqrt(np.outer(diag_cov, diag_cov)), -1.0, 1.0)
        area_indices = [c["area"] for c in components if c["area"] is not None]
        max_base_corr = (
            float(max(abs(corr[a_idx, b_idx]) for a_idx in area_indices for b_idx in baseline_indices))
            if area_indices else None
        )
        watch_indices = list(baseline_indices)
        if shared_gauss_index is not None:
            watch_indices.append(shared_gauss_index)
        for c in components:
            if c["area"] is None:
                continue
            area_idx = c["area"]
            comp_area_name = f"{c['label']}.area"
            for other_idx in watch_indices:
                other_name = names[other_idx]
                r_val = float(corr[area_idx, other_idx])
                threshold = 0.90 if (baseline_degree == 2 and other_name == "baseline.quad") else 0.95
                if abs(r_val) >= threshold:
                    warnings.append(
                        f"Strong parameter correlation (r={r_val:+.3f}) between {comp_area_name} "
                        f"and {other_name}; area may trade against background/width"
                    )
        diagnostics = {
            "condition_number": cond,
            "active_bounds": active_bounds,
            "max_baseline_area_correlation": max_base_corr,
            "correlations_available": True,
        }

    shared_gaussian_record = None
    if has_shared_gaussian:
        resolved_sg = float(result.x[shared_gauss_index]) if shared_gauss_index is not None else float(sg_fwhm)
        shared_gaussian_record = {
            "fwhm_hz": resolved_sg,
            "fixed": sg_fixed,
            "bounds_hz": list(sg_bounds) if sg_bounds is not None else None,
            "participating_components": participating_labels,
            "at_bound": "shared.gaussian_fwhm_hz" in active_bounds,
        }

    segments = included_segments(region, exclusions)
    output_components = []
    for c in components:
        js = result.x[c["j"]] if c["j"] else c["initial_j"]
        shifts, weights = line_pattern(c["multiplicity"], js)
        center_val = float(c["fixed_center_ppm"] if c["fixed"] else result.x[c["center"]])
        width_val = float(c["fixed_fwhm_hz"] if c["fixed"] else result.x[c["width"]])
        area_parent = float((c["fixed_area_scaled"] if c["fixed"] else result.x[c["area"]]) * scale)
        gauss_out = _component_gauss_hz(c, result.x)
        inc_parent = float(
            area_parent * _integrate_multiplet(segments, center_val, shifts, weights, obs, width_val, gauss_out)
        )
        sum_f = c["satellite_sum_fraction"]
        sat_area = float(area_parent * sum_f / (1.0 - sum_f)) if c["satellites"] else 0.0
        tot_area = float(area_parent + sat_area)
        sat_inc_area = 0.0
        sat_records = []
        for s in c["satellites"]:
            j_sat = float(result.x[s["j_param"]]) if s["j_param"] is not None else float(s["j_hz"])
            iso_ppm = float(result.x[s["iso_param"]]) if s["iso_param"] is not None else float(s["isotope_shift_ppm"])
            branch_area = float(area_parent * s["total_fraction"] / (2.0 * (1.0 - sum_f)))
            c_lo = float(center_val + iso_ppm - 0.5 * j_sat / obs)
            c_hi = float(center_val + iso_ppm + 0.5 * j_sat / obs)
            sat_inc_area += branch_area * (
                _integrate_multiplet(segments, c_lo, shifts, weights, obs, width_val, gauss_out)
                + _integrate_multiplet(segments, c_hi, shifts, weights, obs, width_val, gauss_out)
            )
            sat_records.append({
                "j_hz": j_sat,
                "total_fraction": float(s["total_fraction"]),
                "isotope_shift_ppm": iso_ppm,
                "branch_area": branch_area,
                "branch_centers_ppm": [c_lo, c_hi],
                "fixed_j": s["fixed_j"],
                "fixed_isotope_shift": s["fixed_isotope_shift"],
            })
        tot_inc_area = float(inc_parent + sat_inc_area) if c["satellites"] else inc_parent
        output_components.append({
            "label": c["label"], "shape": c["shape"], "multiplicity": c["multiplicity"],
            "center_ppm": center_val, "area": area_parent, "included_area": inc_parent,
            "satellite_area": sat_area, "total_area": tot_area, "total_included_area": tot_inc_area,
            "fwhm_hz": width_val,
            "gaussian_fwhm_hz": float(gauss_out) if gauss_out is not None else None,
            "gaussian_source": c["gaussian_source"],
            "fixed": c["fixed"],
            "width_definition": "Lorentzian FWHM; gaussian_fwhm_hz is the separate Gaussian contribution for Voigt",
            "j_hz": js.tolist(), "fixed_j": c["fixed_j"],
            "satellites": sat_records,
            "line_ppm": (center_val + shifts / obs).tolist(), "line_weights": weights.tolist(),
        })
    baseline_desc = {0: "constant baseline", 1: "linear baseline", 2: "quadratic baseline"}[baseline_degree]
    return {"label": config.get("label", "fit"), "region": region, "exclude_regions": exclusions,
            "baseline_degree": baseline_degree, "shared_gaussian": shared_gaussian_record,
            "diagnostics": diagnostics,
            "components": output_components, "converged": bool(result.success), "message": result.message,
            "evaluations": result.nfev, "rms": float(np.sqrt(np.mean((yy - fitted)[included] ** 2))),
            "normalized_rms": float(np.sqrt(np.mean((yy - fitted)[included] ** 2)) / scale),
            "warnings": warnings, "area_units": "intensity * ppm; component area extrapolates the full model",
            "assumptions": f"first-order fixed line weights; positive absorptive components; {baseline_desc}; J optimized unless fixed_j",
            "curves": {"ppm": xx, "observed": yy, "baseline": baseline, "fitted": fitted,
                       "residual": yy - fitted, "components": curves, "included_mask": included}}


def _spectrum_oversampling(spectrum):
    meta = spectrum.metadata if isinstance(spectrum.metadata, dict) else {}
    diag = meta.get("diagnostics") if isinstance(meta.get("diagnostics"), dict) else {}
    raw_os = diag.get("oversampling_factor")
    if raw_os is not None:
        oversampling = _finite_float(raw_os, "oversampling_factor")
        if oversampling <= 0:
            raise ValueError("oversampling_factor must be positive")
        return oversampling, "diagnostics"
    source = meta.get("source") if isinstance(meta.get("source"), dict) else {}
    settings = meta.get("settings") if isinstance(meta.get("settings"), dict) else {}
    dsp = diag.get("digital_filter_phase") if isinstance(diag.get("digital_filter_phase"), dict) else {}
    valid = source.get("valid_points")
    skip = dsp.get("skipped_points", settings.get("skip"))
    nfft = settings.get("nfft")
    if (valid is not None and not isinstance(valid, (bool, np.bool_))
            and skip is not None and not isinstance(skip, (bool, np.bool_, str))
            and nfft is not None and not isinstance(nfft, (bool, np.bool_))):
        retained = int(valid) - int(skip)
        if retained >= 2 and int(nfft) >= retained:
            return float(int(nfft) / retained), "metadata"
    return 1.0, "default_unit"


def _local_phase(spectrum, config, phase_rad, phase_anchor):
    """Correct a copy once, retaining the source and quality of the local phase."""
    if not isinstance(spectrum, Spectrum1D):
        raise TypeError("Local fitting requires Spectrum1D")
    known_keys(config, FIT_KEYS, "fit", required={"region", "components"})
    region = ppm_range(config["region"], spectrum.ppm)
    if phase_rad is not None and phase_anchor is not None:
        raise ValueError("Supply phase_rad or phase_anchor, not both")
    if phase_anchor is not None:
        known_keys(phase_anchor, ANCHOR_KEYS, "phase anchor", required={"center", "width"})
        if not region[0] <= phase_anchor["center"] <= region[1]:
            raise ValueError("Local phase anchor center must lie within the fit region")
        oversampling, oversampling_source = _spectrum_oversampling(spectrum)
        if oversampling_source == "default_unit":
            anchor, curves = fit_complex_anchor(spectrum.ppm, spectrum.signal,
                                                spectrum.obs_mhz, phase_anchor)
        else:
            anchor, curves = fit_complex_anchor(spectrum.ppm, spectrum.signal,
                                                spectrum.obs_mhz, phase_anchor,
                                                oversampling=oversampling)
        phase_rad = anchor["phase_rad"]
        record = {"method": "complex Lorentzian anchor", "anchor": anchor, "curves": curves,
                  "oversampling_factor": oversampling, "oversampling_source": oversampling_source}
    else:
        record = {"method": "supplied phase" if phase_rad is not None else "no additional correction"}
        if isinstance(phase_rad, (bool, np.bool_)):
            raise ValueError("phase_rad must be finite radians")
        try:
            phase_rad = 0.0 if phase_rad is None else float(phase_rad)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("phase_rad must be finite radians") from exc
        if not np.isfinite(phase_rad):
            raise ValueError("phase_rad must be finite radians")
    record.update(phase_rad=phase_rad, convention="signal * exp(-1j * phase_rad)")
    corrected = Spectrum1D(spectrum.ppm, spectrum.signal * np.exp(-1j * phase_rad),
                           spectrum.obs_mhz, spectrum.nucleus)
    return corrected, record


def fit_local_lineshape(spectrum, config, *, phase_rad=None, phase_anchor=None):
    """Apply one constant local phase correction, then fit the real profile.

    Components use the same settings as fit_lineshape, including shape='voigt'.
    Supply calibrated radians or a checked complex-Lorentzian anchor within the
    fit region. With neither, the spectrum's existing phase is used. The anchor
    estimates phase only; component areas come from the subsequent real fit.
    This does not jointly optimize a complex Voigt model or a phase slope.
    """
    corrected, phase = _local_phase(spectrum, config, phase_rad, phase_anchor)
    result = fit_lineshape(corrected, config)
    result["local_phase"] = phase
    return result


def compare_lineshapes(spectrum, config, *, phase_rad=None, phase_anchor=None):
    """Compare real Lorentzian/Voigt fits on identical locally phased data.

    Phase is determined once. All components take each tested shape in turn;
    windows, exclusions, J settings and other bounds stay fixed. Both full fit
    records retain residuals, curves and warnings. Area changes are (V/L-1)*100,
    separately for extrapolated model areas and included-window areas. No shape
    is selected automatically. Inspect phase quality and both fits before qNMR.
    """
    corrected, phase = _local_phase(spectrum, config, phase_rad, phase_anchor)
    fits = {}
    default_fixed_shape = "voigt" if config.get("shared_gaussian") is not None else "lorentzian"
    for shape in ("lorentzian", "voigt"):
        trial = deepcopy(config)
        if shape == "lorentzian":
            trial.pop("shared_gaussian", None)
        for component in trial["components"]:
            if isinstance(component, dict) and _bool_flag(component.get("fixed", False),
                                                          f"{component.get('label', 'component')}.fixed"):
                component.setdefault("shape", default_fixed_shape)
                if shape == "lorentzian":
                    component.pop("share_gaussian", None)
                continue
            if shape == "lorentzian":
                component.pop("share_gaussian", None)
                component.pop("gaussian_fwhm_hz", None)
                component.pop("gaussian_fwhm_bounds_hz", None)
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


def measure(spectrum, recipe):
    """Measure a Spectrum1D using explicit region/peak/fit configuration.

    Integral entries require a label, region and two exterior baseline_regions.
    normalization={"reference": label, "protons": n} scales net areas to H.
    Boundary sensitivity expands/shrinks both ends and remeasures the reference
    for each variation; exclusions and baseline anchors remain fixed.
    """
    if not isinstance(spectrum, Spectrum1D):
        raise TypeError("1D measurements require Spectrum1D")
    known_keys(recipe, MEASUREMENT_KEYS, "measurement")
    x, y = spectrum.ppm, spectrum.real
    output = {"peaks": None, "integrals": [], "normalization": None, "couplings": [], "fits": [], "warnings": []}
    if recipe.get("peaks") is not None:
        output["peaks"] = _peak_measurements(spectrum, recipe["peaks"])
    delta = float(recipe.get("boundary_shift_ppm", .004))
    if delta < 0 or not np.isfinite(delta):
        raise ValueError("boundary_shift_ppm must be finite and nonnegative")
    labels = set()
    for spec in recipe.get("integrals", []):
        known_keys(spec, INTEGRAL_KEYS, "integral", required={"label", "region", "baseline_regions"})
        label = spec["label"]
        if label in labels:
            raise ValueError("Integral labels must be unique")
        labels.add(label)
        region = ppm_range(spec["region"], x)
        exclusions = _exclusions(spec, x)
        if not included_segments(region, exclusions):
            raise ValueError(f"Integral {label} is completely excluded")
        baseline, baseline_info = flank_baseline(x, y, region, spec)
        protons = spec.get("protons")
        if protons is not None and (not np.isfinite(protons) or protons <= 0):
            raise ValueError("protons must be finite and positive")
        raw = integrate_region(x, y, region, exclusions)
        background = integrate_region(x, baseline, region, exclusions)
        variations = []
        for shift in (-delta, 0., delta):
            lo, hi = region[0] - shift, region[1] + shift
            if lo >= hi or lo < x[0] or hi > x[-1] or not included_segments((lo, hi), exclusions):
                variations.append({"boundary_shift_ppm": shift, "net_area": None, "warning": "Variation leaves axis, collapses, or is fully excluded"})
            else:
                variations.append({"boundary_shift_ppm": shift,
                                   "net_area": integrate_region(x, y - baseline, (lo, hi), exclusions)})
        result = {"label": label, "region": region, "exclude_regions": exclusions, "protons": protons,
                  "raw_area": raw, "baseline_area": background, "net_area": raw - background,
                  "area_per_proton": (raw - background) / protons if protons else None,
                  "baseline": baseline_info, "sensitivity": variations, "area_units": "intensity * ppm"}
        output["integrals"].append(result)
        if raw - background <= 0:
            output["warnings"].append(f"Nonpositive net integral: {label}")
    norm = recipe.get("normalization")
    if norm is not None:
        known_keys(norm, {"reference", "protons"}, "normalization", required={"reference"})
        refs = [r for r in output["integrals"] if r["label"] == norm["reference"]]
        if not refs:
            raise ValueError("Normalization reference must name an integral")
        ref = refs[0]
        protons = float(norm.get("protons", ref["protons"] or 0))
        if protons <= 0 or not np.isfinite(protons) or ref["net_area"] <= 0:
            raise ValueError("Normalization needs positive reference area and proton count")
        factor = protons / ref["net_area"]
        output["normalization"] = {"reference": ref["label"], "protons": protons, "factor": factor,
                                    "sensitivity": "All integration windows and reference change together; baseline anchors fixed"}
        for item in output["integrals"]:
            item["normalized_H"] = item["net_area"] * factor
            item["molecule_ratio_to_reference"] = item["normalized_H"] / item["protons"] if item["protons"] else None
            for var, ref_var in zip(item["sensitivity"], ref["sensitivity"]):
                denom = ref_var["net_area"]
                var["normalized_H"] = var["net_area"] / denom * protons if var["net_area"] is not None and denom is not None and denom > 0 else None
    for spec in recipe.get("couplings", []):
        known_keys(spec, {"label", "peaks_ppm"}, "coupling", required={"peaks_ppm"})
        positions = np.sort(np.asarray(spec["peaks_ppm"], dtype=float))
        if positions.ndim != 1 or len(positions) < 2 or not np.isfinite(positions).all() or np.any(np.diff(positions) <= 0):
            raise ValueError("Coupling spacings need at least two distinct finite peak positions")
        if positions[0] < x[0] or positions[-1] > x[-1]:
            raise ValueError("Coupling peak positions must lie on the spectrum axis")
        output["couplings"].append({"label": spec.get("label", "line spacings"), "peaks_ppm": positions,
                                    "adjacent_spacings_hz": np.diff(positions) * spectrum.obs_mhz,
                                    "interpretation": "Apparent line spacings; not automatically coupling constants"})
    output["fits"] = [fit_lineshape(spectrum, f) for f in recipe.get("fits", [])]
    return output
