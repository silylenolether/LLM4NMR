"""Explicit 1D measurements and small local line-shape fits, without assignments.

Areas are intensity * ppm. A fitted component's ``area`` is its full model area;
``included_area`` is restricted to the measured window minus declared exclusions.
Noise-derived peak prominence ratios and window sensitivity are not confidence
intervals. Multiplet fits assume first-order line positions and intensities.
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
FIT_KEYS = {"label", "region", "exclude_regions", "components", "max_nfev"}
COMPONENT_KEYS = {"label", "shape", "multiplicity", "center_ppm", "center_bounds_ppm", "fwhm_hz",
                  "fwhm_bounds_hz", "gaussian_fwhm_hz", "gaussian_fwhm_bounds_hz", "j_hz",
                  "j_bounds_hz", "fixed_j", "area"}
FIT_MULTIPLICITIES = ("s", "d", "t", "q", "quintet", "dd", "td", "dt", "tt")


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


def _peak_measurements(spectrum, config):
    known_keys(config, PEAK_KEYS, "peaks")
    x, y = spectrum.ppm, spectrum.real
    noise_regions = [ppm_range(r, x, "noise_regions") for r in config.get("noise_regions", [])]
    residuals = []
    for r in noise_regions:
        sel = _mask(x, r)
        if sel.sum() < 5:
            raise ValueError("Each noise region needs at least five samples")
        xx = x[sel] - np.mean(x[sel])
        residuals.extend(y[sel] - np.polyval(np.polyfit(xx, y[sel], 1), xx))
    noise = None
    if residuals:
        a = np.asarray(residuals)
        noise = float(np.median(np.abs(a - np.median(a))) / 0.6744897501960817)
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


def fit_lineshape(spectrum, config):
    """Fit first-order Lorentzian/Voigt components plus a linear baseline to the real spectrum.

    ``config`` takes FIT_KEYS; each component takes COMPONENT_KEYS. Returns fitted
    components, warnings and the curves used for residual plots.
    """
    known_keys(config, FIT_KEYS, "fit", required={"region", "components"})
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
        shape = spec.get("shape", "lorentzian")
        if shape not in ("lorentzian", "voigt"):
            raise ValueError("Supported fit shapes are lorentzian and voigt")
        multiplicity = spec.get("multiplicity", "s")
        if multiplicity not in FIT_MULTIPLICITIES:
            raise ValueError(f"Supported multiplicities: {', '.join(FIT_MULTIPLICITIES)}")
        n_j = COUPLINGS[multiplicity]
        js = np.atleast_1d(spec.get("j_hz", [])).astype(float)
        if len(js) != n_j or not np.isfinite(js).all() or np.any(js <= 0):
            raise ValueError(f"{label} needs {n_j} positive j_hz values")
        center = float(spec["center_ppm"])
        bounds = ppm_range(spec.get("center_bounds_ppm", region), x, "center_bounds_ppm")
        if bounds[0] < region[0] or bounds[1] > region[1]:
            raise ValueError("Component center bounds must lie within the fit region")
        width = float(spec.get("fwhm_hz", 1))
        width_bounds = spec.get("fwhm_bounds_hz", [.1, 30])
        if min(width_bounds) <= 0:
            raise ValueError("fwhm_bounds_hz must be positive")
        # Seed a positive full-profile area; the fit can reduce it to zero.
        area = float(spec.get("area", max(float(np.max(yy[included]) - np.median(yy[included])), scale * .01) * np.pi * width / (2 * obs)))
        c = {"label": label, "shape": shape, "multiplicity": multiplicity, "fixed_j": bool(spec.get("fixed_j", False)), "initial_j": js,
             "center": parameter(label + ".center_ppm", center, bounds),
             "area": parameter(label + ".area_scaled", area / scale, [0, np.inf]),
             "width": parameter(label + ".fwhm_hz", width, width_bounds)}
        if shape == "voigt":
            gb = spec.get("gaussian_fwhm_bounds_hz", [.1, 30])
            if min(gb) <= 0:
                raise ValueError("gaussian_fwhm_bounds_hz must be positive")
            c["gaussian"] = parameter(label + ".gaussian_fwhm_hz", spec.get("gaussian_fwhm_hz", 1), gb)
        c["j"] = []
        if not c["fixed_j"]:
            jb = np.asarray(spec.get("j_bounds_hz", [.1, 30]), dtype=float)
            if jb.shape == (2,):
                jb = np.tile(jb, (n_j, 1))
            if jb.shape != (n_j, 2) or np.any(jb <= 0):
                raise ValueError("j_bounds_hz needs a positive lower/upper pair or one pair per J")
            for i, j in enumerate(js):
                c["j"].append(parameter(f"{label}.J{i + 1}_hz", j, jb[i]))
        components.append(c)
    offset_index = parameter("baseline.offset", float(np.median(yy[included]) / scale), [-np.inf, np.inf])
    slope_index = parameter("baseline.slope", 0, [-np.inf, np.inf])
    if included.sum() <= len(initial):
        raise ValueError("Fit needs more included samples than fitted parameters")

    def evaluate(p):
        curves = {}
        for c in components:
            js = p[c["j"]] if c["j"] else c["initial_j"]
            shifts, weights = line_pattern(c["multiplicity"], js)
            gamma = p[c["width"]] / (2 * obs)
            line = np.zeros_like(xx)
            for shift, weight in zip(shifts, weights):
                delta = xx - p[c["center"]] - shift / obs
                if c["shape"] == "voigt":
                    sigma = p[c["gaussian"]] / (2 * np.sqrt(2 * np.log(2)) * obs)
                    line += weight * voigt_profile(delta, sigma, gamma)
                else:
                    line += weight * gamma / (np.pi * (delta * delta + gamma * gamma))
            curves[c["label"]] = p[c["area"]] * line
        baseline = p[offset_index] + p[slope_index] * (xx - mid)
        return baseline, curves

    def residual(p):
        baseline, curves = evaluate(p)
        return (baseline + sum(curves.values()) - yy / scale)[included]

    maximum = int(config.get("max_nfev", 2000))
    if maximum < 1:
        raise ValueError("max_nfev must be positive")
    result = least_squares(residual, initial, bounds=(lower, upper), x_scale="jac", max_nfev=maximum,
                           ftol=1e-10, xtol=1e-10, gtol=1e-10)
    baseline, curves = evaluate(result.x)
    baseline *= scale
    curves = {label: curve * scale for label, curve in curves.items()}
    fitted = baseline + sum(curves.values())
    warnings = []
    if not result.success:
        warnings.append("Optimizer did not converge: " + result.message)
    for name, value, lo, hi in zip(names, result.x, lower, upper):
        tol = 1e-4 * (hi - lo) if np.isfinite(lo) and np.isfinite(hi) else 1e-8 * max(1, abs(value))
        if value - lo <= tol or hi - value <= tol:
            warnings.append(f"Parameter at or near bound: {name}")
    if np.linalg.matrix_rank(result.jac) < len(result.x):
        warnings.append("Rank-deficient fit: overlapping components or line parameters are not independently determined")
    output_components = []
    for c in components:
        js = result.x[c["j"]] if c["j"] else c["initial_j"]
        shifts, weights = line_pattern(c["multiplicity"], js)
        output_components.append({"label": c["label"], "shape": c["shape"], "multiplicity": c["multiplicity"],
            "center_ppm": float(result.x[c["center"]]), "area": float(result.x[c["area"]] * scale),
            "included_area": integrate_region(xx, curves[c["label"]], region, exclusions),
            "fwhm_hz": float(result.x[c["width"]]),
            "gaussian_fwhm_hz": float(result.x[c["gaussian"]]) if "gaussian" in c else None,
            "width_definition": "Lorentzian FWHM; gaussian_fwhm_hz is the separate Gaussian contribution for Voigt",
            "j_hz": js.tolist(), "fixed_j": c["fixed_j"],
            "line_ppm": (result.x[c["center"]] + shifts / obs).tolist(), "line_weights": weights.tolist()})
    return {"label": config.get("label", "fit"), "region": region, "exclude_regions": exclusions,
            "components": output_components, "converged": bool(result.success), "message": result.message,
            "evaluations": result.nfev, "rms": float(np.sqrt(np.mean((yy - fitted)[included] ** 2))),
            "normalized_rms": float(np.sqrt(np.mean((yy - fitted)[included] ** 2)) / scale),
            "warnings": warnings, "area_units": "intensity * ppm; component area extrapolates the full model",
            "assumptions": "first-order fixed line weights; positive absorptive components; linear baseline; J optimized unless fixed_j",
            "curves": {"ppm": xx, "observed": yy, "baseline": baseline, "fitted": fitted,
                       "residual": yy - fitted, "components": curves, "included_mask": included}}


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
        anchor, curves = fit_complex_anchor(spectrum.ppm, spectrum.signal,
                                            spectrum.obs_mhz, phase_anchor)
        phase_rad = anchor["phase_rad"]
        record = {"method": "complex Lorentzian anchor", "anchor": anchor, "curves": curves}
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
    for shape in ("lorentzian", "voigt"):
        trial = deepcopy(config)
        for component in trial["components"]:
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
