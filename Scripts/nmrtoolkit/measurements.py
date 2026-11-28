"""Explicit 1D peak/integral measurements; line-shape deconvolution lives in lineshape.py.

Areas are intensity * ppm. Noise-derived peak prominence ratios and window
sensitivity are not confidence intervals.
"""
import numpy as np
from scipy.signal import find_peaks

from ._common import included_segments, known_keys, nonnegative, positive, ppm_range, region_mask
from .lineshape import (COMPONENT_KEYS, FIT_KEYS, FIT_MULTIPLICITIES, SATELLITE_KEYS,
                        compare_lineshapes, fit_lineshape, fit_local_lineshape, validate_fit_config)
from .models import Spectrum1D

MEASUREMENT_KEYS = {"peaks", "integrals", "normalization", "couplings", "fits", "boundary_shift_ppm"}
PEAK_KEYS = {"regions", "noise_regions", "snr", "prominence", "min_distance_hz"}
INTEGRAL_KEYS = {"label", "region", "baseline_regions", "exclude_regions", "protons"}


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
    """Line through the median levels of ``config["baseline_regions"]`` (two flanks bracketing region)."""
    regions = config.get("baseline_regions")
    if regions is None or len(regions) != 2:
        raise ValueError("Each integral needs two explicit baseline_regions bracketing its region")
    regions = sorted(ppm_range(r, x, "baseline_regions") for r in regions)
    if regions[0][1] > region[0] or regions[1][0] < region[1]:
        raise ValueError("Baseline regions must lie outside and bracket the integration region")
    centers, levels = [], []
    for r in regions:
        select = region_mask(x, r)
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
        sel = region_mask(x, r)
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
    snr = positive(config.get("snr", 5), "snr")
    prominence = config.get("prominence")
    if prominence is None:
        if noise is None or noise <= 0:
            raise ValueError("Peak picking needs noise_regions with measurable noise, or explicit prominence")
        prominence = snr * noise
    prominence = positive(prominence, "prominence")
    min_distance = nonnegative(config.get("min_distance_hz", 1), "min_distance_hz")
    regions = [ppm_range(r, x) for r in config.get("regions", [[x[0], x[-1]]])]
    allowed = np.zeros(len(x), dtype=bool)
    for r in regions:
        allowed |= region_mask(x, r)
    peaks, properties = find_peaks(y, prominence=prominence)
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


def validate_measurement_recipe(recipe):
    """Validate measurement recipe keys before reading raw data."""
    known_keys(recipe, MEASUREMENT_KEYS, "measurement")
    if recipe.get("peaks") is not None:
        known_keys(recipe["peaks"], PEAK_KEYS, "peaks")
    for spec in recipe.get("integrals", []):
        known_keys(spec, INTEGRAL_KEYS, "integral", required={"label", "region", "baseline_regions"})
    if recipe.get("normalization") is not None:
        known_keys(recipe["normalization"], {"reference", "protons"}, "normalization", required={"reference"})
    for spec in recipe.get("couplings", []):
        known_keys(spec, {"label", "peaks_ppm"}, "coupling", required={"peaks_ppm"})
    for fit in recipe.get("fits", []):
        validate_fit_config(fit)


def measure(spectrum, recipe):
    """Measure a Spectrum1D using explicit region/peak/fit configuration."""
    if not isinstance(spectrum, Spectrum1D):
        raise TypeError("1D measurements require Spectrum1D")
    validate_measurement_recipe(recipe)
    x, y = spectrum.ppm, spectrum.real
    output = {"peaks": None, "integrals": [], "normalization": None, "couplings": [], "fits": [], "warnings": []}
    if recipe.get("peaks") is not None:
        output["peaks"] = _peak_measurements(spectrum, recipe["peaks"])
    delta = nonnegative(recipe.get("boundary_shift_ppm", .004), "boundary_shift_ppm")
    labels = set()
    for spec in recipe.get("integrals", []):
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
        if protons is not None:
            protons = positive(protons, "protons")
        raw = integrate_region(x, y, region, exclusions)
        background = integrate_region(x, baseline, region, exclusions)
        variations = []
        for shift in (-delta, 0., delta):
            lo, hi = region[0] - shift, region[1] + shift
            if lo >= hi or lo < x[0] or hi > x[-1] or not included_segments((lo, hi), exclusions):
                variations.append({"boundary_shift_ppm": shift, "net_area": None,
                                   "warning": "Variation leaves axis, collapses, or is fully excluded"})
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
        refs = [r for r in output["integrals"] if r["label"] == norm["reference"]]
        if not refs:
            raise ValueError("Normalization reference must name an integral")
        ref = refs[0]
        raw_protons = ref["protons"] if norm.get("protons") is None else norm["protons"]
        protons = positive(raw_protons, "protons") if raw_protons is not None else 0.0
        if protons <= 0 or ref["net_area"] <= 0:
            raise ValueError("Normalization needs positive reference area and proton count")
        factor = protons / ref["net_area"]
        output["normalization"] = {"reference": ref["label"], "protons": protons, "factor": factor,
                                   "sensitivity": "All integration windows and reference change together; baseline anchors fixed"}
        for item in output["integrals"]:
            item["normalized_H"] = item["net_area"] * factor
            item["molecule_ratio_to_reference"] = item["normalized_H"] / item["protons"] if item["protons"] else None
            for var, ref_var in zip(item["sensitivity"], ref["sensitivity"]):
                denom = ref_var["net_area"]
                var["normalized_H"] = (var["net_area"] / denom * protons
                                       if var["net_area"] is not None and denom is not None and denom > 0 else None)
    for spec in recipe.get("couplings", []):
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
