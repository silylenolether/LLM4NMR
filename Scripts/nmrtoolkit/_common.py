"""Validation and NUS-2D helpers shared by the toolkit modules."""
import numpy as np


def known_keys(mapping, allowed, name, required=()):
    """Reject a non-object, unknown keys and missing required keys; return the mapping."""
    if not isinstance(mapping, dict):
        raise ValueError(f"{name} settings must be an object")
    if unknown := set(mapping) - set(allowed):
        raise ValueError(f"Unknown {name} settings: {sorted(map(str, unknown))}")
    if missing := set(required) - set(mapping):
        raise ValueError(f"Missing {name} settings: {sorted(missing)}")
    return mapping


def integer(value, name, minimum=0):
    message = f"{name} must be an integer >= {minimum}"
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(message)
    if isinstance(value, (int, np.integer)):
        if value < minimum:
            raise ValueError(message)
        return int(value)
    if not isinstance(value, (float, np.floating)) or not np.isfinite(value) or int(value) != value or value < minimum:
        raise ValueError(message)
    return int(value)


def finite(value, name):
    """Return a finite float; booleans and strings are rejected."""
    message = f"{name} must be a finite number"
    if isinstance(value, (bool, np.bool_, str, bytes)):
        raise ValueError(message)
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(message) from exc
    if not np.isfinite(out):
        raise ValueError(message)
    return out


def nonnegative(value, name):
    """Return a finite nonnegative float."""
    out = finite(value, name)
    if out < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return 0.0 if out == 0 else out


def positive(value, name):
    """Return a finite positive float; booleans are rejected."""
    message = f"{name} must be finite and positive"
    try:
        out = finite(value, name)
    except ValueError as exc:
        raise ValueError(message) from exc
    if out <= 0:
        raise ValueError(message)
    return out


def bounds_pair(bounds, name, *, positive_lower=False):
    """Return [low, high] finite float bounds with low < high."""
    try:
        lo_raw, hi_raw = bounds
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a [low, high] pair") from exc
    lo, hi = finite(lo_raw, name), finite(hi_raw, name)
    if (positive_lower and lo <= 0) or lo >= hi:
        qualifier = "positive " if positive_lower else ""
        raise ValueError(f"{name} must be an increasing {qualifier}[low, high] pair")
    return [lo, hi]


def region_mask(x, region, exclusions=()):
    """Boolean mask of samples inside ``region`` and outside ``exclusions``."""
    result = (x >= region[0]) & (x <= region[1])
    for lo, hi in exclusions:
        result &= ~((x >= lo) & (x <= hi))
    return result


def included_segments(region, exclusions=()):
    """Split a (low, high) window into the intervals left after removing exclusions."""
    segments = [tuple(region)]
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


def ppm_range(pair, axis, name="region"):
    """Return sorted (low, high) bounds with positive width inside an ascending axis."""
    bounds = np.asarray(pair, dtype=float)
    if bounds.shape != (2,) or not np.isfinite(bounds).all():
        raise ValueError(f"{name} needs two finite ppm bounds")
    lo, hi = sorted(map(float, bounds))
    if lo == hi or lo < axis[0] or hi > axis[-1]:
        raise ValueError(f"{name} must have positive width within its axis")
    return lo, hi


def nus_thresholds(values):
    """Two distinct reconstruction threshold fractions as Python floats, largest first."""
    thresholds = np.asarray(values, dtype=float)
    if (thresholds.shape != (2,) or not np.isfinite(thresholds).all()
            or not np.all((thresholds > 0) & (thresholds < 1)) or thresholds[0] == thresholds[1]):
        raise ValueError("Supply two distinct threshold fractions between zero and one")
    return sorted(map(float, thresholds), reverse=True)


def spectrometer(p):
    """Sweep widths (Hz), observation frequencies (MHz) and carriers (ppm) of a 2D acquisition."""
    swx, swy = float(p["x_sweep"]), float(p["y_sweep"])
    obsx, obsy = float(p["x_freq"]) / 1e6, float(p["y_freq"]) / 1e6
    ox, oy = float(p["x_offset"]), float(p["y_offset"])
    if not np.isfinite([swx, swy, obsx, obsy, ox, oy]).all() or min(swx, swy, obsx, obsy) <= 0:
        raise ValueError("Sweep widths and observation frequencies must be positive, and carriers finite")
    return swx, swy, obsx, obsy, ox, oy


def crop_mask(x, crop=None):
    """Select optional increasing proton bounds on the referenced direct axis."""
    crop = np.asarray([x[0], x[-1]] if crop is None else crop, dtype=float)
    if crop.shape != (2,) or not np.isfinite(crop).all() or not x[0] <= crop[0] < crop[1] <= x[-1]:
        raise ValueError("crop_ppm must be increasing bounds inside the referenced proton axis")
    selected = (x >= crop[0]) & (x <= crop[1])
    if np.count_nonzero(selected) < 2:
        raise ValueError("crop_ppm must retain at least two direct points")
    return selected


def passband(p, obsx, dx):
    """Recorded direct digital-filter passband on the referenced proton axis, or None."""
    if "x_sweep_clipped" not in p:
        return None
    half = float(p["x_sweep_clipped"]) / obsx / 2
    return [float(p["x_offset"]) - half + dx, float(p["x_offset"]) + half + dx]


def end_taper(size, fraction):
    """Linear end taper over the final ``fraction`` of ``size`` points (ones when zero)."""
    if fraction == 0:
        return np.ones(size)
    return np.minimum(1, (size - np.arange(size)) / (fraction * size))
