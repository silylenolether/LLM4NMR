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
    if isinstance(value, bool) or not np.isfinite(value) or int(value) != value or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def positive(value, name):
    """Return a finite positive float; booleans are rejected."""
    message = f"{name} must be finite and positive"
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(message)
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(message) from exc
    if not np.isfinite(value) or value <= 0:
        raise ValueError(message)
    return value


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
