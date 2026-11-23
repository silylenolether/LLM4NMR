"""Measured boxes and strip profiles for proton/carbon maps, without assignments.

Regions select existing grid points; they are neither interpolated nor clipped.
Maxima and sums retain the map's signed values. An optional absolute search picks
the largest magnitude but still reports its signed intensity. Profile sums are
plain sums over sampled bins, not integrated areas or molecular amounts.
"""
import numpy as np

from ._common import known_keys, ppm_range
from .models import Spectrum2D


def _heteronuclear(spectrum):
    if not isinstance(spectrum, Spectrum2D):
        raise TypeError("Correlation measurements require a Spectrum2D")
    if (spectrum.nucleus_x, spectrum.nucleus_y) != ("1H", "13C"):
        raise ValueError("Correlation measurements require proton F2 and carbon F1 axes")


def _selection(axis, region, name):
    lo, hi = ppm_range(region, axis, name)
    indices = np.flatnonzero((axis >= lo) & (axis <= hi))
    if not len(indices):
        raise ValueError(f"{name} contains no sampled grid points")
    selected = [float(axis[indices[0]]), float(axis[indices[-1]])]
    return indices, [lo, hi], selected


def _maps(spectrum, names):
    if names is None:
        return list(spectrum.maps)
    if not isinstance(names, (list, tuple)) or not names:
        raise ValueError("map_names must be a nonempty list of map names")
    if any(not isinstance(name, str) or name not in spectrum.maps for name in names):
        raise ValueError("map_names contains an unknown map")
    if len(set(names)) != len(names):
        raise ValueError("map_names must not contain duplicates")
    return names


def _signed_map(spectrum, name):
    return spectrum.metadata.get("map_kinds", {}).get(name) == "signed absorption"


def region_maxima(spectrum, proton_region, carbon_region, *, map_names=None, absolute=None):
    """Return one measured extremum per map in a declared proton/carbon box.

    For a declared signed-absorption map, the default searches either sign;
    legacy maps retain the largest-value default. With ``absolute=True``, select
    the largest absolute value and report its original sign. Equal extrema use
    the first grid point in ascending carbon/proton order. ``on_boundary`` means
    the maximum touches an edge of the selected grid, including one-bin boxes.
    No local background, significance, or chemical identity is inferred.
    """
    _heteronuclear(spectrum)
    if absolute is not None and not isinstance(absolute, bool):
        raise ValueError("absolute must be true or false")
    ix, hr, selected_h = _selection(spectrum.ppm_x, proton_region, "proton_region")
    iy, cr, selected_c = _selection(spectrum.ppm_y, carbon_region, "carbon_region")
    results = {}
    for name in _maps(spectrum, map_names):
        box = spectrum.maps[name][np.ix_(iy, ix)]
        use_abs = _signed_map(spectrum, name) if absolute is None else absolute
        row, column = np.unravel_index(np.argmax(np.abs(box) if use_abs else box), box.shape)
        results[name] = dict(
            proton_ppm=float(spectrum.ppm_x[ix[column]]),
            carbon_ppm=float(spectrum.ppm_y[iy[row]]), intensity=float(box[row, column]),
            on_boundary=bool(row in (0, len(iy)-1) or column in (0, len(ix)-1)),
            selection="absolute_maximum" if use_abs else "maximum",
            proton_region=hr.copy(), carbon_region=cr.copy(),
            selected_proton_region=selected_h.copy(), selected_carbon_region=selected_c.copy(),
            sample_shape=[len(iy), len(ix)])
    return results


def strip_profile(spectrum, region, *, along="carbon", map_name="sensitive", reduction=None):
    """Return a full-axis profile across a band of the opposite nucleus.

    ``along='carbon'`` selects a proton band; ``along='proton'`` selects a carbon
    band. ``max`` is the signed maximum and ``sum`` the signed sum across that
    band. The requested and actual sampled band and its point count are retained.
    All returned arrays are independent Python lists ready for JSON export.
    Signed-absorption maps default to ``absmax``: greatest absolute value with
    its original sign. Legacy maps default to ``max``; explicit choices persist.
    """
    _heteronuclear(spectrum)
    if along not in ("carbon", "proton"):
        raise ValueError("along must be 'carbon' or 'proton'")
    if reduction is None:
        reduction = "absmax" if _signed_map(spectrum, map_name) else "max"
    if reduction not in ("max", "sum", "absmax"):
        raise ValueError("reduction must be 'max', 'sum' or 'absmax'")
    _maps(spectrum, [map_name])
    selection_axis = spectrum.ppm_x if along == "carbon" else spectrum.ppm_y
    indices, requested, selected = _selection(selection_axis, region, "profile region")
    values = spectrum.maps[map_name]
    if along == "carbon":
        axis, band, reduce_axis = spectrum.ppm_y, values[:, indices], 1
    else:
        axis, band, reduce_axis = spectrum.ppm_x, values[indices, :], 0
    if reduction == "absmax":
        extrema = np.argmax(np.abs(band), axis=reduce_axis, keepdims=True)
        profile = np.take_along_axis(band, extrema, axis=reduce_axis).squeeze(axis=reduce_axis)
    else:
        profile = np.max(band, axis=reduce_axis) if reduction == "max" else np.sum(band, axis=reduce_axis)
    return dict(along=along, map_name=map_name, reduction=reduction,
                selection_axis="proton" if along == "carbon" else "carbon",
                region=requested, selected_region=selected, selected_points=len(indices),
                axis_ppm=axis.tolist(), values=profile.tolist())


def measure_correlations(spectrum, settings):
    """Measure named boxes/profiles; settings contain ``regions`` and ``profiles``.

    Each region has label/proton_region/carbon_region and optional map_names and
    absolute. Each profile has label/region, with optional along/map_name/reduction.
    Labels are user identifiers; repeated labels within either list are rejected.
    """
    _heteronuclear(spectrum)
    known_keys(settings, {"regions", "profiles"}, "correlation")
    result = {"regions": [], "profiles": [],
              "note": "Measured grid features only; labels do not establish assignments. "
                      "Profile sums are sums of bins, not areas or amounts."}
    allowed = {
        "regions": {"label", "proton_region", "carbon_region", "map_names", "absolute"},
        "profiles": {"label", "region", "along", "map_name", "reduction"},
    }
    required = {"regions": {"proton_region", "carbon_region"}, "profiles": {"region"}}
    for kind in ("regions", "profiles"):
        entries = settings.get(kind, [])
        if not isinstance(entries, list):
            raise ValueError(f"{kind} must be a list")
        seen = set()
        for entry in entries:
            known_keys(entry, allowed[kind], kind, required[kind])
            label = entry.get("label")
            if not isinstance(label, str) or not label.strip() or label in seen:
                raise ValueError(f"{kind} labels must be nonempty, unique strings")
            seen.add(label)
            options = {k: v for k, v in entry.items() if k != "label"}
            if kind == "regions":
                result[kind].append({"label": label, "maps": region_maxima(spectrum, **options)})
            else:
                result[kind].append({"label": label, **strip_profile(spectrum, **options)})
    return result
