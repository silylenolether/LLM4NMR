"""Small static plots; display scaling never changes the stored spectra.

Functions return Matplotlib figures. The caller chooses an output filename and
format with ``figure.savefig(...)``. Importing this module does not pick a GUI
backend, so the same functions work in scripts, tests, and the interactive viewer.
"""
import numpy as np

from ._common import ppm_range
from .measurements import included_segments
from .models import Spectrum1D, Spectrum2D


def spectrum_name(spectrum, index=0):
    """Use the recorded sample/source identity in labels, without guessing it."""
    metadata = spectrum.metadata
    sample, source = metadata.get("sample", {}), metadata.get("source", {})
    sample = sample if isinstance(sample, dict) else {}
    source = source if isinstance(source, dict) else {}
    return str(metadata.get("name") or metadata.get("title") or sample.get("identifier")
               or source.get("source_filename") or f"Spectrum {index + 1}")


def bounds(axis, region=None):
    """Validate a nonempty ppm window and return ascending, clipped bounds."""
    if region is None:
        return float(axis[0]), float(axis[-1])
    values = np.asarray(region, dtype=float)
    if values.shape != (2,) or not np.isfinite(values).all():
        raise ValueError("A region needs two finite ppm limits")
    lo, hi = sorted(values)
    lo, hi = max(float(lo), float(axis[0])), min(float(hi), float(axis[-1]))
    if lo >= hi:
        raise ValueError("The selected region does not overlap the spectrum")
    return lo, hi


def normalization_factors(spectra, region=None):
    """Divide traces by signed regional area; reject zero/negative references.

    This is display normalization, not absolute concentration. The reference
    region must be fully measured in every trace. Boundary values are linearly
    interpolated to avoid changes due only to different digital point spacing.
    """
    if region is None:
        return [1.0] * len(spectra)
    limits = np.asarray(region, dtype=float)
    if limits.shape != (2,) or not np.isfinite(limits).all():
        raise ValueError("Normalization needs two finite ppm limits")
    lo, hi = sorted(limits)
    if lo == hi:
        raise ValueError("Normalization region must have nonzero width")
    factors = []
    for spectrum in spectra:
        x, y = spectrum.ppm, spectrum.real
        if lo < x[0] or hi > x[-1]:
            raise ValueError("Normalization region must lie within every spectrum")
        mask = (x > lo) & (x < hi)
        xx = np.r_[lo, x[mask], hi]
        yy = np.r_[np.interp(lo, x, y), y[mask], np.interp(hi, x, y)]
        area = float(np.trapezoid(yy, xx))
        scale = float(np.trapezoid(np.abs(yy), xx))
        if not np.isfinite(area) or area <= max(scale * 1e-12, np.finfo(float).tiny):
            raise ValueError("Normalization area must be positive and nonzero")
        factors.append(area)
    return factors


def visible_ylim(spectra, lo, hi, factors=None, offset=0., visible=None):
    """Padded (bottom, top) enclosing the displayed traces in [lo, hi] ppm, or None.

    Values are divided by each trace's factor and stacked by ``offset``; window
    edges are interpolated so the limits do not depend on point spacing.
    """
    values = []
    for i, s in enumerate(spectra):
        if visible is not None and not visible[i]:
            continue
        factor = factors[i] if factors else 1.
        a, b = max(lo, s.ppm[0]), min(hi, s.ppm[-1])
        if a <= b:
            m = (s.ppm >= a) & (s.ppm <= b)
            values.extend((s.real[m] / factor + i * offset).tolist())
            values.extend((np.interp([a, b], s.ppm, s.real) / factor + i * offset).tolist())
    if not values:
        return None
    bottom, top = min(0., min(values)), max(values)
    pad = max(top - bottom, abs(top) * .01, 1e-12) * .12
    return bottom - pad, top + pad * 2


def draw_contours(ax, spectrum, map_name, fraction, region=None, yregion=None):
    """Draw signed contours in a viewport, with threshold relative to full map.

    Positive contours are blue, negative contours orange/dashed. A fixed full-map
    threshold makes intensity comparisons between zoom levels meaningful.
    """
    if not np.isfinite(fraction) or not 0 < fraction < 1:
        raise ValueError("Contour fraction must be between 0 and 1")
    z = spectrum.maps[map_name]
    # Toolbar panning may deliberately move completely outside measured data.
    # Show an empty viewport rather than breaking future redraws or resetting.
    for axis, window in ((spectrum.ppm_x, region), (spectrum.ppm_y, yregion)):
        if window is not None:
            a, b = sorted(window)
            if b <= axis[0] or a >= axis[-1]:
                return []
    lo, hi = bounds(spectrum.ppm_x, region)
    yl, yh = bounds(spectrum.ppm_y, yregion)
    # Include one neighboring point at crop boundaries to avoid edge gaps.
    ix0 = max(0, np.searchsorted(spectrum.ppm_x, lo) - 1)
    ix1 = min(len(spectrum.ppm_x), np.searchsorted(spectrum.ppm_x, hi, side="right") + 1)
    iy0 = max(0, np.searchsorted(spectrum.ppm_y, yl) - 1)
    iy1 = min(len(spectrum.ppm_y), np.searchsorted(spectrum.ppm_y, yh, side="right") + 1)
    xx, yy = spectrum.ppm_x[ix0:ix1], spectrum.ppm_y[iy0:iy1]
    zz = z[iy0:iy1, ix0:ix1]
    peak = float(np.max(np.abs(z)))
    artists = []
    if peak > 0:
        levels = np.geomspace(peak * fraction, peak, 12)
        if np.max(zz) >= levels[0]:
            artists.append(ax.contour(xx, yy, zz, levels=levels, colors="#176b91", linewidths=.65))
        if np.min(zz) <= -levels[0]:
            artists.append(ax.contour(xx, yy, zz, levels=-levels[::-1], colors="#b55b2d",
                                     linewidths=.65, linestyles="dashed"))
    return artists


def draw_labels(ax, spectra, labels, factors=None, offset=0, visible=None):
    """Labels use explicit coordinates; they do not assert a chemical assignment."""
    if not isinstance(spectra, (list, tuple)):
        spectra = [spectra]
    factors = factors or [1.] * len(spectra)
    visible = [True] * len(spectra) if visible is None else visible
    artists = []
    xmin, xmax = sorted(ax.get_xlim())
    ymin, ymax = sorted(ax.get_ylim())
    for index, label in enumerate(labels or []):
        si = int(label.get("spectrum", 0))
        if not 0 <= si < len(spectra) or not visible[si]:
            continue
        spectrum = spectra[si]
        color = label.get("color", "#473c67")
        region = label.get("region")
        if region is not None:
            if isinstance(spectrum, Spectrum1D):
                a, b = sorted(region)
                if b >= xmin and a <= xmax:
                    artists.append(ax.axvspan(a, b, color=color, alpha=.14, zorder=0))
            else:
                from matplotlib.patches import Rectangle
                (a, b), (c, d) = (sorted(pair) for pair in region)
                if b >= xmin and a <= xmax and d >= ymin and c <= ymax:
                    patch = Rectangle((a, c), b - a, d - c, edgecolor=color,
                                      facecolor=color, alpha=.14, lw=1, zorder=0)
                    ax.add_patch(patch)
                    artists.append(patch)
        x = float(label["ppm"])
        if not xmin <= x <= xmax:
            continue
        if isinstance(spectrum, Spectrum1D):
            if not spectrum.ppm[0] <= x <= spectrum.ppm[-1]:
                continue
            # Labels on vertically clipped peaks point at the top edge.
            y = min(float(np.interp(x, spectrum.ppm, spectrum.real)) / factors[si] + offset * si, ymax)
        else:
            if label.get("ppm_y") is None:
                continue
            y = float(label["ppm_y"])
            if not ymin <= y <= ymax:
                continue
        artist = ax.annotate(str(label["text"]), (x, y), xytext=(6, 14 + (index % 3) * 12),
                             textcoords="offset points", fontsize=8,
                             color=color,
                             arrowprops={"arrowstyle": "-", "lw": .6},
                             bbox={"fc": "white", "ec": "none", "alpha": .82, "pad": 1})
        artists.append(artist)
    return artists


def overlay(spectra, *, labels=None, region=None, normalization=None, offset=0., title=None):
    """Plot one or more 1D spectra; labels are per-peak annotation dictionaries."""
    import matplotlib.pyplot as plt
    spectra = list(spectra)
    if not spectra or not all(isinstance(s, Spectrum1D) for s in spectra):
        raise ValueError("Overlay requires one or more 1D spectra")
    if len({s.nucleus for s in spectra}) != 1:
        raise ValueError("Overlay spectra must have the same nucleus")
    if not np.isfinite(offset):
        raise ValueError("Offset must be finite")
    factors = normalization_factors(spectra, normalization)
    fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
    lo = min(s.ppm[0] for s in spectra)
    hi = max(s.ppm[-1] for s in spectra)
    lo, hi = bounds(np.array([lo, hi]), region)
    for i, (s, factor) in enumerate(zip(spectra, factors)):
        ax.plot(s.ppm, s.real / factor + i * offset, lw=.8,
                label=spectrum_name(s, i))
    ax.set(xlim=(hi, lo), xlabel=f"{spectra[0].nucleus} chemical shift / ppm",
           ylabel="Intensity / a.u." if normalization is None else "Intensity / reference area",
           title=title or "Processed spectra")
    if (limits := visible_ylim(spectra, lo, hi, factors, offset)) is not None:
        ax.set_ylim(*limits)
    draw_labels(ax, spectra, labels, factors, offset)
    ax.axhline(0, color=".8", lw=.5)
    if len(spectra) > 1:
        ax.legend(frameon=False, fontsize=8)
    if normalization is not None or offset:
        fig.supxlabel(f"Display only: area normalization={normalization}; vertical offset={offset:g}. "
                      "Not an absolute concentration comparison.", fontsize=8)
    return fig


def plot_spectrum(spectrum, *, region=None, labels=None, title=None, map_name=None, contour_fraction=None):
    """Plot a 1D spectrum or signed 2D contours (F2 horizontal, F1 vertical)."""
    import matplotlib.pyplot as plt
    if not isinstance(spectrum, (Spectrum1D, Spectrum2D)):
        raise TypeError("Expected Spectrum1D or Spectrum2D")
    display = spectrum.metadata.get("display", {})
    if region is None:
        region = display.get("region")
    if isinstance(spectrum, Spectrum1D):
        return overlay([spectrum], labels=labels, region=region, title=title)
    map_name = map_name or display.get("map_name") or next(iter(spectrum.maps))
    contour_fraction = float(display.get("contour_fraction", .02) if contour_fraction is None else contour_fraction)
    if map_name not in spectrum.maps:
        raise ValueError(f"Unknown map: {map_name}")
    fig, ax = plt.subplots(figsize=(8, 7), layout="constrained")
    # A flat pair is a square homonuclear window; nested pairs specify F2/F1.
    if region is None:
        xr, yr = None, None
    else:
        shape = np.asarray(region, dtype=float).shape
        if shape == (2,):
            xr, yr = region, region
        elif shape == (2, 2):
            xr, yr = region
        else:
            raise ValueError("2D region must be [low, high] or [[F2 low, high], [F1 low, high]]")
    lo, hi = bounds(spectrum.ppm_x, xr)
    yl, yh = bounds(spectrum.ppm_y, yr)
    draw_contours(ax, spectrum, map_name, contour_fraction, (lo, hi), (yl, yh))
    ax.set(xlim=(hi, lo), ylim=(yh, yl), xlabel=f"F2 {spectrum.nucleus_x} / ppm",
           ylabel=f"F1 {spectrum.nucleus_y} / ppm", title=title or f"{spectrum_name(spectrum)} | {map_name}")
    draw_labels(ax, spectrum, labels)
    fig.supxlabel(f"Lowest contour: {contour_fraction:g} × full-map absolute maximum. "
                  "Positive: blue; negative: orange dashed.", fontsize=8)
    return fig


def report_spectrum(spectrum, reference, reference_name, *, region=None, ymax=None,
                    labels=None, title=None, ax=None):
    """Plot a 1D spectrum for reports with a named reference peak height set to 100.

    ``reference`` is a [low, high] ppm window; its largest real intensity defines
    100, whether or not that window is displayed, so detail panels drawn with the
    same reference share one scale. ``region`` crops the continuous ppm axis
    (default: whole spectrum). ``ymax`` fixes the axis top; traces above it are
    reported as vertically clipped on the plot. Pass ``ax`` to draw one panel of
    a larger figure. Returns ``(figure, record)``, where ``record`` describes the
    scale and clipping for a JSON sidecar.
    """
    import matplotlib.pyplot as plt
    if not isinstance(spectrum, Spectrum1D):
        raise TypeError("report_spectrum requires a Spectrum1D")
    x, y = spectrum.ppm, spectrum.real
    rlo, rhi = ppm_range(reference, x, "reference")
    window = np.flatnonzero((x >= rlo) & (x <= rhi))
    if not len(window):
        raise ValueError("Reference window contains no data points")
    peak = int(window[np.argmax(y[window])])
    height = float(y[peak])
    if height <= 0:
        raise ValueError("Reference peak height must be positive")
    if ymax is not None and (not np.isfinite(ymax) or ymax <= 0):
        raise ValueError("ymax must be finite and positive")
    lo, hi = bounds(x, region)
    factor = height / 100
    if ax is None:
        fig, ax = plt.subplots(figsize=(11, 4.5), layout="constrained")
    else:
        fig = ax.figure
    ax.plot(x, y / factor, lw=.8, color="#18354b")
    ax.axhline(0, color=".8", lw=.5)
    bottom, top = visible_ylim([spectrum], lo, hi, [factor])
    # The visible line includes interpolated segments at both crop boundaries.
    shown = np.r_[y[(x >= lo) & (x <= hi)], np.interp([lo, hi], x, y)] / factor
    shown_max = float(np.max(shown))
    clipped = ymax is not None and shown_max > ymax
    if ymax is not None:
        low = min(0., float(np.min(shown, initial=0.)))
        bottom, top = low - .04 * (ymax - low), ymax
    ax.set(xlim=(hi, lo), ylim=(bottom, top),
           xlabel=f"{spectrum.nucleus} chemical shift / ppm", ylabel="Relative peak height",
           title=title or spectrum_name(spectrum))
    note = f"Height reference: {reference_name} at {x[peak]:.4f} ppm = 100; "
    note += f"vertically clipped above {ymax:g}" if clipped else "no vertical clipping"
    ax.text(.01, .97, note, transform=ax.transAxes, va="top", fontsize=8,
            color="#a02727" if clipped else "#35424a")
    draw_labels(ax, spectrum, labels, [factor])
    record = dict(spectrum=spectrum_name(spectrum), reference_name=reference_name,
                  reference_window_ppm=[rlo, rhi], reference_ppm=float(x[peak]),
                  reference_intensity_au=height, reference_value=100, region_ppm=[lo, hi],
                  ymax=ymax, clipped=clipped, displayed_maximum=shown_max)
    return fig, record


def plot_apodization(spectra, lb_hz_values, reference, reference_name, *,
                     regions=None, ymax=None, labels=None, title=None):
    """Plot candidate apodizations on one common scale (minimum-lb reference peak = 100)."""
    import matplotlib.pyplot as plt
    if isinstance(lb_hz_values, (str, bytes)):
        raise ValueError("lb_hz_values must be a sequence of nonnegative numbers")
    spectra = list(spectra)
    lbs = []
    for v in lb_hz_values:
        if isinstance(v, (bool, np.bool_, str)):
            raise ValueError("lb_hz_values must be finite and nonnegative")
        fv = float(v)
        if not np.isfinite(fv) or fv < 0:
            raise ValueError("lb_hz_values must be finite and nonnegative")
        lbs.append(fv)
    if not spectra or len(spectra) != len(lbs) or not all(isinstance(s, Spectrum1D) for s in spectra):
        raise ValueError("plot_apodization requires matching nonempty Spectrum1D and lb_hz_values")
    if len({s.nucleus for s in spectra}) != 1:
        raise ValueError("Apodization spectra must have the same nucleus")
    if ymax is not None and (isinstance(ymax, (bool, np.bool_)) or not np.isfinite(ymax) or ymax <= 0):
        raise ValueError("ymax must be finite and positive")
    ref_idx = int(np.argmin(lbs))
    ref_lb = lbs[ref_idx]
    ref_spec = spectra[ref_idx]
    rx, ry = ref_spec.ppm, ref_spec.real
    rlo, rhi = ppm_range(reference, rx, "reference")
    window = np.flatnonzero((rx >= rlo) & (rx <= rhi))
    if not len(window):
        raise ValueError("Reference window contains no data points")
    peak = int(window[np.argmax(ry[window])])
    height = float(ry[peak])
    if height <= 0:
        raise ValueError("Reference peak height must be positive")
    factor = height / 100.0
    factors = [factor] * len(spectra)
    panel_regions = [None, *list(regions or [])]
    fig, axes = plt.subplots(len(panel_regions), 1, figsize=(11, 4.2 * len(panel_regions)),
                             squeeze=False, layout="constrained")
    axis_lo = min(float(s.ppm[0]) for s in spectra)
    axis_hi = max(float(s.ppm[-1]) for s in spectra)
    panel_records = []
    for idx, (ax, reg) in enumerate(zip(axes.flat, panel_regions)):
        lo, hi = bounds(np.array([axis_lo, axis_hi]), reg)
        shown_parts = []
        for s, lb in zip(spectra, lbs):
            ax.plot(s.ppm, s.real / factor, lw=.85, label=f"{lb:g} Hz")
            a, b = max(lo, float(s.ppm[0])), min(hi, float(s.ppm[-1]))
            if a <= b:
                shown_parts.append(np.r_[s.real[(s.ppm >= a) & (s.ppm <= b)],
                                         np.interp([a, b], s.ppm, s.real)] / factor)
        ax.axhline(0, color=".8", lw=.5)
        shown = np.concatenate(shown_parts)
        shown_max = float(np.max(shown))
        clipped = bool(ymax is not None and shown_max > ymax)
        if ymax is not None:
            low = min(0., float(np.min(shown, initial=0.)))
            bottom, top = low - .04 * (ymax - low), float(ymax)
        else:
            bottom, top = visible_ylim(spectra, lo, hi, factors)
        panel_title = (title or f"{spectrum_name(ref_spec)} | apodization comparison") if idx == 0 else f"Detail | {lo:g}–{hi:g} ppm"
        ax.set(xlim=(hi, lo), ylim=(bottom, top),
               xlabel=f"{ref_spec.nucleus} chemical shift / ppm",
               ylabel="Relative peak height", title=panel_title)
        note = f"Common scale: {reference_name} ({ref_lb:g} Hz) at {rx[peak]:.4f} ppm = 100; "
        note += f"vertically clipped above {ymax:g}" if clipped else "no vertical clipping"
        ax.text(.01, .97, note, transform=ax.transAxes, va="top", fontsize=8,
                color="#a02727" if clipped else "#35424a")
        draw_labels(ax, spectra, labels, factors)
        ax.legend(frameon=False, fontsize=8, loc="upper right")
        panel_records.append(dict(region_ppm=[lo, hi], ymax=float(ymax) if ymax is not None else None,
                                  clipped=clipped, displayed_maximum=shown_max))
    scale_record = dict(
        spectrum=spectrum_name(ref_spec),
        reference_name=reference_name,
        reference_lb_hz=ref_lb,
        reference_index=ref_idx,
        reference_window_ppm=[rlo, rhi],
        reference_ppm=float(rx[peak]),
        reference_intensity_au=height,
        reference_value=100,
        scale_factor_au_per_unit=factor,
        lb_hz_values=lbs,
        ymax=float(ymax) if ymax is not None else None,
        clipped=any(p["clipped"] for p in panel_records),
        displayed_maximum=max(p["displayed_maximum"] for p in panel_records),
        panels=panel_records,
    )
    return fig, scale_record


def plot_fit(ppm, observed, fitted, *, components=None, included_mask=None, title=None):
    """Show fitted separation and residuals, including any background component."""
    import matplotlib.pyplot as plt
    x, y, fit = (np.asarray(a, dtype=float) for a in [ppm, observed, fitted])
    if x.ndim != 1 or x.size < 2 or y.shape != x.shape or fit.shape != x.shape:
        raise ValueError("ppm, observed and fitted must be matching 1D arrays")
    if not all(np.isfinite(a).all() for a in [x, y, fit]):
        raise ValueError("Fit plot values must be finite")
    if not (np.all(np.diff(x) > 0) or np.all(np.diff(x) < 0)):
        raise ValueError("Fit ppm axis must be monotonic")
    if included_mask is not None:
        included_mask = np.asarray(included_mask)
        if included_mask.shape != x.shape or included_mask.dtype.kind != "b":
            raise ValueError("included_mask must be a boolean array matching ppm")
    component_values = {}
    for name, values in (components or {}).items():
        values = np.asarray(values, dtype=float)
        if values.shape != x.shape or not np.isfinite(values).all():
            raise ValueError(f"Invalid fit component: {name}")
        component_values[name] = values
    fig, (ax, residual) = plt.subplots(2, 1, figsize=(10, 6), sharex=True,
                                      gridspec_kw={"height_ratios": [3, 1]}, layout="constrained")
    ax.plot(x, y, color=".25", lw=.9, label="Observed")
    ax.plot(x, fit, color="#b55b2d", lw=1, label="Total fit")
    for name, values in component_values.items():
        ax.plot(x, values, lw=.8, ls="--", label=name)
    residual.plot(x, y - fit, lw=.8, color="#176b91")
    residual.axhline(0, lw=.5, color=".5")
    if included_mask is not None and not included_mask.all():
        excluded = np.flatnonzero(~included_mask)
        groups = np.split(excluded, np.where(np.diff(excluded) > 1)[0] + 1)
        for j, group in enumerate(groups):
            first, last = group[0], group[-1]
            a = (x[first - 1] + x[first]) / 2 if first else x[first]
            b = (x[last] + x[last + 1]) / 2 if last < len(x) - 1 else x[last]
            for panel in (ax, residual):
                panel.axvspan(a, b, color="#d6b47a", alpha=.28,
                              label="Excluded from fit" if panel is ax and j == 0 else None)
        fig.supxlabel("Shaded ranges were excluded from fitting. Observed data and residuals remain visible there.", fontsize=8)
    ax.set(ylabel="Intensity / a.u.", title=title or "Fitted separation")
    ax.legend(frameon=False, fontsize=8)
    residual.set(xlim=(float(x.max()), float(x.min())), xlabel="Chemical shift / ppm",
                 ylabel="Residual")
    return fig


def plot_integrals(spectrum, integrals):
    """Show every integration window, its flank baseline, and excluded regions.

    ``integrals`` is the list returned by ``measurements.measure``. Areas are
    reported directly from that result; plotting never recalculates them or
    silently changes how background/excluded overlaps were handled.
    """
    import matplotlib.pyplot as plt
    if not isinstance(spectrum, Spectrum1D) or not integrals:
        raise ValueError("Integral plots require a 1D spectrum and measured integrals")
    fig, axes = plt.subplots(len(integrals), 1, figsize=(10, 3.3 * len(integrals)),
                             squeeze=False, layout="constrained")
    for ax, result in zip(axes.flat, integrals):
        lo, hi = result["region"]
        baseline_info = result["baseline"]
        flank_regions = baseline_info["regions"]
        left = min(lo, min(r[0] for r in flank_regions))
        right = max(hi, max(r[1] for r in flank_regions))
        padding = (right - left) * .05
        left, right = max(spectrum.ppm[0], left - padding), min(spectrum.ppm[-1], right + padding)
        selected = (spectrum.ppm >= left) & (spectrum.ppm <= right)
        x, y = spectrum.ppm[selected], spectrum.real[selected]
        baseline = (baseline_info["anchor_intensity"][0]
                    + baseline_info["slope"] * (x - baseline_info["anchor_ppm"][0]))
        ax.plot(x, y, color="#26343f", lw=.85, label="Measured")
        ax.plot(x, baseline, color="#b55b2d", ls="--", lw=1, label="Subtracted flank baseline")
        for j, region in enumerate(flank_regions):
            ax.axvspan(*region, color="#92b698", alpha=.22, label="Baseline flanks" if j == 0 else None)
        # Add integration/exclusion boundaries explicitly so filled areas never
        # bridge an excluded overlap or lose the fractional boundary samples.
        xx = np.unique(np.r_[x[(x > lo) & (x < hi)], lo, hi,
                             [v for r in result.get("exclude_regions", []) for v in r if lo < v < hi]])
        yy = np.interp(xx, spectrum.ppm, spectrum.real)
        bb = (baseline_info["anchor_intensity"][0]
              + baseline_info["slope"] * (xx - baseline_info["anchor_ppm"][0]))
        segments = included_segments((float(lo), float(hi)), result.get("exclude_regions", []))
        for j, (a, b) in enumerate(segments):
            m = (xx >= a) & (xx <= b)
            ax.fill_between(xx[m], bb[m], yy[m], color="#176b91", alpha=.25,
                            label="Net integrated signal" if j == 0 else None)
        for j, (a, b) in enumerate(result.get("exclude_regions", [])):
            if b > left and a < right:
                ax.axvspan(max(a, left), min(b, right), facecolor="#d6b47a", alpha=.4,
                           hatch="//", label="Excluded overlap" if j == 0 else None)
        ax.axvline(lo, color="#176b91", lw=.7)
        ax.axvline(hi, color="#176b91", lw=.7)
        raw, background, net = result["raw_area"], result["baseline_area"], result["net_area"]
        ax.set(xlim=(right, left), xlabel=f"{spectrum.nucleus} chemical shift / ppm", ylabel="Intensity / a.u.",
               title=f"{result['label']} | {lo:g}–{hi:g} ppm | raw {raw:.5g} − background {background:.5g} = net {net:.5g} a.u.·ppm")
        ax.legend(frameon=False, fontsize=8, loc="best")
    fig.suptitle("Integration regions and explicit background handling", fontsize=13)
    return fig
