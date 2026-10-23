"""Matplotlib inspection window for processed spectra, with separate JSON state.

``Viewer`` uses the current backend (including Agg for tests). ``launch`` selects
QtAgg and opens a normal window with Matplotlib's navigation toolbar. Viewing,
labels, normalization and offsets never change the stored spectrum arrays.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
from matplotlib import colors

from .models import Spectrum1D, Spectrum2D
from .storage import load_spectrum, write_json
from .plotting import bounds, normalization_factors, draw_contours, draw_labels, spectrum_name


def _pair(text):
    values = [float(v) for v in text.replace(",", " ").split()]
    if len(values) != 2 or not np.isfinite(values).all() or values[0] == values[1]:
        raise ValueError("Enter two different finite ppm limits, separated by a space")
    return tuple(sorted(values))


def _fingerprint(spectrum):
    digest = hashlib.sha256()
    if isinstance(spectrum, Spectrum1D):
        digest.update(f"1d:{spectrum.nucleus}:{spectrum.obs_mhz}".encode())
        arrays = [spectrum.ppm, spectrum.signal]
    else:
        digest.update(f"2d:{spectrum.nucleus_x}:{spectrum.nucleus_y}:"
                      f"{spectrum.obs_mhz_x}:{spectrum.obs_mhz_y}".encode())
        arrays = [spectrum.ppm_x, spectrum.ppm_y]
        for name, values in spectrum.maps.items():
            digest.update(name.encode())
            arrays.append(values)
    for array in arrays:
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


class Viewer:
    """Testable display controller; one 2D spectrum or one/more 1D spectra.

    Annotation dictionaries contain ``ppm``, ``text``, optional ``spectrum``
    (zero-based overlay index), ``color``, and for 2D ``ppm_y``. Additional fields
    such as assignment confidence are retained, so stable unknown labels survive.
    """

    def __init__(self, spectra, annotations=None, state_path=None):
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Button, TextBox, SpanSelector, RectangleSelector, RadioButtons

        if isinstance(spectra, (str, Path, Spectrum1D, Spectrum2D)):
            spectra = [spectra]
        self.spectra = [load_spectrum(s) if isinstance(s, (str, Path)) else s for s in spectra]
        if not self.spectra or not all(isinstance(s, (Spectrum1D, Spectrum2D)) for s in self.spectra):
            raise ValueError("Provide processed Spectrum1D/Spectrum2D objects or toolkit NPZ paths")
        self.is_2d = isinstance(self.spectra[0], Spectrum2D)
        if self.is_2d and len(self.spectra) != 1:
            raise ValueError("Open one 2D spectrum at a time")
        if not self.is_2d and not all(isinstance(s, Spectrum1D) for s in self.spectra):
            raise ValueError("Cannot combine 1D and 2D spectra in one window")
        if not self.is_2d and len({s.nucleus for s in self.spectra}) != 1:
            raise ValueError("Overlay spectra must have the same nucleus")
        self.fingerprints = [_fingerprint(s) for s in self.spectra]
        self.state_path = Path(state_path) if state_path else None
        self.annotations = []
        if isinstance(annotations, (str, Path)):
            annotations = json.loads(Path(annotations).read_text(encoding="utf-8-sig"))
            if isinstance(annotations, dict):
                annotations = annotations.get("annotations", annotations)
        if annotations is not None:
            self.annotations = self._validate_labels(annotations)
        self.visible = [True] * len(self.spectra)
        self.normalization = None
        self.factors = [1.] * len(self.spectra)
        self.offset = 0.
        self.display = self.spectra[0].metadata.get("display", {})
        self.map_name = (self.display.get("map_name") or next(iter(self.spectra[0].maps))) if self.is_2d else None
        self.contour_fraction = float(self.display.get("contour_fraction", .02))
        if self.is_2d and self.map_name not in self.spectra[0].maps:
            raise ValueError(f"Display metadata names an unknown map: {self.map_name}")
        if not 0 < self.contour_fraction < 1:
            raise ValueError("Display contour_fraction must be between 0 and 1")
        self.armed_label = False
        self._ready = False
        self._updating = False
        self._label_artists = []
        self._contours = []
        self._legend_lookup = {}
        self.widgets = {}
        self.fig = plt.figure(figsize=(13.5, 8.5))
        self.fig.canvas.manager.set_window_title("LLM4NMR processed spectrum viewer")
        self.ax = self.fig.add_axes([.075, .242, .665, .623])
        self.status_artist = self.fig.text(.075, .025, "", fontsize=9, color="#35424a", va="bottom")
        self.summary_artist = self.fig.text(.075, .925, "", fontsize=10, va="top")
        self.fig.text(.785, .96, "Display controls", weight="bold", fontsize=12)

        def textbox(key, label, y, initial="", callback=None):
            box = TextBox(self.fig.add_axes([.82, y, .16, .029]), label + " ", initial=initial)
            box.label.set_fontsize(8)
            box.text_disp.set_fontsize(8)
            if callback:
                box.on_submit(lambda text: self._guard(callback, text))
            self.widgets[key] = box
            return box

        def button(key, label, x, y, width, callback):
            widget = Button(self.fig.add_axes([x, y, width, .032]), label)
            widget.label.set_fontsize(8)
            widget.on_clicked(lambda event: self._guard(callback))
            self.widgets[key] = widget
            return widget

        textbox("region", "F2 ppm" if self.is_2d else "ppm", .895)
        if self.is_2d:
            textbox("yregion", "F1 ppm", .854)
        button("focus", "Focus", .785, .807 if self.is_2d else .851, .09, self._focus_from_inputs)
        button("reset", "Reset", .89, .807 if self.is_2d else .851, .09, self.reset)

        if self.is_2d:
            textbox("contour", "Level", .758, str(self.contour_fraction), self.set_contour_fraction)
            map_names = list(self.spectra[0].maps)
            height = min(.14, .04 * len(map_names) + .02)
            radio = RadioButtons(self.fig.add_axes([.785, .585, .195, height]), map_names,
                                 active=map_names.index(self.map_name))
            for label in radio.labels:
                label.set_fontsize(8)
            radio.on_clicked(lambda name: self._guard(self.set_map, name))
            self.widgets["map"] = radio
            self.selector = RectangleSelector(self.ax, self._rectangle_selected, useblit=True,
                                               button=[1], minspanx=5, minspany=5,
                                               spancoords="pixels", interactive=False)
            self.overview = None
            self.lines = []
        else:
            button("fity", "Fit Y", .785, .807, .09, self.fit_y)
            button("raw", "Raw scale", .89, .807, .09, lambda: self.set_normalization(None))
            textbox("normalization", "Area ppm", .758, "")
            button("normalize", "Normalize to this area", .785, .716, .195, self._normalize_from_inputs)
            textbox("offset", "Offset", .67, "0", self.set_offset)
            textbox("trace", "Trace #", .625, "1")
            self.lines = []
            self.overview = self.fig.add_axes([.075, .105, .665, .075])
            self.overview.set_navigate(False)
            self.overview.tick_params(labelsize=8)
            self.overview.set_xlabel("Drag in overview to focus; ppm", fontsize=8)
            self.overview_lines = []
            for i, spectrum in enumerate(self.spectra):
                name = spectrum_name(spectrum, i)
                line, = self.ax.plot(spectrum.ppm, spectrum.real, lw=.75, label=f"{i + 1}: {name}")
                overview_line, = self.overview.plot(spectrum.ppm, spectrum.real, lw=.5, color=line.get_color())
                self.lines.append(line)
                self.overview_lines.append(overview_line)
            self.selector = SpanSelector(self.overview, self._span_selected, "horizontal",
                                          useblit=True, interactive=True, drag_from_anywhere=True,
                                          props={"alpha": .2, "facecolor": "#176b91"})
            legend = self.ax.legend(loc="upper right", framealpha=.9, fontsize=8)
            for i, (handle, text) in enumerate(zip(legend.get_lines(), legend.get_texts())):
                handle.set_picker(5)
                text.set_picker(True)
                self._legend_lookup[handle] = i
                self._legend_lookup[text] = i

        self.fig.text(.785, .56, "Labels (coordinates, not assignments)", fontsize=8)
        textbox("label_index", "Label #", .514, "")
        textbox("label_text", "Text", .468, "")
        button("place", "Place / move", .785, .422, .095, self._arm_label)
        button("edit", "Edit text", .89, .422, .09, self._edit_label_text)
        button("delete", "Delete label", .785, .38, .095, self._delete_selected_label)
        button("label_view", "Label view", .89, .38, .09, self._label_current_view)
        self.label_list = self.fig.text(.785, .36, "", fontsize=8, va="top")
        button("save", "Save state…", .785, .15, .095, self._save_dialog)
        button("load", "Load state…", .89, .15, .09, self._load_dialog)
        self.fig.text(.785, .125, "State includes labels and view settings.\nSaving never overwrites an existing file.",
                      fontsize=8, va="top")
        self.fig.text(.075, .98, "Processed spectrum viewer", fontsize=16, weight="bold", va="top")
        self.fig.canvas.mpl_connect("button_press_event", self._clicked)
        self.fig.canvas.mpl_connect("pick_event", self._picked)
        self.ax.callbacks.connect("xlim_changed", self._limits_changed)
        self.ax.callbacks.connect("ylim_changed", self._limits_changed)
        self.reset()
        if self.display.get("region") is not None:
            region = np.asarray(self.display["region"], dtype=float)
            if self.is_2d:
                if region.shape == (2,):
                    self.focus(*region, *region)
                elif region.shape == (2, 2):
                    self.focus(*region[0], *region[1])
                else:
                    raise ValueError("2D display region needs a ppm pair or separate F2/F1 pairs")
            else:
                self.focus(*region)
        self._update_label_list()
        self._ready = True
        toolbar = getattr(self.fig.canvas.manager, "toolbar", None)
        if toolbar:
            toolbar.push_current()
        if self.state_path and self.state_path.exists():
            self.load_state(self.state_path)

    def _guard(self, callback, *args):
        try:
            return callback(*args)
        except (ValueError, TypeError, IndexError, OSError, KeyError) as exc:
            self._status(str(exc), error=True)

    def _status(self, text, error=False):
        self.status_artist.set_text(str(text))
        self.status_artist.set_color("#a02727" if error else "#35424a")
        self.fig.canvas.draw_idle()

    def _validate_labels(self, labels):
        if not isinstance(labels, list):
            raise ValueError("Annotations must be a JSON list of label objects")
        clean = []
        for original in labels:
            if not isinstance(original, dict):
                raise ValueError("Each label must be an object with ppm and text")
            label = dict(original)
            si = label.get("spectrum", 0)
            if not isinstance(si, int) or not 0 <= si < len(self.spectra):
                raise ValueError("Label spectrum index is outside the overlay")
            if "region" in label:
                region = np.asarray(label["region"], dtype=float)
                expected_shape = (2, 2) if self.is_2d else (2,)
                if region.shape != expected_shape or not np.isfinite(region).all():
                    raise ValueError("Region label needs a ppm pair (1D) or separate F2/F1 pairs (2D)")
                pairs = region if self.is_2d else [region]
                spectrum = self.spectra[si]
                axes = [spectrum.ppm_x, spectrum.ppm_y] if self.is_2d else [spectrum.ppm]
                normalized = []
                for pair, axis in zip(pairs, axes):
                    lo, hi = sorted(map(float, pair))
                    if lo >= hi or lo < axis[0] or hi > axis[-1]:
                        raise ValueError("Region label must have positive width within the selected spectrum")
                    normalized.append([lo, hi])
                label["region"] = normalized if self.is_2d else normalized[0]
                label["ppm"] = float(np.mean(normalized[0]))
                if self.is_2d:
                    label["ppm_y"] = float(np.mean(normalized[1]))
            label["ppm"] = float(label["ppm"])
            if not np.isfinite(label["ppm"]) or not str(label["text"]).strip():
                raise ValueError("Labels need finite coordinates and nonempty text")
            label["text"] = str(label["text"])
            label["spectrum"] = si
            if not colors.is_color_like(label.get("color", "#473c67")):
                raise ValueError("Label color is not a Matplotlib color")
            if self.is_2d:
                label["ppm_y"] = float(label["ppm_y"])
                if not np.isfinite(label["ppm_y"]):
                    raise ValueError("2D labels need a finite ppm_y")
                s = self.spectra[0]
                if not s.ppm_x[0] <= label["ppm"] <= s.ppm_x[-1] or not s.ppm_y[0] <= label["ppm_y"] <= s.ppm_y[-1]:
                    raise ValueError("Label coordinates must lie within the spectrum")
            else:
                s = self.spectra[si]
                if not s.ppm[0] <= label["ppm"] <= s.ppm[-1]:
                    raise ValueError("Label coordinate must lie within the selected trace")
            clean.append(label)
        return clean

    def _full_bounds(self):
        if self.is_2d:
            s = self.spectra[0]
            return (float(s.ppm_x[0]), float(s.ppm_x[-1]))
        return (min(float(s.ppm[0]) for s in self.spectra), max(float(s.ppm[-1]) for s in self.spectra))

    def _set_input(self, key, value):
        widget = self.widgets[key]
        old = widget.eventson
        widget.eventson = False
        widget.set_val(value)
        widget.eventson = old

    def _limits_changed(self, ax):
        if self._updating:
            return
        lo, hi = sorted(self.ax.get_xlim())
        self._set_input("region", f"{lo:.5g} {hi:.5g}")
        if self.is_2d:
            yl, yh = sorted(self.ax.get_ylim())
            self._set_input("yregion", f"{yl:.5g} {yh:.5g}")
            # Toolbar pan/zoom/back can move outside the last cropped contours.
            # Rebuild contours for those newly visible data, not only on Focus.
            self._draw_2d()
        else:
            self._draw_labels()

    def focus(self, lo, hi, ylo=None, yhi=None):
        """Focus on ppm limits; 2D F1 limits are optional and default to current."""
        lo, hi = bounds(np.asarray(self._full_bounds()), (lo, hi))
        if self.is_2d:
            ylimits = self.ax.get_ylim() if ylo is None and yhi is None else (ylo, yhi)
            yl, yh = bounds(self.spectra[0].ppm_y, ylimits)
        toolbar = getattr(self.fig.canvas.manager, "toolbar", None)
        if self._ready and toolbar:
            toolbar.push_current()
        self._updating = True
        self.ax.set_xlim(hi, lo)
        if self.is_2d:
            self.ax.set_ylim(yh, yl)
        self._updating = False
        self._limits_changed(self.ax)
        if not self.is_2d:
            self.selector.extents = (lo, hi)
            self.fit_y()
        if self._ready and toolbar:
            toolbar.push_current()
        self.fig.canvas.draw_idle()

    def _focus_from_inputs(self):
        xr = _pair(self.widgets["region"].text)
        yr = _pair(self.widgets["yregion"].text) if self.is_2d else ()
        self.focus(*xr, *yr)

    def _span_selected(self, lo, hi):
        if hi > lo:
            self._guard(self.focus, lo, hi)

    def _rectangle_selected(self, first, last):
        if self.armed_label:
            return
        if None not in (first.xdata, last.xdata, first.ydata, last.ydata):
            self._guard(self.focus, first.xdata, last.xdata, first.ydata, last.ydata)

    def reset(self):
        """Reset view to all measured ppm values; retain labels/display settings."""
        lo, hi = self._full_bounds()
        if self.is_2d:
            s = self.spectra[0]
            self.focus(lo, hi, s.ppm_y[0], s.ppm_y[-1])
            self.ax.set(xlabel=f"F2 {s.nucleus_x} / ppm", ylabel=f"F1 {s.nucleus_y} / ppm")
            self._status("Drag a rectangle to focus, or use the toolbar to pan/zoom. Orange dashed contours are negative.")
        else:
            self.overview.set_xlim(hi, lo)
            self.focus(lo, hi)
            self._update_1d()
            self.ax.set_xlabel(f"{self.spectra[0].nucleus} chemical shift / ppm")
            self._status("Drag in the overview to focus. Click a legend entry to hide/show a trace. Toolbar: pan, zoom, back, save.")
        self._update_summary()

    def fit_y(self):
        """Fit visible 1D intensities inside the displayed ppm region."""
        if self.is_2d:
            return
        lo, hi = sorted(self.ax.get_xlim())
        values = []
        for i, (s, factor) in enumerate(zip(self.spectra, self.factors)):
            if not self.visible[i]:
                continue
            a, b = max(lo, s.ppm[0]), min(hi, s.ppm[-1])
            if a <= b:
                m = (s.ppm >= a) & (s.ppm <= b)
                values.extend((s.real[m] / factor + i * self.offset).tolist())
                values.extend((np.interp([a, b], s.ppm, s.real) / factor + i * self.offset).tolist())
        if values:
            bottom, top = min(0., min(values)), max(values)
            pad = max(top - bottom, abs(top) * .01, 1e-12) * .12
            self.ax.set_ylim(bottom - pad, top + pad * 2)
        self._draw_labels()
        self.fig.canvas.draw_idle()

    def _update_1d(self):
        for i, (s, factor) in enumerate(zip(self.spectra, self.factors)):
            yy = s.real / factor + i * self.offset
            self.lines[i].set_ydata(yy)
            self.lines[i].set_visible(self.visible[i])
            self.overview_lines[i].set_ydata(yy)
            self.overview_lines[i].set_visible(self.visible[i])
        for artist, i in self._legend_lookup.items():
            artist.set_alpha(1. if self.visible[i] else .25)
        self.overview.relim(visible_only=True)
        self.overview.autoscale_view(scalex=False, scaley=True)
        self.ax.set_ylabel("Intensity / a.u." if self.normalization is None else "Intensity / reference area")
        self.fit_y()
        self._update_summary()

    def set_visible(self, index, visible):
        if self.is_2d:
            raise ValueError("Trace visibility applies to 1D overlays")
        if not 0 <= index < len(self.spectra):
            raise ValueError("Trace index is outside the overlay")
        self.visible[index] = bool(visible)
        self._update_1d()

    def set_normalization(self, region):
        if self.is_2d:
            raise ValueError("Area normalization applies to 1D overlays")
        factors = normalization_factors(self.spectra, region)
        self.normalization = tuple(sorted(map(float, region))) if region is not None else None
        self.factors = factors
        self._set_input("normalization", "" if region is None else f"{self.normalization[0]:g} {self.normalization[1]:g}")
        self._update_1d()

    def _normalize_from_inputs(self):
        self.set_normalization(_pair(self.widgets["normalization"].text))

    def set_offset(self, offset):
        offset = float(offset)
        if not np.isfinite(offset):
            raise ValueError("Offset must be finite")
        if self.is_2d:
            raise ValueError("Stack offsets apply to 1D overlays")
        self.offset = offset
        self._set_input("offset", f"{offset:g}")
        self._update_1d()

    def _draw_2d(self):
        previous, self._contours = self._contours, []
        for artist in previous:
            if artist.axes is not None:
                artist.remove()
        self._contours = draw_contours(self.ax, self.spectra[0], self.map_name, self.contour_fraction,
                                      self.ax.get_xlim(), self.ax.get_ylim())
        self._draw_labels()
        self._update_summary()
        self.fig.canvas.draw_idle()

    def set_map(self, name):
        if not self.is_2d or name not in self.spectra[0].maps:
            raise ValueError(f"Unknown 2D map: {name}")
        self.map_name = name
        radio = self.widgets["map"]
        old = radio.eventson
        radio.eventson = False
        radio.set_active(list(self.spectra[0].maps).index(name))
        radio.eventson = old
        self._draw_2d()

    def set_contour_fraction(self, fraction):
        fraction = float(fraction)
        if not np.isfinite(fraction) or not 0 < fraction < 1:
            raise ValueError("Contour fraction must be between 0 and 1")
        self.contour_fraction = fraction
        self._set_input("contour", f"{fraction:g}")
        self._draw_2d()

    def _update_summary(self):
        if self.is_2d:
            threshold = np.max(np.abs(self.spectra[0].maps[self.map_name])) * self.contour_fraction
            self.summary_artist.set_text(f"{spectrum_name(self.spectra[0])} | Map: {self.map_name}\n"
                                         f"Lowest contour: {threshold:.5g} a.u. ({self.contour_fraction:g} × full-map absolute maximum).\n"
                                         "F2 horizontal, F1 vertical. Positive blue; negative orange dashed.")
        else:
            text = "Original processed intensity" if self.normalization is None else (
                f"Display area normalization: {self.normalization[0]:g}–{self.normalization[1]:g} ppm "
                "(not absolute concentration)")
            self.summary_artist.set_text(f"{text} | Vertical offset: {self.offset:g}\n"
                                         "Stored arrays remain unchanged; fit Y includes all visible intensities.")

    def _draw_labels(self):
        for artist in self._label_artists:
            artist.remove()
        self._label_artists = draw_labels(self.ax, self.spectra, self.annotations, self.factors,
                                          self.offset, self.visible, self.map_name)

    def _update_label_list(self):
        lines = [f"{i + 1}. {label['text'][:25]} @ {label['ppm']:.4g}" for i, label in enumerate(self.annotations)]
        if len(lines) > 8:
            lines = lines[:7] + [f"… {len(self.annotations)} labels; enter any label # above"]
        self.label_list.set_text("\n".join(lines) if lines else "No labels yet. Enter text, then Place.")

    def add_label(self, ppm, text, spectrum=0, ppm_y=None, color=None):
        label = {"ppm": ppm, "text": text, "spectrum": spectrum}
        if ppm_y is not None:
            label["ppm_y"] = ppm_y
        if color is not None:
            label["color"] = color
        self.annotations.extend(self._validate_labels([label]))
        self._draw_labels()
        self._update_label_list()
        self.fig.canvas.draw_idle()
        return len(self.annotations) - 1

    def add_region_label(self, region, text, spectrum=0, color=None):
        """Label a 1D interval or 2D rectangle without changing spectral data."""
        label = {"region": region, "text": text, "spectrum": spectrum}
        if color is not None:
            label["color"] = color
        self.annotations.extend(self._validate_labels([label]))
        self._draw_labels()
        self._update_label_list()
        self.fig.canvas.draw_idle()
        return len(self.annotations) - 1

    def _label_current_view(self):
        """Explicitly label the current view; region selection alone adds no label."""
        text = self.widgets["label_text"].text.strip()
        if not text:
            raise ValueError("Enter label text first")
        spectrum = 0 if self.is_2d else int(self.widgets["trace"].text) - 1
        region = [list(self.ax.get_xlim()), list(self.ax.get_ylim())] if self.is_2d else list(self.ax.get_xlim())
        index = self.add_region_label(region, text, spectrum=spectrum)
        self._set_input("label_index", str(index + 1))
        self._status(f"Region label {index + 1} added for the current view. Save state to preserve it.")

    def delete_label(self, index):
        if not isinstance(index, int) or not 0 <= index < len(self.annotations):
            raise ValueError("Label index is outside the label list")
        del self.annotations[index]
        self._draw_labels()
        self._update_label_list()
        self.fig.canvas.draw_idle()

    def _selected_label(self):
        value = self.widgets["label_index"].text.strip()
        if not value:
            return None
        index = int(value) - 1
        if not 0 <= index < len(self.annotations):
            raise ValueError("Enter an existing label number, or leave blank for a new label")
        return index

    def _arm_label(self):
        if not self.widgets["label_text"].text.strip():
            raise ValueError("Enter label text first")
        self._selected_label()
        toolbar = getattr(self.fig.canvas.manager, "toolbar", None)
        if toolbar and toolbar.mode:
            if "pan" in str(toolbar.mode).lower():
                toolbar.pan()
            else:
                toolbar.zoom()
        self.armed_label = True
        if self.is_2d:
            self.selector.set_active(False)
        self._status("Click the spectrum to place this label. Blank Label # adds a new label; an existing number moves it.")

    def _clicked(self, event):
        if not self.armed_label or event.inaxes != self.ax or event.button != 1:
            return
        self._guard(self._place_at, event.xdata, event.ydata)

    def _place_at(self, ppm, ppm_y):
        index = self._selected_label()
        spectrum = 0 if self.is_2d else int(self.widgets["trace"].text) - 1
        label = {"ppm": ppm, "text": self.widgets["label_text"].text.strip(), "spectrum": spectrum}
        if self.is_2d:
            label["ppm_y"] = ppm_y
        if index is None:
            self.annotations.extend(self._validate_labels([label]))
            index = len(self.annotations) - 1
        else:
            previous = self.annotations[index]
            updated = {**previous, **label}
            if "region" in previous:
                # Moving a region keeps its width/height, centered at the click.
                delta = float(ppm) - previous["ppm"]
                if self.is_2d:
                    updated["region"] = [
                        (np.asarray(previous["region"][0]) + delta).tolist(),
                        (np.asarray(previous["region"][1]) + float(ppm_y) - previous["ppm_y"]).tolist()]
                else:
                    updated["region"] = (np.asarray(previous["region"]) + delta).tolist()
            self.annotations[index] = self._validate_labels([updated])[0]
        self._set_input("label_index", str(index + 1))
        self.armed_label = False
        if self.is_2d:
            self.selector.set_active(True)
        self._draw_labels()
        self._update_label_list()
        self._status(f"Label {index + 1} placed. Save state to preserve labels.")

    def _edit_label_text(self):
        index = self._selected_label()
        if index is None:
            raise ValueError("Enter the label number to edit")
        label = {**self.annotations[index], "text": self.widgets["label_text"].text.strip()}
        self.annotations[index] = self._validate_labels([label])[0]
        self._draw_labels()
        self._update_label_list()
        self.fig.canvas.draw_idle()

    def _delete_selected_label(self):
        index = self._selected_label()
        if index is None:
            raise ValueError("Enter the label number to delete")
        self.delete_label(index)
        self._set_input("label_index", "")

    def _picked(self, event):
        if event.artist in self._legend_lookup:
            index = self._legend_lookup[event.artist]
            self.set_visible(index, not self.visible[index])

    def save_state(self, path):
        """Save to a new JSON file, refusing to overwrite existing files."""
        value = {"schema": "nmrtoolkit-viewer-1", "spectra_sha256": self.fingerprints,
                 "annotations": self.annotations, "xlim": list(self.ax.get_xlim()),
                 "ylim": list(self.ax.get_ylim()), "visible": self.visible,
                 "normalization": self.normalization, "offset": self.offset,
                 "map_name": self.map_name, "contour_fraction": self.contour_fraction}
        write_json(path, value)
        self.state_path = Path(path)
        self._status(f"Saved labels and view: {Path(path).name}")

    def load_state(self, path):
        """Load saved view settings only when its spectrum fingerprints match."""
        state = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        if state.get("schema") != "nmrtoolkit-viewer-1" or state.get("spectra_sha256") != self.fingerprints:
            raise ValueError("This state belongs to different spectra or an unsupported format")
        labels = self._validate_labels(state["annotations"])
        visible = state["visible"]
        if len(visible) != len(self.spectra) or not all(isinstance(v, bool) for v in visible):
            raise ValueError("Invalid trace visibility in saved state")
        xlim = np.asarray(state["xlim"], dtype=float)
        ylim = np.asarray(state["ylim"], dtype=float)
        if xlim.shape != (2,) or ylim.shape != (2,) or not np.isfinite(np.r_[xlim, ylim]).all() or xlim[0] == xlim[1] or ylim[0] == ylim[1]:
            raise ValueError("Invalid plot limits in saved state")
        offset = float(state["offset"])
        if not np.isfinite(offset):
            raise ValueError("Invalid display offset in saved state")
        if self.is_2d:
            if state["map_name"] not in self.spectra[0].maps or not 0 < float(state["contour_fraction"]) < 1:
                raise ValueError("Invalid map/contour threshold in saved state")
        else:
            factors = normalization_factors(self.spectra, state["normalization"])
        # All validation precedes changing current state.
        self.annotations, self.visible, self.offset = labels, visible, offset
        toolbar = getattr(self.fig.canvas.manager, "toolbar", None)
        if toolbar:
            toolbar.push_current()
        if self.is_2d:
            self.map_name = state["map_name"]
            self.contour_fraction = float(state["contour_fraction"])
            self._set_input("contour", str(self.contour_fraction))
            radio = self.widgets["map"]
            old = radio.eventson
            radio.eventson = False
            radio.set_active(list(self.spectra[0].maps).index(self.map_name))
            radio.eventson = old
        else:
            self.normalization = tuple(state["normalization"]) if state["normalization"] is not None else None
            self.factors = factors
            self._update_1d()
            self._set_input("offset", f"{self.offset:g}")
            self._set_input("normalization", "" if self.normalization is None else " ".join(map(str, self.normalization)))
        # Panning beyond the data is a legitimate view, including an empty one.
        # Restore exact saved axes rather than clipping them through focus().
        self._updating = True
        self.ax.set_xlim(*xlim)
        self.ax.set_ylim(*ylim)
        self._updating = False
        self._limits_changed(self.ax)
        if not self.is_2d:
            self.selector.extents = tuple(sorted(xlim))
        if toolbar:
            toolbar.push_current()
        self._update_label_list()
        self.state_path = Path(path)
        self._status(f"Loaded labels and view: {Path(path).name}")

    def _save_dialog(self):
        from PySide6.QtWidgets import QFileDialog
        default = str(self.state_path.with_name(self.state_path.stem + "_new.json")) if self.state_path else "viewer_state.json"
        path, _ = QFileDialog.getSaveFileName(None, "Save new viewer state", default, "JSON (*.json)")
        if path:
            self.save_state(path)

    def _load_dialog(self):
        from PySide6.QtWidgets import QFileDialog
        path, _ = QFileDialog.getOpenFileName(None, "Load viewer state", str(self.state_path or ""), "JSON (*.json)")
        if path:
            self.load_state(path)


def launch(spectra, annotations=None, state_path=None):
    """Open a QtAgg window; use ``Viewer`` directly for headless/static checks."""
    import matplotlib
    matplotlib.use("QtAgg")
    import matplotlib.pyplot as plt
    viewer = Viewer(spectra, annotations=annotations, state_path=state_path)
    # A strong reference keeps callbacks/widgets alive for the whole window.
    viewer.fig._nmr_viewer = viewer
    plt.show()
    return viewer
