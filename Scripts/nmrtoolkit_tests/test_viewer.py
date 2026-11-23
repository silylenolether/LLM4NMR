import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from nmrtoolkit.models import Spectrum1D, Spectrum2D
from nmrtoolkit.viewer import Viewer


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def pair():
    x = np.linspace(0, 12, 3001)
    y = np.exp(-((x - 2.2) / .05)**2) + 30 * np.exp(-((x - 7.26) / .03)**2)
    return [Spectrum1D(x, y, 500, metadata={"name": "Reference"}),
            Spectrum1D(x, 2 * y + .3 * np.exp(-((x - 2.5) / .06)**2), 500, metadata={"name": "Mixture"})]


def map_spectrum():
    x, y = np.linspace(0, 10, 60), np.linspace(0, 180, 80)
    xx, yy = np.meshgrid(x, y)
    z = np.exp(-((xx - 3)**2 / .05 + (yy - 40)**2 / 40)) - np.exp(-((xx - 7)**2 / .05 + (yy - 130)**2 / 40))
    return Spectrum2D(x, y, {"signed": z, "alternate": z * .5}, 500, 125, "1H", "13C")


def test_view_command_opens_demo_without_files_and_honors_explicit_path(tmp_path, monkeypatch):
    from nmrtoolkit.cli import main

    viewers = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("nmrtoolkit.viewer.launch",
                        lambda *args, **kwargs: viewers.append(Viewer(*args, **kwargs)))
    assert main(["view"]) == 0
    spectrum = viewers[0].spectra[0]
    assert "Synthetic" in spectrum.metadata["name"]
    peak_mask = (spectrum.real[1:-1] > spectrum.real[:-2]) & (spectrum.real[1:-1] > spectrum.real[2:])
    np.testing.assert_allclose(spectrum.ppm[1:-1][peak_mask], [1.25, 1.993, 2.007], atol=.0003)
    assert main(["view", "missing.npz"]) == 2
    assert len(viewers) == 1
    assert list(tmp_path.iterdir()) == []


def test_focus_fit_scale_labels_and_save_roundtrip_without_data_change(tmp_path):
    spectra = pair()
    originals = [s.signal.copy() for s in spectra]
    viewer = Viewer(spectra)
    viewer._span_selected(1.9, 2.8)
    assert viewer.ax.get_xlim() == pytest.approx([2.8, 1.9])
    viewer.ax.set_xlim(20, 15)
    viewer.save_state(tmp_path / "empty-1d.json")
    viewer.reset()
    viewer.load_state(tmp_path / "empty-1d.json")
    assert viewer.ax.get_xlim() == (20, 15)
    viewer.focus(1.9, 2.8)
    assert viewer.ax.get_ylim()[1] < 3  # dominant solvent outside the focused region
    viewer.set_normalization((2, 2.4))
    viewer.set_offset(4)
    viewer.set_visible(1, False)
    index = viewer.add_label(2.2, "U1 (unidentified)", color="#336699")
    viewer.annotations[index]["confidence"] = "Unidentified"
    state = tmp_path / "state.json"
    viewer.save_state(state)
    with pytest.raises(FileExistsError):
        viewer.save_state(state)
    viewer.delete_label(index)
    viewer.set_normalization(None)
    viewer.reset()
    viewer.load_state(state)
    assert viewer.annotations[0]["text"] == "U1 (unidentified)"
    assert viewer.annotations[0]["confidence"] == "Unidentified"
    assert viewer.visible == [True, False]
    assert viewer.offset == 4
    assert viewer.normalization == (2, 2.4)
    assert viewer.ax.get_xlim() == pytest.approx([2.8, 1.9])
    for spectrum, original in zip(spectra, originals):
        np.testing.assert_array_equal(spectrum.signal, original)
    viewer.fig.canvas.draw()


def test_click_label_edit_delete_and_legend_toggle():
    viewer = Viewer(pair())
    viewer.widgets["label_text"].set_val("U-new")
    viewer._arm_label()
    viewer._clicked(SimpleNamespace(inaxes=viewer.ax, button=1, xdata=2.5, ydata=.2))
    assert viewer.annotations[0]["ppm"] == 2.5
    assert viewer.widgets["label_index"].text == "1"
    viewer.widgets["label_text"].set_val("Tentative fragment")
    viewer._edit_label_text()
    assert viewer.annotations[0]["text"] == "Tentative fragment"
    viewer._delete_selected_label()
    assert viewer.annotations == []
    handle = next(iter(viewer._legend_lookup))
    viewer._picked(SimpleNamespace(artist=handle))
    assert not viewer.visible[0]
    with pytest.raises(ValueError, match="within"):
        viewer.add_label(50, "outside")


def test_invalid_state_or_region_fails_without_replacing_labels(tmp_path):
    viewer = Viewer(pair(), annotations=[{"ppm": 2.2, "text": "U1"}])
    original_xlim = viewer.ax.get_xlim()
    with pytest.raises(ValueError, match="overlap"):
        viewer.focus(30, 40)
    assert viewer.ax.get_xlim() == original_xlim
    viewer.save_state(tmp_path / "good.json")
    state = json.loads((tmp_path / "good.json").read_text())
    state["annotations"][0]["text"] = "Should not replace"
    state["spectra_sha256"][0] = "wrong"
    (tmp_path / "bad.json").write_text(json.dumps(state))
    with pytest.raises(ValueError, match="different"):
        viewer.load_state(tmp_path / "bad.json")
    assert viewer.annotations[0]["text"] == "U1"
    viewer._guard(viewer.focus, 30, 40)
    assert "overlap" in viewer.status_artist.get_text()


def test_2d_rectangle_signed_contours_map_and_toolbar_region_refresh(tmp_path):
    spectrum = map_spectrum()
    spectrum.metadata["display"] = {"map_name": "alternate", "contour_fraction": .04, "region": [[1, 9], [10, 170]]}
    original = spectrum.maps["signed"].copy()
    viewer = Viewer(spectrum)
    assert viewer.map_name == "alternate"
    assert viewer.contour_fraction == .04
    assert viewer.ax.get_xlim() == (9, 1)
    assert viewer.ax.get_ylim() == (170, 10)
    assert len(viewer._contours) == 2
    viewer._rectangle_selected(SimpleNamespace(xdata=2, ydata=20), SimpleNamespace(xdata=4, ydata=60))
    assert viewer.ax.get_xlim() == (4, 2)
    assert viewer.ax.get_ylim() == (60, 20)
    assert len(viewer._contours) == 1
    # These direct limit changes use the same callbacks as toolbar pan/back.
    viewer.ax.set_xlim(8, 6)
    viewer.ax.set_ylim(150, 110)
    assert len(viewer._contours) == 1
    assert viewer._contours[0].levels.max() < 0
    viewer.set_map("alternate")
    viewer.set_contour_fraction(.08)
    assert viewer.widgets["map"].value_selected == "alternate"
    assert float(viewer.widgets["contour"].text) == .08
    viewer.add_label(7, "Negative cross-peak", ppm_y=130)
    viewer.save_state(tmp_path / "map.json")
    viewer.reset()
    viewer.load_state(tmp_path / "map.json")
    assert viewer.ax.get_xlim() == (8, 6)
    assert viewer.ax.get_ylim() == (150, 110)
    assert viewer.map_name == "alternate"
    assert viewer.contour_fraction == .08
    viewer.ax.set_xlim(25, 15)
    assert viewer._contours == []
    viewer.save_state(tmp_path / "empty-map.json")
    viewer.reset()
    viewer.load_state(tmp_path / "empty-map.json")
    assert viewer.ax.get_xlim() == (25, 15)
    assert viewer._contours == []
    viewer.reset()
    assert len(viewer._contours) == 2
    np.testing.assert_array_equal(spectrum.maps["signed"], original)


def test_real_qt_canvas_toolbar_and_callbacks_offscreen(tmp_path):
    """Use an actual Qt backend/event loop; Agg tests alone cannot test the GUI."""
    output = tmp_path / "qt_viewer.png"
    script = """
import sys
from PySide6.QtWidgets import QApplication
app = QApplication([])  # Start Qt on its offscreen platform before Matplotlib checks for a desktop.
import matplotlib
matplotlib.use('QtAgg')
import numpy as np
import matplotlib.pyplot as plt
from nmrtoolkit.models import Spectrum1D
from nmrtoolkit.viewer import Viewer
x = np.linspace(0, 12, 3000)
y = np.exp(-((x-2.2)/.045)**2) + 20*np.exp(-((x-7.26)/.04)**2)
v = Viewer([Spectrum1D(x, y, 500, metadata={'name': 'Reference'}), Spectrum1D(x, y*1.2, 500, metadata={'name': 'Mixture'})])
v.fig.show()
QApplication.processEvents()
assert v.fig.canvas.manager.toolbar is not None
v.focus(1.8, 2.8)
v.add_label(2.2, 'U1 (unidentified)')
v.fig.canvas.manager.toolbar.back()
assert v.ax.get_xlim()[0] > 10
v.fig.canvas.manager.toolbar.forward()
assert v.ax.get_xlim()[0] < 3
v.fig.canvas.draw()
QApplication.processEvents()
assert v.fig.canvas.manager.window.grab().save(sys.argv[1])
plt.close(v.fig)
print('Qt render, toolbar back/forward, focus and label callbacks passed')
"""
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen", "MPLBACKEND": "QtAgg"}
    result = subprocess.run([sys.executable, "-c", script, str(output)], env=env,
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    assert output.stat().st_size > 20000


@pytest.mark.parametrize("two_dimensional", [False, True])
def test_region_label_view_save_load_and_data_preservation(tmp_path, two_dimensional):
    spectrum = map_spectrum() if two_dimensional else pair()[0]
    original = {name: values.copy() for name, values in spectrum.maps.items()} if two_dimensional else spectrum.signal.copy()
    viewer = Viewer(spectrum)
    viewer.focus(2, 4, 20, 60) if two_dimensional else viewer.focus(2, 4)
    assert viewer.annotations == []  # focusing does not silently create labels
    viewer.widgets["label_text"].set_val("U region (unidentified)")
    viewer._label_current_view()
    label = viewer.annotations[0]
    assert label["region"] == ([[2, 4], [20, 60]] if two_dimensional else [2, 4])
    assert label["ppm"] == 3
    if two_dimensional:
        assert label["ppm_y"] == 40
    assert any(artist in viewer.ax.patches for artist in viewer._label_artists)
    viewer._place_at(3.2, 42)
    moved = viewer.annotations[0]
    assert moved["ppm"] == pytest.approx(3.2)
    assert moved["region"][0] == pytest.approx([2.2, 4.2]) if two_dimensional else moved["region"] == pytest.approx([2.2, 4.2])
    path = tmp_path / "region-state.json"
    viewer.save_state(path)
    viewer.delete_label(0)
    viewer.load_state(path)
    assert viewer.annotations == [moved]
    with pytest.raises(ValueError, match="within"):
        viewer.add_region_label([[20, 30], [20, 60]] if two_dimensional else [20, 30], "outside")
    if two_dimensional:
        for name, values in original.items():
            np.testing.assert_array_equal(spectrum.maps[name], values)
    else:
        np.testing.assert_array_equal(spectrum.signal, original)
