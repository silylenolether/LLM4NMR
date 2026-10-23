import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from nmrtoolkit.models import Spectrum1D, Spectrum2D
from nmrtoolkit.plotting import plot_spectrum, overlay, plot_fit, plot_integrals, normalization_factors, spectrum_name
from nmrtoolkit.measurements import measure


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def test_normalized_overlay_preserves_values_and_physical_area():
    x = np.linspace(0, 10, 1001)
    y = 2 + x
    first, second = Spectrum1D(x, y, 500), Spectrum1D(x, y * 4, 500)
    first.metadata = {"sample": {"identifier": "CL-024-IntendedCrude2"}}
    assert spectrum_name(first) == "CL-024-IntendedCrude2"
    original = first.signal.copy()
    factors = normalization_factors([first, second], [2.035, 3.043])
    analytic = 2 * (3.043 - 2.035) + (3.043**2 - 2.035**2) / 2
    assert factors == pytest.approx([analytic, analytic * 4])
    fig = overlay([first, second], region=(2, 3), normalization=(2.035, 3.043), offset=3)
    assert fig.axes[0].get_xlim() == (3, 2)
    assert np.allclose(fig.axes[0].lines[1].get_ydata() - 3, fig.axes[0].lines[0].get_ydata())
    np.testing.assert_array_equal(first.signal, original)
    with pytest.raises(ValueError, match="positive"):
        normalization_factors([Spectrum1D(x, -y, 500)], [2, 3])
    with pytest.raises(ValueError, match="within"):
        normalization_factors([first], [-1, 3])


def test_static_2d_has_negative_contours_and_correct_orientation(tmp_path):
    x, y = np.linspace(0, 10, 70), np.linspace(0, 180, 80)
    xx, yy = np.meshgrid(x, y)
    data = np.exp(-((xx - 3)**2 / .04 + (yy - 40)**2 / 50)) - np.exp(-((xx - 7)**2 / .04 + (yy - 130)**2 / 50))
    spectrum = Spectrum2D(x, y, {"signed": data}, 500, 125, "1H", "13C")
    fig = plot_spectrum(spectrum, labels=[{"ppm": 7, "ppm_y": 130, "text": "Negative CH2"}])
    ax = fig.axes[0]
    assert ax.get_xlim() == (10, 0)
    assert ax.get_ylim() == (180, 0)
    assert len(ax.collections) == 2
    assert ax.collections[0].levels.min() > 0
    assert ax.collections[1].levels.max() < 0
    fig.savefig(tmp_path / "signed.png")
    fig.savefig(tmp_path / "signed.pdf")
    assert (tmp_path / "signed.png").stat().st_size > 10000
    rectangular = plot_spectrum(spectrum, region=((2, 8), (30, 150)))
    assert rectangular.axes[0].get_xlim() == (8, 2)
    assert rectangular.axes[0].get_ylim() == (150, 30)
    square = plot_spectrum(spectrum, region=(2, 8))
    assert square.axes[0].get_xlim() == (8, 2)
    assert square.axes[0].get_ylim() == (8, 2)
    np.testing.assert_array_equal(spectrum.maps["signed"], data)
    spectrum.metadata["display"] = {"region": [[2, 8], [30, 150]], "contour_fraction": .04, "map_name": "signed"}
    configured = plot_spectrum(spectrum)
    assert configured.axes[0].get_xlim() == (8, 2)
    assert configured.axes[0].get_ylim() == (150, 30)
    assert configured.axes[0].collections[0].levels[0] == pytest.approx(np.max(np.abs(data)) * .04)


def test_fit_plot_shows_background_residuals_and_excluded_overlap():
    x = np.linspace(1, 2, 50)
    baseline = np.ones_like(x) * 2
    peak = np.exp(-((x - 1.5) / .1)**2)
    fit = baseline + peak
    observed = fit + .1
    included = ~((x > 1.4) & (x < 1.5))
    fig = plot_fit(x, observed, fit, components={"background": baseline, "signal": peak}, included_mask=included)
    assert len(fig.axes[0].lines) == 4
    assert len(fig.axes[0].patches) == 1
    assert len(fig.axes[1].patches) == 1
    np.testing.assert_allclose(fig.axes[1].lines[0].get_ydata(), .1)
    with pytest.raises(ValueError, match="boolean"):
        plot_fit(x, observed, fit, included_mask=np.ones(len(x)))


def test_integral_plot_discloses_baseline_and_excluded_overlap(tmp_path):
    x = np.linspace(0, 4, 2001)
    y = 3 + .4 * x + np.exp(-((x - 2) / .1)**2)
    spectrum = Spectrum1D(x, y, 500)
    result = measure(spectrum, {"integrals": [{"label": "U1", "region": [1.6, 2.4],
                     "baseline_regions": [[1, 1.4], [2.6, 3]], "exclude_regions": [[1.9, 2.0]]}]})
    fig = plot_integrals(spectrum, result["integrals"])
    ax = fig.axes[0]
    assert "background" in ax.get_title()
    assert len(ax.patches) == 3  # two background flanks and excluded overlap
    assert len(ax.collections) == 2  # two disjoint integrated segments
    for collection in ax.collections:
        for path in collection.get_paths():
            vertices = path.vertices[:, 0]
            assert vertices.max() <= 1.9 or vertices.min() >= 2.0
    np.testing.assert_allclose(ax.lines[1].get_ydata(), 3 + .4 * ax.lines[1].get_xdata(), atol=1e-9)
    fig.savefig(tmp_path / "integral.png")
