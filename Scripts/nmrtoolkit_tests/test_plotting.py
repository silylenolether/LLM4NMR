import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from nmrtoolkit.models import Spectrum1D, Spectrum2D
from nmrtoolkit.plotting import (plot_spectrum, overlay, plot_apodization, plot_fit, plot_integrals,
                                 normalization_factors, report_spectrum, spectrum_name)
from nmrtoolkit.measurements import measure
from nmrtoolkit.storage import write_json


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


def test_report_spectrum_scales_to_named_reference_and_marks_clipping():
    x = np.linspace(0, 8, 8001)
    y = 4 * np.exp(-((x - 3.77) / .01)**2) + 10 * np.exp(-((x - 7.26) / .01)**2) + np.exp(-((x - 1.2) / .02)**2)
    spectrum = Spectrum1D(x, y, 500, metadata={"name": "Crude"})
    original = spectrum.signal.copy()
    fig, record = report_spectrum(spectrum, [3.7, 3.8], "TMB OMe", region=[0.5, 4.5],
                                  labels=[{"ppm": 1.2, "text": "U1"}])
    ax = fig.axes[0]
    assert record["reference_ppm"] == pytest.approx(3.77) and record["reference_intensity_au"] == pytest.approx(4)
    assert not record["clipped"] and "no vertical clipping" in ax.texts[0].get_text()
    assert ax.get_xlim() == (4.5, .5)
    np.testing.assert_allclose(ax.lines[0].get_ydata(), y * 25)  # full data retained, reference = 100
    assert ax.texts[1].xy[1] == pytest.approx(25)
    _, detail = report_spectrum(spectrum, [3.7, 3.8], "TMB OMe", region=[3.5, 7.5], ymax=50)
    assert detail["clipped"] and detail["displayed_maximum"] == pytest.approx(250)
    np.testing.assert_array_equal(spectrum.signal, original)
    with pytest.raises(ValueError, match="positive"):
        report_spectrum(spectrum, [5, 6], "baseline only")


@pytest.mark.parametrize("values,region,maximum,minimum,clipped", [
    ([0, 10, 0, 1], [1.5, 2.5], 50, 0, True),
    ([0, 10, 0, 1], [1.25, 1.5], 75, 50, True),
    ([0, 10, 0, -10], [2.25, 2.75], -25, -75, False),
], ids=["boundary-peak", "between-samples", "negative-boundary"])
def test_report_spectrum_accounts_for_crop_boundary_segments(
        values, region, maximum, minimum, clipped, tmp_path):
    spectrum = Spectrum1D(np.arange(4.), np.array(values), 500)
    fig, record = report_spectrum(spectrum, [.5, 1.5], "Reference", region=region, ymax=20)
    ax = fig.axes[0]
    assert record["displayed_maximum"] == pytest.approx(maximum)
    assert record["clipped"] is clipped
    expected_note = "vertically clipped above 20" if clipped else "no vertical clipping"
    assert expected_note in ax.texts[0].get_text()
    assert ax.get_ylim()[0] < minimum
    # The sidecar must remain valid even when the crop contains no sampled points.
    write_json(tmp_path / "scale.json", record)
    fig.savefig(tmp_path / "cropped.png")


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


@pytest.mark.parametrize("exclusions,expected", [
    ([], [(1.205, 2.795)]),
    ([[2.0, 2.4], [1.8, 2.1], [1.9, 2.0]], [(1.205, 1.8), (2.4, 2.795)]),
    ([[1.7, 1.9], [1.5, 1.7]], [(1.205, 1.5), (1.9, 2.795)]),
    ([[.9, 1.4], [2.6, 3.1], [.1, .5]], [(1.4, 2.6)]),
], ids=["no-exclusions", "overlapping", "touching", "crossing-window-edges"])
def test_integral_plot_area_matches_measurement_with_multiple_exclusions(exclusions, expected):
    x = np.linspace(0, 4, 2001)
    y = 3 + .4 * x
    y[(x >= 1) & (x <= 3)] += 10
    spectrum = Spectrum1D(x, y, 500)
    result = measure(spectrum, {"integrals": [{
        "label": "plateau", "region": [1.205, 2.795],
        "baseline_regions": [[.2, .8], [3.2, 3.8]], "exclude_regions": exclusions}]})
    fig = plot_integrals(spectrum, result["integrals"])
    paths = [path for collection in fig.axes[0].collections for path in collection.get_paths()]
    assert len(paths) == len(expected)
    shaded_area = 0.0
    for path, (lo, hi) in zip(paths, expected):
        vx, vy = path.vertices.T
        assert (vx.min(), vx.max()) == pytest.approx((lo, hi))
        # Polygon area checks the actual shading, independently of the interval helper.
        shaded_area += .5 * abs(np.sum(vx * np.roll(vy, -1) - np.roll(vx, -1) * vy))
    analytic_area = 10 * sum(hi - lo for lo, hi in expected)
    assert result["integrals"][0]["net_area"] == pytest.approx(analytic_area, abs=1e-10)
    assert shaded_area == pytest.approx(analytic_area, abs=1e-10)


def test_plot_apodization_common_scale_with_unsorted_lbs_and_clipping(tmp_path):
    obs = 500.0
    x = np.linspace(0.0, 8.0, 16001)
    lbs = [0.5, 0.0, 0.2]
    spectra = []
    for lb in lbs:
        gamma_ref = (1.0 + lb) / (2.0 * obs)
        gamma_solv = (1.2 + lb) / (2.0 * obs)
        y = (gamma_ref / (np.pi * ((x - 3.73) ** 2 + gamma_ref ** 2))
             + 2.5 * gamma_solv / (np.pi * ((x - 7.26) ** 2 + gamma_solv ** 2)))
        spectra.append(Spectrum1D(x, y, obs, metadata={"name": "CL-049"}))
    originals = [s.signal.copy() for s in spectra]

    fig, record = plot_apodization(
        spectra, lbs, [3.68, 3.78], "TMB OMe", regions=[[3.65, 3.81]],
        labels=[{"ppm": 3.73, "text": "TMB"}],
    )
    assert len(fig.axes) == 2
    assert record["reference_lb_hz"] == 0.0
    assert record["reference_index"] == 1
    assert record["reference_ppm"] == pytest.approx(3.73, abs=1e-3)
    assert not record["clipped"]

    ref_mask = (x >= 3.68) & (x <= 3.78)
    detail_ax = fig.axes[1]
    assert detail_ax.get_xlim() == pytest.approx((3.81, 3.65))
    assert [t.get_text() for t in detail_ax.get_legend().get_texts()] == ["0.5 Hz", "0 Hz", "0.2 Hz"]
    y_05, y_00, y_02 = (line.get_ydata()[ref_mask].max() for line in detail_ax.lines[:3])
    assert y_00 == pytest.approx(100.0, rel=1e-4)
    assert y_02 == pytest.approx(100.0 * 1.0 / 1.2, rel=1e-3)
    assert y_05 == pytest.approx(100.0 * 1.0 / 1.5, rel=1e-3)
    assert y_05 < y_02 < y_00

    fig_clip, rec_clip = plot_apodization(
        spectra, lbs, [3.68, 3.78], "TMB OMe", regions=[[3.65, 3.81]], ymax=120.0,
    )
    assert rec_clip["clipped"] is True
    assert rec_clip["panels"][0]["clipped"] is True
    assert rec_clip["panels"][1]["clipped"] is False
    assert "vertically clipped above 120" in fig_clip.axes[0].texts[0].get_text()
    assert "no vertical clipping" in fig_clip.axes[1].texts[0].get_text()
    for s, orig in zip(spectra, originals):
        np.testing.assert_array_equal(s.signal, orig)
    write_json(tmp_path / "apod_scale.json", rec_clip)
    fig_clip.savefig(tmp_path / "apod_clip.png")
