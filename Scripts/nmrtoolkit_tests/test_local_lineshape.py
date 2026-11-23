"""Local phase/shape checks against independently generated complex profiles."""
from copy import deepcopy

import numpy as np
import pytest
from scipy.special import wofz

from nmrtoolkit import measurements
from nmrtoolkit.models import Spectrum1D


OBS = 500.0


def complex_lorentz(x, center=2.0, area=1.3, width_hz=1.2):
    gamma = width_hz / (2 * OBS)
    return area / (np.pi * (gamma + 1j * (x - center)))


def singlet_config(**component_changes):
    component = dict(label="signal", center_ppm=2.001,
                     center_bounds_ppm=[1.995, 2.005], fwhm_hz=1.0,
                     fwhm_bounds_hz=[.2, 5.0], gaussian_fwhm_hz=.8,
                     gaussian_fwhm_bounds_hz=[.1, 4.0])
    component.update(component_changes)
    return dict(region=[1.95, 2.05], components=[component])


def td_voigt(phase=.71):
    """Six explicit td lines; do not use the production multiplet helper."""
    x = np.linspace(1.94, 2.06, 1801)
    area, lorentz_hz, gaussian_hz = 1.7, 1.2, 1.5
    gamma = lorentz_hz / (2 * OBS)
    sigma = gaussian_hz / (2 * np.sqrt(2 * np.log(2)) * OBS)
    offsets = np.array([-10.65, -7.95, -1.35, 1.35, 7.95, 10.65])
    weights = np.array([1, 1, 2, 2, 1, 1]) / 8
    z = np.full(x.shape, .3 + .4j) + (.7 - .2j) * (x - 2)
    for offset, weight in zip(offsets, weights):
        argument = (x - 2 - offset / OBS + 1j * gamma) / (sigma * np.sqrt(2))
        z += area * weight * np.conj(wofz(argument)) / (sigma * np.sqrt(2 * np.pi))
    spectrum = Spectrum1D(x, z * np.exp(1j * phase), OBS,
                          metadata={"source": "independent complex td"})
    config = dict(region=[1.947, 2.053], components=[dict(
        label="td", shape="voigt", multiplicity="td", center_ppm=2.001,
        center_bounds_ppm=[1.995, 2.005], j_hz=[9.0, 3.0],
        j_bounds_hz=[[7, 11], [1.5, 4]], fwhm_hz=.9,
        fwhm_bounds_hz=[.2, 4], gaussian_fwhm_hz=1.2,
        gaussian_fwhm_bounds_hz=[.1, 4])])
    return spectrum, config


def test_supplied_phase_recovers_voigt_td_and_preserves_input():
    phase = .71
    spectrum, config = td_voigt(phase)
    original_signal = spectrum.signal.copy()
    original_ppm = spectrum.ppm.copy()
    original_config = deepcopy(config)
    original_metadata = deepcopy(spectrum.metadata)
    result = measurements.fit_local_lineshape(spectrum, config, phase_rad=phase)
    component = result["components"][0]
    assert result["converged"] and not result["warnings"]
    assert component["center_ppm"] == pytest.approx(2, abs=1e-7)
    assert component["area"] == pytest.approx(1.7, rel=1e-5)
    assert component["fwhm_hz"] == pytest.approx(1.2, rel=1e-4)
    assert component["gaussian_fwhm_hz"] == pytest.approx(1.5, rel=1e-4)
    assert component["j_hz"] == pytest.approx([9.3, 2.7], abs=1e-4)
    assert result["rms"] < 1e-6
    assert result["local_phase"]["method"] == "supplied phase"
    assert result["local_phase"]["phase_rad"] == phase
    np.testing.assert_array_equal(spectrum.signal, original_signal)
    np.testing.assert_array_equal(spectrum.ppm, original_ppm)
    assert spectrum.metadata == original_metadata
    assert config == original_config


def test_shape_comparison_is_invariant_to_known_global_rotation():
    phase, rotation = .71, -.43
    spectrum, config = td_voigt(phase)
    original_config = deepcopy(config)
    shifted = Spectrum1D(spectrum.ppm, spectrum.signal * np.exp(1j * rotation), OBS)
    first = measurements.compare_lineshapes(spectrum, config, phase_rad=phase)
    second = measurements.compare_lineshapes(shifted, config, phase_rad=phase + rotation)
    assert config == original_config
    for shape in ("lorentzian", "voigt"):
        a, b = first["fits"][shape], second["fits"][shape]
        assert a["converged"] and b["converged"]
        np.testing.assert_allclose(a["curves"]["observed"], b["curves"]["observed"],
                                   rtol=1e-13, atol=1e-12)
        for field in ("area", "included_area", "center_ppm", "fwhm_hz"):
            assert a["components"][0][field] == pytest.approx(b["components"][0][field], rel=1e-5)
        assert a["components"][0]["j_hz"] == pytest.approx(b["components"][0]["j_hz"], rel=1e-5)
    np.testing.assert_array_equal(first["fits"]["lorentzian"]["curves"]["observed"],
                                  first["fits"]["voigt"]["curves"]["observed"])


def test_anchor_phase_is_estimated_once_and_anchor_area_is_not_used(monkeypatch):
    x = np.linspace(1.94, 2.06, 1801)
    phase = .82
    z = (complex_lorentz(x) + .3 + .4j + (.7 - .2j) * (x - 2)) * np.exp(1j * phase)
    spectrum = Spectrum1D(x, z, OBS)
    anchor_config = dict(center=2., width=.04, center_bounds=[1.995, 2.005],
                         gamma_ppm=.0015, max_rms=.01)
    original_anchor = deepcopy(anchor_config)
    actual_fit = measurements.fit_complex_anchor
    calls = []

    def checked_anchor(*args):
        calls.append(args)
        record, curves = actual_fit(*args)
        record["area"] = 1e12  # The phase helper must not use this as a measured area.
        return record, curves

    monkeypatch.setattr(measurements, "fit_complex_anchor", checked_anchor)
    comparison = measurements.compare_lineshapes(spectrum, singlet_config(), phase_anchor=anchor_config)
    assert len(calls) == 1
    assert comparison["local_phase"]["phase_rad"] == pytest.approx(phase, abs=1e-7)
    assert comparison["local_phase"]["anchor"]["area"] == 1e12
    assert comparison["local_phase"]["anchor"]["normalized_rms"] < 1e-7
    assert comparison["fits"]["lorentzian"]["components"][0]["area"] == pytest.approx(1.3, rel=1e-5)
    assert comparison["fits"]["voigt"]["components"][0]["area"] == pytest.approx(1.3, rel=.01)
    assert anchor_config == original_anchor


def test_excluded_contaminant_is_visible_and_both_shapes_use_same_mask():
    x = np.linspace(1.94, 2.06, 2401)
    phase = -.55
    z = complex_lorentz(x) + .2
    contamination = (x >= 2.025) & (x <= 2.029)
    z[contamination] += 80
    config = singlet_config()
    config["exclude_regions"] = [[2.024, 2.030]]
    result = measurements.compare_lineshapes(Spectrum1D(x, z * np.exp(1j * phase), OBS),
                                             config, phase_rad=phase)
    left, right = (result["fits"][shape] for shape in ("lorentzian", "voigt"))
    np.testing.assert_array_equal(left["curves"]["included_mask"], right["curves"]["included_mask"])
    np.testing.assert_array_equal(left["curves"]["ppm"], right["curves"]["ppm"])
    np.testing.assert_array_equal(left["curves"]["observed"], right["curves"]["observed"])
    for fit in (left, right):
        curves = fit["curves"]
        assert not curves["included_mask"].all()
        assert np.max(curves["residual"][~curves["included_mask"]]) > 79
        assert fit["components"][0]["area"] == pytest.approx(1.3, rel=.01)
    row = result["comparison"][0]
    for key in ("area", "included_area"):
        lvalue, rvalue = left["components"][0][key], right["components"][0][key]
        assert row["lorentzian_" + key] == lvalue
        assert row["voigt_" + key] == rvalue
        assert row[key + "_change_percent"] == pytest.approx(100 * (rvalue / lvalue - 1))


def test_full_and_included_areas_match_analytic_lorentz_integral():
    x = np.linspace(1.98, 2.02, 4001)
    config = singlet_config(center_ppm=2.)
    config.update(region=[1.99, 2.01], exclude_regions=[[1.997, 2.003]])
    result = measurements.fit_local_lineshape(Spectrum1D(x, complex_lorentz(x), OBS), config)
    component = result["components"][0]
    gamma = 1.2 / (2 * OBS)
    expected = sum(1.3 / np.pi * (np.arctan((hi - 2) / gamma) - np.arctan((lo - 2) / gamma))
                   for lo, hi in [(1.99, 1.997), (2.003, 2.01)])
    assert component["area"] == pytest.approx(1.3, rel=1e-5)
    assert component["included_area"] == pytest.approx(expected, rel=1e-5)
    assert component["included_area"] < component["area"] / 4
    assert result["local_phase"]["method"] == "no additional correction"
    assert result["local_phase"]["phase_rad"] == 0


def test_comparison_retains_gaussian_bound_warning():
    x = np.linspace(1.94, 2.06, 1801)
    config = singlet_config(gaussian_fwhm_bounds_hz=[.3, 4.])
    result = measurements.compare_lineshapes(Spectrum1D(x, complex_lorentz(x), OBS), config)
    fit = result["fits"]["voigt"]
    assert fit["converged"]
    assert fit["components"][0]["gaussian_fwhm_hz"] == pytest.approx(.3, abs=1e-5)
    assert any("gaussian_fwhm_hz" in warning and "bound" in warning for warning in fit["warnings"])


@pytest.mark.parametrize("phase", [np.nan, np.inf, -np.inf, True, "not radians"])
def test_invalid_supplied_phase_fails_clearly(phase):
    x = np.linspace(1.94, 2.06, 101)
    with pytest.raises(ValueError, match="finite radians"):
        measurements.fit_local_lineshape(Spectrum1D(x, complex_lorentz(x), OBS),
                                          singlet_config(), phase_rad=phase)


def test_phase_choices_are_mutually_exclusive_and_distant_anchor_rejected():
    x = np.linspace(1.8, 2.2, 2001)
    spectrum = Spectrum1D(x, complex_lorentz(x), OBS)
    with pytest.raises(ValueError, match="not both"):
        measurements.compare_lineshapes(spectrum, singlet_config(), phase_rad=0,
                                         phase_anchor=dict(center=2, width=.04))
    with pytest.raises(ValueError, match="within the fit region"):
        measurements.fit_local_lineshape(spectrum, singlet_config(),
                                          phase_anchor=dict(center=2.1, width=.04))


def test_poor_anchor_fit_propagates_without_fallback():
    x = np.linspace(1.94, 2.06, 1801)
    z = complex_lorentz(x) + complex_lorentz(x, center=2.013, area=.8, width_hz=2.)
    spectrum = Spectrum1D(x, z * np.exp(.6j), OBS)
    with pytest.raises(ValueError, match="fit failed quality check"):
        measurements.compare_lineshapes(spectrum, singlet_config(), phase_anchor=dict(
            center=2, width=.04, center_bounds=[1.995, 2.005], max_rms=1e-5))


@pytest.mark.parametrize("bounds", [[1., 1.], [2., 1.]])
def test_degenerate_gaussian_bounds_fail_instead_of_producing_comparison(bounds):
    x = np.linspace(1.94, 2.06, 101)
    config = singlet_config(gaussian_fwhm_hz=1., gaussian_fwhm_bounds_hz=bounds)
    with pytest.raises(ValueError, match="gaussian_fwhm_hz"):
        measurements.compare_lineshapes(Spectrum1D(x, complex_lorentz(x), OBS), config)
