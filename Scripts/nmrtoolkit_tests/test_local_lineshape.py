"""Local phase/shape checks against independently generated complex profiles."""
from copy import deepcopy
import json

import numpy as np
import pytest
from scipy.special import wofz

from nmrtoolkit import lineshape, measurements
from nmrtoolkit.models import Spectrum1D
from nmrtoolkit.storage import json_default

OBS = 500.0


def complex_lorentz(x, center=2.0, area=1.3, width_hz=1.2):
    gamma = width_hz / (2 * OBS)
    return area / (np.pi * (gamma + 1j * (x - center)))


def singlet_config(*, fit_changes=None, **component_changes):
    component = dict(label="signal", center_ppm=2.001,
                     center_bounds_ppm=[1.995, 2.005], fwhm_hz=1.0,
                     fwhm_bounds_hz=[.2, 5.0])
    component.update(component_changes)
    cfg = dict(region=[1.95, 2.05], gaussian_fwhm_hz=.8,
               gaussian_fwhm_bounds_hz=[.1, 4.0], components=[component])
    if fit_changes:
        cfg.update(fit_changes)
    return cfg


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
    config = dict(
        region=[1.947, 2.053],
        gaussian_fwhm_hz=1.2,
        gaussian_fwhm_bounds_hz=[.1, 4],
        components=[dict(
            label="td", multiplicity="td", center_ppm=2.001,
            center_bounds_ppm=[1.995, 2.005], j_hz=[9.0, 3.0],
            j_bounds_hz=[[7, 11], [1.5, 4]], fwhm_hz=.9, fwhm_bounds_hz=[.2, 4],
        )],
    )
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
    actual_fit = lineshape.fit_complex_anchor
    calls = []

    def checked_anchor(*args, **kwargs):
        calls.append((args, kwargs))
        record, curves = actual_fit(*args, **kwargs)
        record["area"] = 1e12
        return record, curves

    monkeypatch.setattr(lineshape, "fit_complex_anchor", checked_anchor)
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
    z[(x >= 2.025) & (x <= 2.029)] += 80
    config = singlet_config(fit_changes={"exclude_regions": [[2.024, 2.030]]})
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
        assert row["lorentzian_" + key] == lvalue and row["voigt_" + key] == rvalue
        assert row[key + "_change_percent"] == pytest.approx(100 * (rvalue / lvalue - 1))


def test_full_and_included_areas_match_analytic_lorentz_integral():
    x = np.linspace(1.98, 2.02, 4001)
    config = {"shape": "lorentzian", "region": [1.99, 2.01], "exclude_regions": [[1.997, 2.003]],
              "components": [{"label": "signal", "center_ppm": 2., "center_bounds_ppm": [1.995, 2.005],
                              "fwhm_hz": 1.0, "fwhm_bounds_hz": [.2, 5.0]}]}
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


def test_comparison_retains_gaussian_bound_warning_and_rejects_bad_inputs():
    x = np.linspace(1.94, 2.06, 1801)
    config = singlet_config(fit_changes={"gaussian_fwhm_bounds_hz": [.3, 4.]})
    result = measurements.compare_lineshapes(Spectrum1D(x, complex_lorentz(x), OBS), config)
    fit = result["fits"]["voigt"]
    assert fit["converged"]
    assert fit["components"][0]["gaussian_fwhm_hz"] == pytest.approx(.3, abs=1e-5)
    assert any("gaussian_fwhm_hz" in w and "bound" in w for w in fit["warnings"])

    for phase in (np.nan, np.inf, True, "not radians"):
        with pytest.raises(ValueError, match="phase_rad"):
            measurements.fit_local_lineshape(Spectrum1D(x, complex_lorentz(x), OBS),
                                             singlet_config(), phase_rad=phase)
    for bounds in ([1., 1.], [2., 1.]):
        bad_cfg = singlet_config(fit_changes={"gaussian_fwhm_hz": 1., "gaussian_fwhm_bounds_hz": bounds})
        with pytest.raises(ValueError, match="gaussian_fwhm_bounds_hz"):
            measurements.compare_lineshapes(Spectrum1D(x, complex_lorentz(x), OBS), bad_cfg)
    for bad_shape_cfg in (
        singlet_config(fit_changes={"shape": "pseudo_voigt"}),
        singlet_config(shape="gaussian"),
    ):
        with pytest.raises(ValueError, match="Supported fit shapes"):
            measurements.compare_lineshapes(Spectrum1D(x, complex_lorentz(x), OBS), bad_shape_cfg)


def test_phase_choices_are_mutually_exclusive_and_poor_anchor_propagates():
    x = np.linspace(1.8, 2.2, 2001)
    spectrum = Spectrum1D(x, complex_lorentz(x), OBS)
    with pytest.raises(ValueError, match="not both"):
        measurements.compare_lineshapes(spectrum, singlet_config(), phase_rad=0,
                                        phase_anchor=dict(center=2, width=.04))
    with pytest.raises(ValueError, match="within the fit region"):
        measurements.fit_local_lineshape(spectrum, singlet_config(),
                                         phase_anchor=dict(center=2.1, width=.04))

    x_ov = np.linspace(1.94, 2.06, 1801)
    z_ov = (complex_lorentz(x_ov) + complex_lorentz(x_ov, center=2.013, area=.8, width_hz=2.)) * np.exp(.6j)
    with pytest.raises(ValueError, match="fit failed quality check"):
        measurements.compare_lineshapes(Spectrum1D(x_ov, z_ov, OBS), singlet_config(),
                                        phase_anchor=dict(center=2, width=.04,
                                                          center_bounds=[1.995, 2.005], max_rms=1e-5))


def test_compare_lineshapes_pools_voigt_shim_width_and_keeps_fixed_templates_invariant():
    x = np.linspace(1.94, 2.08, 2801)
    phase = 0.42
    sigma = 1.4 / (2 * np.sqrt(2 * np.log(2)) * OBS)
    z = np.full(x.shape, 0.1 - 0.05j)
    for center, area, l_hz in [(1.990, 2.2, 0.9), (2.025, 0.8, 1.5)]:
        gamma = l_hz / (2 * OBS)
        arg = (x - center + 1j * gamma) / (sigma * np.sqrt(2))
        z += area * np.conj(wofz(arg)) / (sigma * np.sqrt(2 * np.pi))
    spectrum = Spectrum1D(x, z * np.exp(1j * phase), OBS)
    config = {
        "region": [1.95, 2.07],
        "components": [
            {"label": "first", "center_ppm": 1.9905, "center_bounds_ppm": [1.985, 1.995], "fwhm_hz": 1.0},
            {"label": "second", "center_ppm": 2.0255, "center_bounds_ppm": [2.020, 2.030], "fwhm_hz": 1.2},
        ],
    }
    saved = deepcopy(config)
    comparison = measurements.compare_lineshapes(spectrum, config, phase_rad=phase)
    assert config == saved
    l_fit, v_fit = comparison["fits"]["lorentzian"], comparison["fits"]["voigt"]
    assert l_fit["converged"] and v_fit["converged"]
    assert l_fit["shared_gaussian"] is None
    assert all(c["shape"] == "lorentzian" and c["gaussian_fwhm_hz"] is None for c in l_fit["components"])
    assert v_fit["shared_gaussian"]["fwhm_hz"] == pytest.approx(1.4, rel=1e-4)
    assert v_fit["components"][0]["area"] == pytest.approx(2.2, rel=1e-4)
    assert v_fit["components"][1]["area"] == pytest.approx(0.8, rel=1e-4)
    assert v_fit["rms"] < l_fit["rms"] * 0.01
    json.dumps(comparison, default=json_default, allow_nan=False)

    # Frozen Voigt and Lorentzian templates stay strictly unchanged across both trials.
    sigma_t = 1.1 / (2 * np.sqrt(2 * np.log(2)) * OBS)
    gamma_t = 0.8 / (2 * OBS)
    arg_t = (x - 1.985 + 1j * gamma_t) / (sigma_t * np.sqrt(2))
    z_t = (0.1 + complex_lorentz(x, center=2.010, area=1.5, width_hz=1.2)
           + 0.6 * np.conj(wofz(arg_t)) / (sigma_t * np.sqrt(2 * np.pi))
           + complex_lorentz(x, center=2.045, area=0.4, width_hz=1.8))
    tmpl_cfg = {
        "region": [1.95, 2.07],
        "components": [
            {"label": "analyte", "center_ppm": 2.010, "center_bounds_ppm": [2.005, 2.015], "fwhm_hz": 1.1},
            {"label": "fixed_voigt", "fixed": np.bool_(True), "center_ppm": 1.985,
             "area": 0.6, "fwhm_hz": 0.8, "gaussian_fwhm_hz": 1.1},
            {"label": "fixed_lorentz", "fixed": True, "shape": "lorentzian", "center_ppm": 2.045,
             "area": 0.4, "fwhm_hz": 1.8},
        ],
    }
    saved_tmpl = deepcopy(tmpl_cfg)
    comp_t = measurements.compare_lineshapes(Spectrum1D(x, z_t, OBS), tmpl_cfg)
    assert tmpl_cfg == saved_tmpl
    lt, vt = comp_t["fits"]["lorentzian"], comp_t["fits"]["voigt"]
    for name, expected_shape in [("fixed_voigt", "voigt"), ("fixed_lorentz", "lorentzian")]:
        lc = next(c for c in lt["components"] if c["label"] == name)
        vc = next(c for c in vt["components"] if c["label"] == name)
        assert lc["shape"] == expected_shape and vc["shape"] == expected_shape
        assert lc["included_area"] == pytest.approx(vc["included_area"], rel=1e-15)
        np.testing.assert_array_equal(lt["curves"]["components"][name], vt["curves"]["components"][name])

    # Baseline-only comparison when all components have fixed=True allocates no unused Gaussian parameter.
    all_fixed_cfg = {
        "region": [1.95, 2.07],
        "components": tmpl_cfg["components"][1:],
    }
    comp_fixed = measurements.compare_lineshapes(Spectrum1D(x, z_t, OBS), all_fixed_cfg)
    for shape in ("lorentzian", "voigt"):
        f_res = comp_fixed["fits"][shape]
        assert f_res["converged"] and not f_res["warnings"]
        assert f_res["shared_gaussian"] is None
        assert f_res["diagnostics"]["correlations_available"] is True
        assert f_res["diagnostics"]["max_baseline_area_correlation"] is None


def test_local_phase_propagates_oversampling_factor_to_anchor_uncertainty():
    rng = np.random.default_rng(2026)
    x = np.linspace(1.94, 2.06, 2401)
    noise = rng.normal(0.0, 0.02, len(x)) + 1j * rng.normal(0.0, 0.02, len(x))
    z = (complex_lorentz(x, center=2.0, area=1.5, width_hz=1.2) + noise) * np.exp(0.35j)
    anchor_cfg = dict(center=2.0, width=0.04, center_bounds=[1.995, 2.005], gamma_ppm=0.0012, max_rms=0.05)

    spec_unit = Spectrum1D(x, z, OBS)
    spec_os4 = Spectrum1D(x, z, OBS, metadata={"diagnostics": {"oversampling_factor": 4.0}})
    spec_legacy = Spectrum1D(x, z, OBS, metadata={
        "source": {"valid_points": 65555},
        "settings": {"skip": 19, "nfft": 262144},
    })

    res_unit = measurements.fit_local_lineshape(spec_unit, singlet_config(), phase_anchor=anchor_cfg)
    res_os4 = measurements.fit_local_lineshape(spec_os4, singlet_config(), phase_anchor=anchor_cfg)
    res_legacy = measurements.fit_local_lineshape(spec_legacy, singlet_config(), phase_anchor=anchor_cfg)

    assert res_unit["local_phase"]["oversampling_factor"] == 1.0
    assert res_os4["local_phase"]["oversampling_factor"] == 4.0
    assert res_legacy["local_phase"]["oversampling_factor"] == pytest.approx(4.0, rel=1e-12)
    assert res_os4["local_phase"]["phase_rad"] == pytest.approx(res_unit["local_phase"]["phase_rad"], abs=1e-14)
    assert res_os4["local_phase"]["anchor"]["phase_std_deg"] == pytest.approx(
        2.0 * res_unit["local_phase"]["anchor"]["phase_std_deg"], rel=1e-12
    )
    assert res_legacy["local_phase"]["anchor"]["phase_std_deg"] == pytest.approx(
        res_os4["local_phase"]["anchor"]["phase_std_deg"], rel=1e-12
    )
