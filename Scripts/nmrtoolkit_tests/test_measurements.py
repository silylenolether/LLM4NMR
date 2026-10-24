import json
import numpy as np
import pytest
from scipy.special import voigt_profile

from nmrtoolkit.models import Spectrum1D
from nmrtoolkit.measurements import measure
from nmrtoolkit.storage import json_default


def lorentz(x, center, area, width_hz, obs=500):
    gamma = width_hz / (2 * obs)
    return area * gamma / (np.pi * ((x - center) ** 2 + gamma ** 2))


def test_integrals_exclusions_and_reference_sensitivity():
    x = np.linspace(0, 6, 6001)
    baseline = 3 + .5 * x
    # Exactly known plateaus; excluded central contamination must not be bridged.
    signal = baseline.copy()
    signal[(x >= 1.0) & (x <= 2.0)] += 10
    signal[(x >= 3.0) & (x <= 4.0)] += 20
    signal[(x > 3.4) & (x < 3.6)] += 100
    spectrum = Spectrum1D(x, signal, 500)
    result = measure(spectrum, {
        "integrals": [
            {"label": "reference", "region": [1.05, 1.95], "baseline_regions": [[.7, .9], [2.1, 2.3]], "protons": 2},
            {"label": "mixture", "region": [3.05, 3.95], "baseline_regions": [[2.7, 2.9], [4.1, 4.3]],
             "exclude_regions": [[3.4, 3.6]], "protons": 4}],
        "normalization": {"reference": "reference", "protons": 2}, "boundary_shift_ppm": .02})
    ref, mixture = result["integrals"]
    assert ref["net_area"] == pytest.approx(9, abs=1e-10)
    assert mixture["net_area"] == pytest.approx(14, abs=1e-10)
    assert mixture["normalized_H"] == pytest.approx(28 / 9)
    assert mixture["raw_area"] - mixture["baseline_area"] == pytest.approx(14)
    assert mixture["exclude_regions"] == [(3.4, 3.6)]
    for var in mixture["sensitivity"]:
        shift = var["boundary_shift_ppm"]
        assert var["normalized_H"] == pytest.approx(4 * (.7 + 2 * shift) / (.9 + 2 * shift))
    assert all(v["normalized_H"] == pytest.approx(2) for v in ref["sensitivity"])
    assert not spectrum.ppm.flags.writeable
    assert not spectrum.signal.flags.writeable
    json.dumps(result, default=json_default, allow_nan=False)


def test_peak_noise_and_apparent_couplings():
    x = np.linspace(0, 5, 25001)
    rng = np.random.default_rng(99)
    signal = rng.normal(0, .01, len(x)) + .05 * x
    for center in [1.98, 2., 2.02]:
        signal += lorentz(x, center, .02, 1)
    result = measure(Spectrum1D(x, signal, 500), {
        "peaks": {"regions": [[1.9, 2.1]], "noise_regions": [[.1, .9], [4., 4.8]], "snr": 10, "min_distance_hz": 4},
        "couplings": [{"label": "test triplet", "peaks_ppm": [2.02, 1.98, 2.]}]})
    found = result["peaks"]
    assert found["noise_std_mad"] == pytest.approx(.01, rel=.05)
    assert [p["ppm"] for p in found["peaks"]] == pytest.approx([1.98, 2, 2.02], abs=.0004)
    assert result["couplings"][0]["adjacent_spacings_hz"] == pytest.approx([10, 10])


def test_fit_overlap_recovers_triplet_coupling_and_component_areas():
    x = np.linspace(1.8, 2.3, 5001)
    y = .3 + .7 * (x - 2)
    for offset, weight in zip([-7.4 / 500, 0, 7.4 / 500], [.25, .5, .25]):
        y += lorentz(x, 2.015 + offset, 2.5 * weight, 1.4)
    y += lorentz(x, 2.035, .7, 2.0)
    result = measure(Spectrum1D(x, y, 500), {"fits": [{"label": "crowded triplet", "region": [1.9, 2.15],
        "components": [
            {"label": "triplet", "center_ppm": 2.014, "center_bounds_ppm": [2., 2.025],
             "multiplicity": "t", "j_hz": [7.0], "j_bounds_hz": [5., 10.], "fwhm_hz": 1.},
            {"label": "overlap", "center_ppm": 2.037, "center_bounds_ppm": [2.028, 2.05], "fwhm_hz": 2.5}]}]})
    fit = result["fits"][0]
    assert fit["converged"]
    assert not fit["warnings"]
    t, other = fit["components"]
    assert t["area"] == pytest.approx(2.5, rel=1e-5)
    assert t["center_ppm"] == pytest.approx(2.015, abs=1e-7)
    assert t["j_hz"] == pytest.approx([7.4], abs=1e-4)
    assert t["fwhm_hz"] == pytest.approx(1.4, rel=1e-4)
    assert other["area"] == pytest.approx(.7, rel=1e-5)
    assert fit["rms"] < 1e-7
    curves = fit["curves"]
    assert curves["fitted"] == pytest.approx(curves["baseline"] + sum(curves["components"].values()))
    json.dumps(result, default=json_default, allow_nan=False)


def test_proton_quintet_fit_recovers_binomial_weights_area_and_coupling():
    x = np.linspace(1.8, 2.2, 3001)
    center, area, coupling, width = 2.013, 1.7, 7.4, 1.2
    y = .2 + .4 * (x - 2)
    for offset, weight in zip([-2, -1, 0, 1, 2], [1, 4, 6, 4, 1]):
        y += lorentz(x, center + offset * coupling / 500, area * weight / 16, width)
    fit = measure(Spectrum1D(x, y, 500), {"fits": [{"region": [1.85, 2.15],
        "components": [{"label": "proton quintet", "center_ppm": 2.01,
                        "multiplicity": "quintet", "j_hz": [7.],
                        "j_bounds_hz": [5., 10.], "fwhm_hz": 1.}]}]})["fits"][0]
    component = fit["components"][0]
    assert fit["converged"] and not fit["warnings"]
    assert fit["rms"] < 1e-7
    assert component["center_ppm"] == pytest.approx(center, abs=1e-7)
    assert component["area"] == pytest.approx(area, rel=1e-5)
    assert component["j_hz"] == pytest.approx([coupling], abs=1e-4)
    assert component["fwhm_hz"] == pytest.approx(width, rel=1e-4)
    np.testing.assert_array_equal(component["line_weights"], np.array([1, 4, 6, 4, 1]) / 16)


def test_voigt_fit_excludes_declared_contaminant_and_preserves_residuals():
    x = np.linspace(0.8, 1.2, 4001)
    sigma = 1.5 / (2 * np.sqrt(2 * np.log(2)) * 500)
    y = .2 + 1.2 * voigt_profile(x - 1, sigma, 1.0 / (2 * 500))
    contamination = (x >= 1.019) & (x <= 1.023)
    y[contamination] += 50
    fit = measure(Spectrum1D(x, y, 500), {"fits": [{"region": [.9, 1.1], "exclude_regions": [[1.018, 1.024]],
        "components": [{"label": "voigt", "center_ppm": 1.001, "shape": "voigt",
                        "fwhm_hz": 1.3, "gaussian_fwhm_hz": 1.2}]}]})["fits"][0]
    c = fit["components"][0]
    assert fit["converged"]
    assert c["area"] == pytest.approx(1.2, rel=1e-5)
    assert c["fwhm_hz"] == pytest.approx(1., rel=1e-4)
    assert c["gaussian_fwhm_hz"] == pytest.approx(1.5, rel=1e-4)
    assert fit["rms"] < 1e-7
    assert np.max(fit["curves"]["residual"]) > 49
    assert not fit["curves"]["included_mask"].all()


def test_fixed_dd_and_bound_warning():
    x = np.linspace(0.9, 1.1, 2001)
    y = sum(lorentz(x, 1 + (a * 8 + b * 3) / 1000, .25, .6)
            for a in [-1, 1] for b in [-1, 1])
    fit = measure(Spectrum1D(x, y, 500), {"fits": [{"region": [.93, 1.07], "components": [
        {"label": "dd", "center_ppm": 1., "multiplicity": "dd", "j_hz": [8, 3], "fixed_j": True,
         "fwhm_hz": 1.2, "fwhm_bounds_hz": [1., 2.]}]}]})["fits"][0]
    assert fit["components"][0]["j_hz"] == [8, 3]
    assert fit["components"][0]["fixed_j"]
    assert any("fwhm_hz" in w for w in fit["warnings"])


def test_nonconvergence_is_reported():
    x = np.linspace(.8, 1.2, 2001)
    fit = measure(Spectrum1D(x, lorentz(x, 1., 1, 1), 500), {"fits": [{"region": [.9, 1.1], "max_nfev": 1,
        "components": [{"label": "s", "center_ppm": 1.01, "fwhm_hz": 3.}]}]})["fits"][0]
    assert not fit["converged"]
    assert any("did not converge" in w for w in fit["warnings"])


@pytest.mark.parametrize("recipe,match", [
    ({"peaks": {}}, "noise_regions"),
    ({"couplings": [{"peaks_ppm": [1, 1]}]}, "distinct"),
    ({"integrals": [{"label": "x", "region": [1, 2]}]}, "baseline_regions"),
    ({"normalization": {"reference": "missing", "protons": 1}}, "reference"),
    ({"boundary_shift_ppm": -1}, "boundary_shift"),
    ({"fits": [{"region": [1, 2], "components": [{"label": "x", "center_ppm": 1.5, "multiplicity": "t"}]}]}, "j_hz"),
    ({"fits": [{"region": [1, 2], "components": [{"label": "x", "center_ppm": 1.5,
                "multiplicity": "q5", "j_hz": [1.7]}]}]}, "Supported multiplicities"),
    ({"fits": [{"region": [1, 2], "exclude_regions": [[1, 2]], "components": []}]}, "samples"),
    ({"integral": []}, "Unknown measurement"),
    ({"integrals": [{"label": "x", "region": [1, 2], "baseline_regions": [[.2, .5], [2.5, 2.8]],
                     "proton": 2}]}, "Unknown integral"),
    ({"peaks": {"noise_region": [[.1, .2]]}}, "Unknown peaks"),
    ({"normalization": {"reference": "x", "H": 2}}, "Unknown normalization"),
    ({"couplings": [{"peaks": [1, 1.1]}]}, "Unknown coupling"),
    ({"fits": [{"region": [1, 2], "component": []}]}, "Unknown fit"),
    ({"fits": [{"region": [1, 2], "components": [{"label": "x", "center_ppm": 1.5,
                "area_bounds": [0, 1]}]}]}, "Unknown fit component"),
])
def test_invalid_measurement_requests_fail_clearly(recipe, match):
    x = np.linspace(0, 3, 3001)
    with pytest.raises(ValueError, match=match):
        measure(Spectrum1D(x, np.ones_like(x), 500), recipe)


def test_boundary_variation_outside_axis_is_explicit_not_silent_clipping():
    x = np.linspace(0, 3, 3001)
    y = np.ones_like(x)
    y[(x >= .01) & (x <= 1)] += 2
    result = measure(Spectrum1D(x, y, 500), {"boundary_shift_ppm": .02, "integrals": [
        {"label": "edge", "region": [.01, 1.], "baseline_regions": [[0, .005], [1.1, 1.2]]}]})
    sensitivity = result["integrals"][0]["sensitivity"]
    assert sensitivity[-1]["net_area"] is None
    assert "warning" in sensitivity[-1]
