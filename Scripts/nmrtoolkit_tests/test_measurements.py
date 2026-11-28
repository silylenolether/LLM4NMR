import json
import numpy as np
import pytest
from scipy.special import voigt_profile

from nmrtoolkit.lineshape import FIT_MULTIPLICITIES, fit_lineshape
from nmrtoolkit.measurements import measure, noise_mad
from nmrtoolkit.models import Spectrum1D
from nmrtoolkit.storage import json_default


def lorentz(x, center, area, width_hz, obs=500):
    gamma = width_hz / (2 * obs)
    return area * gamma / (np.pi * ((x - center) ** 2 + gamma ** 2))


def voigt(x, center, area, lorentz_hz, gauss_hz, obs=500):
    gamma = lorentz_hz / (2 * obs)
    sigma = gauss_hz / (2 * np.sqrt(2 * np.log(2)) * obs)
    return area * voigt_profile(x - center, sigma, gamma)


def test_integrals_exclusions_and_reference_sensitivity():
    x = np.linspace(0, 6, 6001)
    baseline = 3 + .5 * x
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
    result = measure(Spectrum1D(x, y, 500), {"fits": [{
        "label": "crowded triplet", "shape": "lorentzian", "region": [1.9, 2.15],
        "components": [
            {"label": "triplet", "center_ppm": 2.014, "center_bounds_ppm": [2., 2.025],
             "multiplicity": "t", "j_hz": [7.0], "j_bounds_hz": [5., 10.], "fwhm_hz": 1.},
            {"label": "overlap", "center_ppm": 2.037, "center_bounds_ppm": [2.028, 2.05], "fwhm_hz": 2.5}]}]})
    fit = result["fits"][0]
    assert fit["converged"] and not fit["warnings"]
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


def test_proton_quintet_and_deuterated_q5_fits_recover_weights_and_couplings():
    assert "q5" in FIT_MULTIPLICITIES and "ddd" in FIT_MULTIPLICITIES
    x = np.linspace(1.8, 2.2, 3001)
    y = .2 + .4 * (x - 2)
    for offset, weight in zip([-2, -1, 0, 1, 2], [1, 4, 6, 4, 1]):
        y += lorentz(x, 2.013 + offset * 7.4 / 500, 1.7 * weight / 16, 1.2)
    fit = fit_lineshape(Spectrum1D(x, y, 500), {
        "shape": "lorentzian", "region": [1.85, 2.15],
        "components": [{"label": "proton quintet", "center_ppm": 2.01,
                        "multiplicity": "quintet", "j_hz": [7.], "j_bounds_hz": [5., 10.], "fwhm_hz": 1.}],
    })
    c = fit["components"][0]
    assert fit["converged"] and not fit["warnings"]
    assert c["area"] == pytest.approx(1.7, rel=1e-5)
    assert c["j_hz"] == pytest.approx([7.4], abs=1e-4)
    np.testing.assert_array_equal(c["line_weights"], np.array([1, 4, 6, 4, 1]) / 16)

    xq = np.linspace(3.25, 3.37, 2401)
    yq = 0.05 + sum(lorentz(xq, 3.310 + m * 1.7 / 500.0, 0.9 * w / 9.0, 0.8)
                    for m, w in zip([-2, -1, 0, 1, 2], [1, 2, 3, 2, 1]))
    fit_q5 = fit_lineshape(Spectrum1D(xq, yq, 500.0), {
        "shape": "lorentzian", "region": [3.28, 3.34],
        "components": [{"label": "CHD2OD", "center_ppm": 3.311, "multiplicity": "q5",
                        "j_hz": [1.5], "j_bounds_hz": [0.5, 4.0], "fwhm_hz": 1.0}],
    })
    cq = fit_q5["components"][0]
    assert fit_q5["converged"] and not fit_q5["warnings"]
    assert cq["area"] == pytest.approx(0.9, rel=1e-5)
    assert cq["j_hz"] == pytest.approx([1.7], abs=1e-4)
    np.testing.assert_allclose(cq["line_weights"], np.array([1, 2, 3, 2, 1]) / 9.0)


def test_voigt_default_excludes_declared_contaminant_and_preserves_residuals():
    x = np.linspace(0.8, 1.2, 4001)
    y = .2 + voigt(x, 1.0, 1.2, 1.0, 1.5)
    y[(x >= 1.019) & (x <= 1.023)] += 50
    fit = measure(Spectrum1D(x, y, 500), {"fits": [{
        "region": [.9, 1.1], "exclude_regions": [[1.018, 1.024]],
        "gaussian_fwhm_hz": 1.2,
        "components": [{"label": "voigt", "center_ppm": 1.001, "fwhm_hz": 1.3}],
    }]})["fits"][0]
    c = fit["components"][0]
    assert fit["converged"] and not fit["warnings"]
    assert c["shape"] == "voigt"
    assert c["area"] == pytest.approx(1.2, rel=1e-5)
    assert c["fwhm_hz"] == pytest.approx(1.0, rel=1e-4)
    assert c["gaussian_fwhm_hz"] == pytest.approx(1.5, rel=1e-4)
    assert fit["rms"] < 1e-7
    assert np.max(fit["curves"]["residual"]) > 49
    assert not fit["curves"]["included_mask"].all()


def test_fixed_dd_and_nonconvergence_warnings():
    x = np.linspace(0.9, 1.1, 2001)
    y = sum(lorentz(x, 1 + (a * 8 + b * 3) / 1000, .25, .6) for a in [-1, 1] for b in [-1, 1])
    fit = fit_lineshape(Spectrum1D(x, y, 500), {
        "shape": "lorentzian", "region": [.93, 1.07],
        "components": [{"label": "dd", "center_ppm": 1., "multiplicity": "dd", "j_hz": [8, 3],
                        "fixed_j": True, "fwhm_hz": 1.2, "fwhm_bounds_hz": [1., 2.]}],
    })
    assert fit["components"][0]["j_hz"] == [8, 3] and fit["components"][0]["fixed_j"]
    assert any("fwhm_hz" in w for w in fit["warnings"])

    fit_nc = fit_lineshape(Spectrum1D(x, lorentz(x, 1., 1, 1), 500), {
        "shape": "lorentzian", "region": [.9, 1.1], "max_nfev": 1,
        "components": [{"label": "s", "center_ppm": 1.01, "fwhm_hz": 3.}],
    })
    assert not fit_nc["converged"]
    assert any("did not converge" in w for w in fit_nc["warnings"])


@pytest.mark.parametrize("recipe,match", [
    ({"peaks": {}}, "noise_regions"),
    ({"couplings": [{"peaks_ppm": [1, 1]}]}, "distinct"),
    ({"integrals": [{"label": "x", "region": [1, 2]}]}, "baseline_regions"),
    ({"normalization": {"reference": "missing", "protons": 1}}, "reference"),
    ({"integrals": [{"label": "r", "region": [1, 2], "baseline_regions": [[.2, .5], [2.5, 2.8]]}],
      "normalization": {"reference": "r", "protons": True}}, "protons"),
    ({"boundary_shift_ppm": -1}, "boundary_shift"),
    ({"fits": [{"region": [1, 2], "components": [{"label": "x", "center_ppm": 1.5, "multiplicity": "t"}]}]}, "j_hz"),
    ({"fits": [{"region": [1, 2], "components": [{"label": "x", "center_ppm": 1.5,
                "multiplicity": "octet", "j_hz": [1.7]}]}]}, "Supported multiplicities"),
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


def test_boundary_variation_outside_axis_and_noise_mad():
    x = np.linspace(0, 3, 3001)
    y = np.ones_like(x)
    y[(x >= .01) & (x <= 1)] += 2
    result = measure(Spectrum1D(x, y, 500), {"boundary_shift_ppm": .02, "integrals": [
        {"label": "edge", "region": [.01, 1.], "baseline_regions": [[0, .005], [1.1, 1.2]]}]})
    sensitivity = result["integrals"][0]["sensitivity"]
    assert sensitivity[-1]["net_area"] is None and "warning" in sensitivity[-1]

    xn = np.linspace(0.0, 5.0, 25001)
    rng = np.random.default_rng(12345)
    yn = rng.normal(0.0, 0.015, len(xn))
    r1, r2 = (xn >= 0.2) & (xn <= 1.0), (xn >= 3.8) & (xn <= 4.6)
    yn[r1] += 12.0 - 8.5 * xn[r1]
    yn[r2] += -4.0 + 15.0 * xn[r2]
    spec = Spectrum1D(xn, yn, 500.0)
    assert noise_mad(spec, []) is None
    assert noise_mad(spec, [[0.2, 1.0], [3.8, 4.6]]) == pytest.approx(0.015, rel=0.04)


def test_default_shared_gaussian_joint_fit_fixed_zero_and_mixed_lorentzian_broad_peak():
    x = np.linspace(3.40, 3.85, 9001)
    obs, true_g = 500.0, 1.35
    y = 0.15 - 0.2 * (x - 3.62)
    y += voigt(x, 3.520, 4.0, 0.70, true_g, obs)
    y += voigt(x, 3.526, 0.35, 1.40, true_g, obs)
    y += 0.5 * voigt(x, 3.580 - 3.2 / obs, 1.20, 0.95, true_g, obs)
    y += 0.5 * voigt(x, 3.580 + 3.2 / obs, 1.20, 0.95, true_g, obs)
    y += lorentz(x, 3.720, 2.50, 14.0, obs)
    spec = Spectrum1D(x, y, obs)

    # Zero extra config flags needed: default shape='voigt' shares one Gaussian shim width across Voigt components.
    fit = fit_lineshape(spec, {
        "region": [3.45, 3.80],
        "fwhm_bounds_hz": [0.1, 4.0],
        "components": [
            {"label": "major", "center_ppm": 3.5205, "center_bounds_ppm": [3.515, 3.523], "fwhm_hz": 0.9},
            {"label": "minor", "center_ppm": 3.5265, "center_bounds_ppm": [3.523, 3.532], "fwhm_hz": 1.1},
            {"label": "doublet", "center_ppm": 3.5805, "center_bounds_ppm": [3.570, 3.590],
             "multiplicity": "d", "j_hz": [6.0], "j_bounds_hz": [4.0, 9.0], "fwhm_hz": 1.0},
            {"label": "HDO", "shape": "lorentzian", "center_ppm": 3.721,
             "center_bounds_ppm": [3.70, 3.74], "fwhm_hz": 12.0, "fwhm_bounds_hz": [2.0, 25.0]},
        ],
    })
    assert fit["converged"] and not fit["warnings"]
    sg = fit["shared_gaussian"]
    assert sg["fwhm_hz"] == pytest.approx(true_g, rel=1e-4)
    assert sg["fixed"] is False and sg["at_bound"] is False
    assert sg["participating_components"] == ["major", "minor", "doublet"]

    by_label = {c["label"]: c for c in fit["components"]}
    assert by_label["major"]["area"] == pytest.approx(4.0, rel=1e-4)
    assert by_label["minor"]["area"] == pytest.approx(0.35, rel=1e-3)
    assert by_label["doublet"]["area"] == pytest.approx(1.20, rel=1e-4)
    assert by_label["doublet"]["j_hz"] == pytest.approx([6.4], abs=1e-3)
    assert by_label["HDO"]["area"] == pytest.approx(2.50, rel=1e-4)
    assert by_label["HDO"]["fwhm_hz"] == pytest.approx(14.0, rel=1e-4)
    assert by_label["HDO"]["gaussian_fwhm_hz"] is None
    for name in ("major", "minor", "doublet"):
        assert by_label[name]["gaussian_fwhm_hz"] == pytest.approx(true_g, rel=1e-4)

    # Fixed shared Gaussian at 0.0 Hz matches pure Lorentzian identically.
    x_l = np.linspace(1.90, 2.10, 2001)
    spec_l = Spectrum1D(x_l, 0.1 + lorentz(x_l, 2.0, 1.5, 1.2, obs), obs)
    pure_l = fit_lineshape(spec_l, {
        "shape": "lorentzian", "region": [1.94, 2.06],
        "components": [{"label": "s", "center_ppm": 2.001, "fwhm_hz": 1.0}],
    })
    zero_g = fit_lineshape(spec_l, {
        "region": [1.94, 2.06], "gaussian_fwhm_hz": 0.0, "fixed_gaussian": True,
        "components": [{"label": "s", "center_ppm": 2.001, "fwhm_hz": 1.0}],
    })
    assert zero_g["shared_gaussian"]["fixed"] is True and zero_g["shared_gaussian"]["fwhm_hz"] == 0.0
    assert zero_g["components"][0]["area"] == pytest.approx(pure_l["components"][0]["area"], rel=1e-12)
    np.testing.assert_allclose(zero_g["curves"]["fitted"], pure_l["curves"]["fitted"], rtol=1e-12, atol=1e-12)
    json.dumps(fit, default=json_default, allow_nan=False)


def test_baseline_degree_0_1_2_and_svd_correlation_and_rank_diagnostics():
    obs = 500.0
    x0 = np.linspace(0.9, 1.1, 2001)
    fit0 = fit_lineshape(Spectrum1D(x0, 2.5 + lorentz(x0, 1.0, 1.1, 1.0, obs), obs), {
        "shape": "lorentzian", "region": [0.94, 1.06], "baseline_degree": 0,
        "components": [{"label": "s", "center_ppm": 1.001, "fwhm_hz": 1.2}],
    })
    assert fit0["baseline_degree"] == 0 and np.ptp(fit0["curves"]["baseline"]) == 0.0
    assert fit0["components"][0]["area"] == pytest.approx(1.1, rel=1e-4)

    xg = np.linspace(2.55, 2.90, 7001)
    minor_true = 0.10
    yg = 0.2 + lorentz(xg, 2.80, 600.0, 1.6, obs) + lorentz(xg, 2.65, minor_true, 1.0, obs)
    spec_wing = Spectrum1D(xg, yg, obs)
    base_wing = {"shape": "lorentzian", "region": [2.61, 2.69], "fwhm_bounds_hz": [0.2, 4.0],
                 "components": [{"label": "minor", "center_ppm": 2.65, "center_bounds_ppm": [2.645, 2.655], "fwhm_hz": 1.0}]}
    fit_deg1 = fit_lineshape(spec_wing, {**base_wing, "baseline_degree": 1})
    fit_deg2 = fit_lineshape(spec_wing, {**base_wing, "baseline_degree": 2})
    assert abs(fit_deg1["components"][0]["area"] - minor_true) / minor_true > 0.05
    assert abs(fit_deg2["components"][0]["area"] - minor_true) / minor_true < 0.01
    assert not any("Strong parameter correlation" in w for w in fit_deg2["warnings"])

    xb = np.linspace(1.95, 2.05, 2001)
    fit_broad = fit_lineshape(Spectrum1D(xb, 0.5 + lorentz(xb, 2.0, 3.0, 22.0, obs), obs), {
        "shape": "lorentzian", "region": [1.97, 2.03], "baseline_degree": 2,
        "components": [{"label": "broad", "center_ppm": 2.0, "fwhm_hz": 20.0, "fwhm_bounds_hz": [5.0, 40.0]}],
    })
    assert fit_broad["diagnostics"]["max_baseline_area_correlation"] >= 0.90
    assert any("Strong parameter correlation" in w and "broad.area" in w and "baseline.quad" in w
               for w in fit_broad["warnings"])

    fit_rank = fit_lineshape(Spectrum1D(x0, 0.2 + lorentz(x0, 0.98, 1.0, 1.0, obs), obs), {
        "shape": "lorentzian", "region": [0.95, 1.05],
        "components": [
            {"label": "present", "center_ppm": 0.98, "center_bounds_ppm": [0.97, 0.99], "fwhm_hz": 1.0},
            {"label": "absent", "center_ppm": 1.03, "center_bounds_ppm": [1.02, 1.04], "fwhm_hz": 1.0, "area": 0.0},
        ],
    })
    assert any("Rank-deficient fit" in w for w in fit_rank["warnings"])
    assert fit_rank["diagnostics"]["correlations_available"] is False
    assert fit_rank["diagnostics"]["condition_number"] is None
    json.dumps(fit_rank, default=json_default, allow_nan=False)


def test_coupled_single_and_dual_isotope_satellites_and_out_of_window_fixed_parent():
    obs = 500.0
    x = np.linspace(3.50, 3.95, 9001)
    a_parent, f_13c, j_ch, iso_13c = 100.0, 0.0107, 145.0, -0.002
    branch_13c = a_parent * f_13c / (2.0 * (1.0 - f_13c))
    analyte_true = 0.40

    y = 0.1 + 0.05 * (x - 3.72) + voigt(x, 3.730, a_parent, 0.90, 0.80, obs)
    for sign in (-1.0, 1.0):
        y += voigt(x, 3.730 + iso_13c + sign * 0.5 * j_ch / obs, branch_13c, 0.90, 0.80, obs)
    for sign in (-0.5, 0.5):
        y += 0.5 * voigt(x, 3.585 + sign * 6.8 / obs, analyte_true, 1.05, 0.80, obs)
    spec = Spectrum1D(x, y, obs)

    fit_with_sat = fit_lineshape(spec, {
        "region": [3.53, 3.92],
        "components": [
            {"label": "TMB_OMe", "center_ppm": 3.730, "center_bounds_ppm": [3.725, 3.735], "fwhm_hz": 1.0,
             "satellites": [{"j_hz": j_ch, "total_fraction": f_13c, "isotope_shift_ppm": iso_13c}]},
            {"label": "analyte", "center_ppm": 3.585, "center_bounds_ppm": [3.578, 3.592],
             "multiplicity": "d", "j_hz": [6.5], "j_bounds_hz": [4.0, 9.0], "fwhm_hz": 1.0},
        ],
    })
    fit_no_sat = fit_lineshape(spec, {
        "region": [3.53, 3.92],
        "components": [
            {"label": "TMB_OMe", "center_ppm": 3.730, "center_bounds_ppm": [3.725, 3.735], "fwhm_hz": 1.0},
            {"label": "analyte", "center_ppm": 3.585, "center_bounds_ppm": [3.578, 3.592],
             "multiplicity": "d", "j_hz": [6.5], "j_bounds_hz": [4.0, 9.0], "fwhm_hz": 1.0},
        ],
    })
    assert fit_with_sat["converged"] and not fit_with_sat["warnings"]
    tmb, analyte = fit_with_sat["components"]
    assert abs(analyte["area"] - analyte_true) / analyte_true < 0.01
    assert fit_no_sat["components"][1]["area"] > analyte_true * 2.0
    assert tmb["area"] == pytest.approx(a_parent, rel=1e-4)
    assert tmb["satellite_area"] == pytest.approx(2.0 * branch_13c, rel=1e-4)
    assert tmb["total_area"] == pytest.approx(tmb["area"] + tmb["satellite_area"], rel=1e-12)
    assert tmb["total_included_area"] > tmb["included_area"] + 1.8 * branch_13c
    np.testing.assert_allclose(
        fit_with_sat["curves"]["fitted"],
        fit_with_sat["curves"]["baseline"] + sum(fit_with_sat["curves"]["components"].values()),
    )

    # Out-of-window fixed=True Voigt template combined with free shared-shim Voigt components.
    y_local = y + voigt(x, 3.612, 2.0, 0.85, 0.80, obs)
    fit_two_step = fit_lineshape(Spectrum1D(x, y_local, obs), {
        "region": [3.54, 3.63],
        "gaussian_fwhm_hz": 1.15,
        "components": [
            {"label": "TMB_parent_fixed", "fixed": True, "center_ppm": 3.730,
             "area": a_parent, "fwhm_hz": 0.90, "gaussian_fwhm_hz": 0.80,
             "satellites": [{"j_hz": j_ch, "total_fraction": f_13c, "isotope_shift_ppm": iso_13c}]},
            {"label": "analyte", "center_ppm": 3.585, "center_bounds_ppm": [3.578, 3.592],
             "multiplicity": "d", "j_hz": [6.5], "j_bounds_hz": [4.0, 9.0], "fwhm_hz": 1.0},
            {"label": "clean_ref", "center_ppm": 3.612, "center_bounds_ppm": [3.608, 3.616], "fwhm_hz": 0.9},
        ],
    })
    assert fit_two_step["converged"] and not fit_two_step["warnings"]
    assert fit_two_step["shared_gaussian"]["participating_components"] == ["analyte", "clean_ref"]
    assert fit_two_step["shared_gaussian"]["fwhm_hz"] == pytest.approx(0.80, rel=1e-3)
    fixed_tmb, local_analyte, clean_ref = fit_two_step["components"]
    assert fixed_tmb["fixed"] is True and fixed_tmb["gaussian_fwhm_hz"] == 0.80
    assert fixed_tmb["included_area"] < 0.30 * branch_13c
    assert fixed_tmb["total_included_area"] - fixed_tmb["included_area"] == pytest.approx(branch_13c, rel=0.02)
    assert abs(local_analyte["area"] - analyte_true) / analyte_true < 0.01
    assert clean_ref["area"] == pytest.approx(2.0, rel=1e-3)

    # Dual-isotope (13C + 29Si) satellites with bounded free 13C J_sat and fixed isotope shifts.
    x_si = np.linspace(-0.20, 0.25, 9001)
    a_si, f_c, f_si = 50.0, 0.0107, 0.0468
    sum_f = f_c + f_si
    y_si = 0.05 + lorentz(x_si, 0.040, a_si, 0.80, obs)
    for j_s, f_s, iso_s in [(118.4, f_c, -0.0022), (6.6, f_si, -0.0004)]:
        b_area = a_si * f_s / (2.0 * (1.0 - sum_f))
        for sign in (-1.0, 1.0):
            y_si += lorentz(x_si, 0.040 + iso_s + sign * 0.5 * j_s / obs, b_area, 0.80, obs)
    fit_si = fit_lineshape(Spectrum1D(x_si, y_si, obs), {
        "shape": "lorentzian", "region": [-0.15, 0.20],
        "components": [{
            "label": "TBS_Me", "center_ppm": 0.040, "fwhm_hz": 0.9,
            "satellites": [
                {"j_hz": 118.0, "total_fraction": f_c, "j_bounds_hz": [110.0, 125.0], "isotope_shift_ppm": -0.0022},
                {"j_hz": 6.6, "total_fraction": f_si, "isotope_shift_ppm": -0.0004},
            ],
        }],
    })
    assert fit_si["converged"] and not fit_si["warnings"]
    tbs = fit_si["components"][0]
    assert tbs["area"] == pytest.approx(a_si, rel=1e-4)
    assert tbs["satellite_area"] == pytest.approx(a_si * sum_f / (1.0 - sum_f), rel=1e-4)
    assert tbs["satellites"][0]["j_hz"] == pytest.approx(118.4, abs=1e-2)
    json.dumps(fit_si, default=json_default, allow_nan=False)


@pytest.mark.parametrize("config,match", [
    ({"region": [1, 2], "baseline_degree": 3, "components": [{"label": "a", "center_ppm": 1.5}]}, "baseline_degree"),
    ({"region": [1, 2], "components": [{"label": "a", "center_ppm": 1.5, "gaussian_fwhm_hz": 0.8}]}, "fit level"),
    ({"region": [1, 2], "shape": "lorentzian", "gaussian_fwhm_hz": 0.5,
      "components": [{"label": "a", "center_ppm": 1.5}]}, "free voigt"),
    ({"region": [1, 2], "gaussian_fwhm_hz": 0.0, "components": [{"label": "a", "center_ppm": 1.5}]}, "gaussian_fwhm_hz"),
    ({"region": [1, 2], "gaussian_fwhm_hz": 0.0, "gaussian_fwhm_bounds_hz": [0.1, 2.0], "fixed_gaussian": True,
      "components": [{"label": "a", "center_ppm": 1.5}]}, "fixed_gaussian"),
    ({"region": [1, 2], "components": [{"label": "a", "center_ppm": 1.5, "fixed": True}]}, "explicit nonnegative area"),
    ({"region": [1, 2], "components": [{"label": "a", "center_ppm": 1.5, "fixed": True, "area": 1.0}]}, "gaussian_fwhm_hz"),
    ({"region": [1, 2], "components": [{"label": "a", "center_ppm": 1.5, "fixed": True, "shape": "lorentzian",
                                        "area": 1.0, "gaussian_fwhm_hz": 1.4}]}, "lorentzian"),
    ({"region": [1, 2], "components": [{"label": "a", "center_ppm": 1.5, "multiplicity": "d", "j_hz": [7.0],
                                        "fixed_j": True, "j_bounds_hz": [1.0, 2.0]}]}, "fixed_j=True"),
    ({"region": [1, 2], "components": [{"label": "a", "center_ppm": 1.5, "j_bounds_hz": [5.0, 8.0]}]}, "singlet"),
    ({"region": [1, 2], "fwhm_bounds_hz": [2.0, 8.0],
      "components": [{"label": "a", "center_ppm": 1.5, "fwhm_hz": 1.0}]}, "a.fwhm_hz"),
    ({"region": [1, 2], "components": [{"label": "a", "center_ppm": 1.5, "satellites": []}]}, "nonempty"),
    ({"region": [1, 2], "components": [{"label": "a", "center_ppm": 1.5,
      "satellites": [{"j_hz": 140.0, "total_fraction": 0.6}, {"j_hz": 7.0, "total_fraction": 0.5}]}]}, "less than 1"),
])
def test_lineshape_contradictions_and_silent_hazards_raise(config, match):
    x = np.linspace(0.5, 2.5, 2001)
    spec = Spectrum1D(x, 1.0 + lorentz(x, 1.5, 1.0, 1.0), 500.0)
    with pytest.raises(ValueError, match=match):
        fit_lineshape(spec, config)


def test_omitted_fwhm_hz_clips_default_into_custom_fwhm_bounds():
    obs = 500.0
    x = np.linspace(1.0, 2.0, 4001)
    spec_broad = Spectrum1D(x, 0.2 + lorentz(x, 1.5, 2.0, 4.5, obs), obs)
    fit_broad = fit_lineshape(spec_broad, {
        "shape": "lorentzian", "region": [1.2, 1.8], "fwhm_bounds_hz": [2.0, 10.0],
        "components": [{"label": "broad", "center_ppm": 1.5}],
    })
    assert fit_broad["converged"] and not fit_broad["warnings"]
    assert fit_broad["components"][0]["fwhm_hz"] == pytest.approx(4.5, rel=1e-4)

    spec_narrow = Spectrum1D(x, 0.2 + lorentz(x, 1.5, 1.0, 0.30, obs), obs)
    fit_narrow = fit_lineshape(spec_narrow, {
        "shape": "lorentzian", "region": [1.4, 1.6],
        "components": [{"label": "narrow", "center_ppm": 1.5, "fwhm_bounds_hz": [0.1, 0.5]}],
    })
    assert fit_narrow["converged"] and not fit_narrow["warnings"]
    assert fit_narrow["components"][0]["fwhm_hz"] == pytest.approx(0.30, rel=1e-4)


def test_coarse_grid_included_area_uses_continuous_profile_and_never_exceeds_area():
    obs = 500.0
    x = np.linspace(1.70, 2.30, 601)
    assert np.isclose((x[1] - x[0]) * obs, 0.5)

    f_sat, j_sat = 0.011, 140.0
    branch_area = 1.0 * f_sat / (2.0 * (1.0 - f_sat))
    y_l = lorentz(x, 2.000, 1.0, 0.4, obs)
    for sign in (-1.0, 1.0):
        y_l += lorentz(x, 2.000 + sign * 0.5 * j_sat / obs, branch_area, 0.4, obs)
    spec_l = Spectrum1D(x, y_l, obs)

    fit_l = fit_lineshape(spec_l, {
        "region": [1.80, 2.20],
        "components": [{
            "label": "narrow_l", "fixed": True, "shape": "lorentzian",
            "center_ppm": 2.000, "area": 1.0, "fwhm_hz": 0.4,
            "satellites": [{"j_hz": j_sat, "total_fraction": f_sat}],
        }],
    })
    comp_l = fit_l["components"][0]
    gamma = 0.4 / (2.0 * obs)
    expected_parent = 2.0 * np.arctan(0.20 / gamma) / np.pi
    assert 0.0 <= comp_l["included_area"] <= comp_l["area"]
    assert 0.0 <= comp_l["total_included_area"] <= comp_l["total_area"]
    assert comp_l["included_area"] == pytest.approx(expected_parent, rel=1e-12)
    assert comp_l["total_included_area"] == pytest.approx(
        expected_parent + sum(
            branch_area * (np.arctan((2.20 - c_b) / gamma) - np.arctan((1.80 - c_b) / gamma)) / np.pi
            for c_b in (2.000 - 0.5 * j_sat / obs, 2.000 + 0.5 * j_sat / obs)
        ),
        rel=1e-12,
    )

    fit_l_excl = fit_lineshape(spec_l, {
        "region": [1.80, 2.20], "exclude_regions": [[1.9993, 2.0007]],
        "components": [{"label": "narrow_l", "fixed": True, "shape": "lorentzian",
                        "center_ppm": 2.000, "area": 1.0, "fwhm_hz": 0.4}],
    })
    expected_excl = 2.0 * (np.arctan(0.20 / gamma) - np.arctan(0.0007 / gamma)) / np.pi
    assert fit_l_excl["components"][0]["included_area"] == pytest.approx(expected_excl, rel=1e-12)

    y_v = voigt(x, 2.000, 1.0, 0.25, 0.30, obs)
    for sign in (-1.0, 1.0):
        y_v += voigt(x, 2.000 + sign * 0.5 * j_sat / obs, branch_area, 0.25, 0.30, obs)
    fit_v = fit_lineshape(Spectrum1D(x, y_v, obs), {
        "region": [1.80, 2.20],
        "components": [{
            "label": "narrow_v", "fixed": True, "shape": "voigt",
            "center_ppm": 2.000, "area": 1.0, "fwhm_hz": 0.25, "gaussian_fwhm_hz": 0.30,
            "satellites": [{"j_hz": j_sat, "total_fraction": f_sat}],
        }],
    })
    comp_v = fit_v["components"][0]
    assert 0.0 <= comp_v["included_area"] <= comp_v["area"]
    assert 0.0 <= comp_v["total_included_area"] <= comp_v["total_area"]
    x_fine = np.linspace(1.80, 2.20, 100001)
    fine_parent = float(np.trapezoid(voigt(x_fine, 2.000, 1.0, 0.25, 0.30, obs), x_fine))
    assert comp_v["included_area"] == pytest.approx(fine_parent, rel=1e-9)
