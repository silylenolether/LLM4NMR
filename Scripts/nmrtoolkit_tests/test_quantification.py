import copy
import json

import numpy as np
import pytest

from nmrtoolkit.quantification import calibrate_qnmr


def settings():
    return dict(standard_mass_g=.001, standard_mw_g_mol=100,
                standard_signals={"Ar": {"area": 30, "protons": 3},
                                  "OMe": {"area": 90, "protons": 9}},
                reference="Ar", standard_name="Test standard",
                dose_source="Notebook: 1 mg delivered in solution",
                sample_basis="Entire recovered aliquot in tube A")


def test_known_amount_units_proton_counts_and_provenance():
    # 10 umol standard; area/H is 10. Analyte area/H is 20 -> 20 umol.
    cfg = settings()
    saved = copy.deepcopy(cfg)
    result = calibrate_qnmr(40, 2, molecular_weight_g_mol=250, **cfg)
    assert result["mg"] == pytest.approx(5)
    assert result["umol"] == pytest.approx(20)
    assert result["standard"]["umol"] == pytest.approx(10)
    assert result["standard"]["mass_g"] == .001
    assert result["standard"]["dose_source"] == cfg["dose_source"]
    assert result["sample_basis"] == cfg["sample_basis"]
    assert result["analyte"] == dict(area=40, protons=2, molecular_weight_g_mol=250)
    assert cfg == saved
    assert result["per_standard"]["OMe"]["umol"] == pytest.approx(20)
    assert result["per_standard"]["OMe"]["response_ratio_to_reference"] == pytest.approx(1)
    json.dumps(result, allow_nan=False)


def test_purity_applied_once_and_reference_is_not_averaged():
    cfg = settings()
    cfg["standard_signals"]["OMe"]["area"] = 180
    result = calibrate_qnmr(40, 2, purity=.8, molecular_weight_g_mol=250, **cfg)
    assert result["standard"]["umol"] == pytest.approx(8)
    assert result["mg"] == pytest.approx(4)
    assert result["umol"] == pytest.approx(16)
    assert result["per_standard"]["OMe"]["umol"] == pytest.approx(8)
    assert result["per_standard"]["OMe"]["response_ratio_to_reference"] == pytest.approx(2)
    cfg["reference"] = "OMe"
    other = calibrate_qnmr(40, 2, purity=.8, **cfg)
    assert other["umol"] == pytest.approx(8)
    assert other["per_standard"]["Ar"]["response_ratio_to_reference"] == pytest.approx(.5)


def test_zero_signal_single_standard_and_unknown_site_amounts():
    cfg = settings()
    cfg["standard_signals"].pop("OMe")
    zero = calibrate_qnmr(0, 2, molecular_weight_g_mol=250, **cfg)
    assert zero["umol"] == zero["mg"] == 0
    sites = calibrate_qnmr(40, 2, quantity_basis="sites", **cfg)
    assert sites["umol"] == pytest.approx(20)
    assert sites["mg"] is None
    assert sites["quantity_basis"] == "sites"
    proton_eq = calibrate_qnmr(40, 1, quantity_basis="proton_equivalents", **cfg)
    assert proton_eq["umol"] == pytest.approx(40)
    assert proton_eq["mg"] is None


@pytest.mark.parametrize("area", [-1, float("nan"), float("inf"), True, np.bool_(False), None])
def test_invalid_analyte_area(area):
    with pytest.raises(ValueError, match="area"):
        calibrate_qnmr(area, 2, **settings())


@pytest.mark.parametrize("key,value", [
    ("standard_mass_g", 0), ("standard_mass_g", -1),
    ("standard_mw_g_mol", float("nan")), ("standard_mw_g_mol", 0),
    ("purity", 0), ("purity", 1.01), ("purity", True),
    ("molecular_weight_g_mol", -100), ("molecular_weight_g_mol", float("inf")),
    ("standard_name", ""), ("dose_source", " "), ("sample_basis", None),
    ("reference", "missing"), ("reference", ""),
    ("standard_signals", {}), ("standard_signals", []),
    ("standard_signals", {"": {"area": 30, "protons": 3}}),
    ("standard_signals", {"Ar": {"area": 0, "protons": 3}}),
    ("standard_signals", {"Ar": {"area": 30, "protons": 0}}),
    ("standard_signals", {"Ar": {"area": float("inf"), "protons": 3}}),
    ("standard_signals", {"Ar": {"area": 30}}),
    ("standard_signals", {"Ar": {"area": 30, "protons": 3, "mass": 1}}),
    ("quantity_basis", "unknown"),
])
def test_invalid_calibration_inputs(key, value):
    cfg = settings()
    cfg[key] = value
    with pytest.raises(ValueError):
        calibrate_qnmr(40, 2, **cfg)


@pytest.mark.parametrize("protons", [0, -2, float("nan"), True])
def test_invalid_analyte_proton_count(protons):
    with pytest.raises(ValueError, match="protons"):
        calibrate_qnmr(40, protons, **settings())


def test_unknown_sites_require_explicit_h_basis_and_do_not_get_molecular_mass():
    with pytest.raises(ValueError, match="protons=1"):
        calibrate_qnmr(40, 2, quantity_basis="proton_equivalents", **settings())
    with pytest.raises(ValueError, match="molecules"):
        calibrate_qnmr(40, 2, quantity_basis="sites", molecular_weight_g_mol=250, **settings())


def test_reject_nonfinite_computed_amounts():
    cfg = settings()
    cfg["standard_mass_g"] = 1e308
    with pytest.raises(ValueError, match="finite numerical range"):
        calibrate_qnmr(40, 2, **cfg)
