"""Absolute qNMR arithmetic from reviewed areas and a delivered standard dose."""
import numpy as np

from ._common import known_keys, positive


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value


def calibrate_qnmr(area, protons, *, standard_mass_g, standard_mw_g_mol,
                   standard_signals, reference, standard_name, dose_source,
                   sample_basis, purity=1.0, molecular_weight_g_mol=None,
                   quantity_basis="molecules"):
    """Return mg and umol using an explicitly chosen standard resonance.

    ``standard_signals`` maps each label to ``{area: ..., protons: ...}``.
    Areas must use the same scale and compatible integration/fit conventions.
    ``standard_mass_g`` is the delivered material mass; ``purity`` is its
    standard mass fraction, applied once. All other dose/transfer factors must
    already be included in that mass and documented in ``dose_source``.

    ``protons`` counts H per molecule or counted site. Use ``quantity_basis``
    ``"sites"`` for fragments, or ``"proton_equivalents"`` with protons=1 for
    unknown proton counts. Only molecules with a supplied molecular weight
    receive an mg result. Each standard signal produces its own result; the
    selected reference supplies the top-level result, without averaging.

    This function performs calibration arithmetic, not overlap, relaxation,
    phase or baseline correction. Those checks belong to the supplied areas.
    """
    if isinstance(area, (bool, np.bool_)):
        raise ValueError("area must be finite and nonnegative")
    try:
        area = float(area)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("area must be finite and nonnegative") from exc
    if not np.isfinite(area) or area < 0:
        raise ValueError("area must be finite and nonnegative")
    protons = positive(protons, "protons")
    mass = positive(standard_mass_g, "standard_mass_g")
    mw = positive(standard_mw_g_mol, "standard_mw_g_mol")
    purity = positive(purity, "purity")
    if purity > 1:
        raise ValueError("purity must be a mass fraction in (0, 1]")
    if quantity_basis not in ("molecules", "sites", "proton_equivalents"):
        raise ValueError("quantity_basis must be molecules, sites or proton_equivalents")
    if quantity_basis == "proton_equivalents" and protons != 1:
        raise ValueError("proton_equivalents requires protons=1")
    analyte_mw = None
    if molecular_weight_g_mol is not None:
        analyte_mw = positive(molecular_weight_g_mol, "molecular_weight_g_mol")
        if quantity_basis != "molecules":
            raise ValueError("molecular_weight_g_mol requires quantity_basis='molecules'")
    standard_name = _text(standard_name, "standard_name")
    dose_source = _text(dose_source, "dose_source")
    sample_basis = _text(sample_basis, "sample_basis")
    reference = _text(reference, "reference")
    if not isinstance(standard_signals, dict) or not standard_signals:
        raise ValueError("standard_signals must be a nonempty label-to-signal object")
    signals = {}
    for label, signal in standard_signals.items():
        _text(label, "standard signal label")
        known_keys(signal, {"area", "protons"}, f"standard signal {label}",
                   required={"area", "protons"})
        signals[label] = {key: positive(signal[key], f"{label}.{key}")
                          for key in ("area", "protons")}
    if reference not in signals:
        raise ValueError("reference must name a supplied standard signal")
    standard_umol = mass / mw * purity * 1e6
    chosen = signals[reference]
    reference_per_h = positive(chosen["area"] / chosen["protons"], "reference area per H")
    per_standard = {}
    for label, signal in signals.items():
        per_h = positive(signal["area"] / signal["protons"], f"{label} area per H")
        ratio = area / protons / per_h
        umol = ratio * standard_umol
        mg = None if analyte_mw is None else umol * analyte_mw / 1000
        response_ratio = per_h / reference_per_h
        if not all(np.isfinite(v) for v in (standard_umol, ratio, umol, response_ratio)
                   + (() if mg is None else (mg,))):
            raise ValueError("Calibration arithmetic exceeds finite numerical range")
        per_standard[label] = {
            **signal, "area_per_proton": per_h,
            "response_ratio_to_reference": response_ratio,
            "amount_ratio_to_standard": ratio, "mg": mg, "umol": umol,
        }
    selected = per_standard[reference]
    return {
        "mg": selected["mg"], "umol": selected["umol"],
        "reference": reference, "quantity_basis": quantity_basis,
        "sample_basis": sample_basis,
        "analyte": {"area": area, "protons": protons,
                    "molecular_weight_g_mol": analyte_mw},
        "standard": {"name": standard_name, "mass_g": mass,
                     "molecular_weight_g_mol": mw, "purity": purity,
                     "umol": standard_umol, "dose_source": dose_source},
        "per_standard": per_standard,
    }
