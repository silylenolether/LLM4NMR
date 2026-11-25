"""Run the forward CSP5 models in an isolated Python environment."""

import json
import math
from pathlib import Path
import sys


def predict(molecules: list[str], *, solvent: str, conformers: int, workdir: Path,
            executable: str | None = None, temperature_k: float = 298.15) -> list[dict]:
    """One result per SMILES (ppm per atom, zero-based explicit-H input order), or {"error": ...}."""
    if conformers < 1:
        raise ValueError("Choose at least one conformer.")
    from .prediction_worker import run_worker
    request = {"molecules": molecules, "solvent": solvent, "conformers": conformers, "temperature_k": temperature_k}
    return run_worker("csp5", __file__, request, workdir, executable)["results"]


def _mapped_structure(mol):
    from rdkit import Chem

    copy = Chem.Mol(mol)
    for atom in copy.GetAtoms():
        atom.SetAtomMapNum(atom.GetIdx() + 1)
    return Chem.MolToSmiles(copy)


def _checked_rows(result, nucleus, atoms, mapped):
    """Prediction rows after the molecule, atom-numbering and completeness checks."""
    if result.failures or len(result.molecule_records) != 1:
        raise RuntimeError(f"{nucleus}: {result.failures or 'no molecule record'}")
    if _mapped_structure(result.molecule_records[0].mol) != mapped:
        raise ValueError(f"CSP5 atom numbering differs from the input for {nucleus}.")
    rows = result.predictions
    if len(rows) != len(atoms) or set(rows["atom_index"]) != atoms:
        raise ValueError(f"CSP5 returned incomplete or duplicate {nucleus} atom assignments.")
    return rows


def _run_in_engine(smiles, solvent, conformers, temperature_k=298.15):
    import csp5
    import torch
    from rdkit import Chem, rdBase

    # Small spectra have little parallel work per layer.
    torch.set_num_threads(min(4, torch.get_num_threads()))
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError("RDKit could not read the input SMILES.")
    molecule = Chem.AddHs(molecule)
    allowed = {"H", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Br", "I"}
    unknown = {a.GetSymbol() for a in molecule.GetAtoms()} - allowed
    if unknown:
        raise ValueError("Elements outside the CSP5 model vocabulary: " + ", ".join(sorted(unknown)))
    mapped = _mapped_structure(molecule)
    shifts, models, quantile_models, states, warnings = [], {}, {}, {}, []
    if any(a.GetIsotope() for a in molecule.GetAtoms()):
        warnings.append("Explicit isotope labels are present. The shift model has no isotope-effect term.")
    solvent_key = None
    options = dict(solvent=solvent, device="cpu", num_conformers=conformers,
                   boltzmann_temperature_k=temperature_k, random_seed=42, num_workers=1)
    for nucleus, atomic_num in [("1H", 1), ("13C", 6)]:
        atoms = {a.GetIdx() for a in molecule.GetAtoms() if a.GetAtomicNum() == atomic_num}
        if not atoms:
            continue
        result = csp5.predict_smiles(smiles, nucleus=nucleus, **options)
        rows = _checked_rows(result, nucleus, atoms, mapped)
        # Interval from the calibrated quantile model on the same seeded conformer ensemble.
        try:
            quantiles = csp5.predict_smiles(smiles, nucleus=nucleus, model_name=f"CSP5q-{nucleus}", **options)
            q = _checked_rows(quantiles, nucleus, atoms, mapped).set_index("atom_index")
            ensemble = [r.metadata for r in result.conformer_mol_records]
            if [r.metadata for r in quantiles.conformer_mol_records] != ensemble:
                raise ValueError("it used a different conformer ensemble")
            # 1.96 x upstream's Gaussian-equivalent SD, matching CASCADE's definition. The
            # calibrated quantiles have long tails, so the 2.5-97.5% interval is kept separately.
            half_width = {int(i): 1.96 * float(s) for i, s in q["shift_std_ppm"].items()}
            tails = {int(i): [float((r.shift_q02_ppm + r.shift_q03_ppm) / 2), float((r.shift_q97_ppm + r.shift_q98_ppm) / 2)]
                     for i, r in q.iterrows()}
            if not all(math.isfinite(w) and w > 0 for w in half_width.values()):
                raise ValueError("non-finite or non-positive interval width")
            quantile_models[nucleus] = quantiles.model_id  # its solvent warning repeats the point run's
        except Exception as error:
            half_width = {}
            warnings.append(f"{nucleus} uncertainty omitted: the CSP5q quantile run failed ({error}).")
        for row in rows.itertuples(index=False):
            isotope = molecule.GetAtomWithIdx(int(row.atom_index)).GetIsotope()
            if isotope and isotope != int(nucleus[:-1]):
                continue
            shift = float(row.shift_ppm)
            if not math.isfinite(shift):
                raise ValueError(f"Non-finite {nucleus} shift at atom {row.atom_index}.")
            entry = {"nucleus": nucleus, "atom_index": int(row.atom_index), "shift_ppm": shift}
            if int(row.atom_index) in half_width:
                entry["uncertainty_ppm"] = round(half_width[int(row.atom_index)], 3)
                entry["interval_95_ppm"] = [round(x, 3) for x in tails[int(row.atom_index)]]
            shifts.append(entry)
        models[nucleus] = result.model_id
        states[nucleus] = len(result.conformer_mol_records) or 1
        warnings.extend(result.warnings)
        solvent_key = result.solvent_key
    if not shifts:
        raise ValueError("The candidate has no hydrogen or carbon atoms.")
    response = {"engine": "CSP5", "version": csp5.__version__, "models": models,
                "rdkit_version": rdBase.rdkitVersion, "torch_version": str(torch.__version__),
                "solvent": solvent, "solvent_key": solvent_key,
                "conformers_requested": conformers, "conformers_used": states,
                "device": "cpu", "random_seed": 42, "temperature_K": temperature_k,
                "atom_index_convention": "Zero-based index in Chem.AddHs(Chem.MolFromSmiles(smiles)); atom map = index + 1",
                "mapped_smiles_explicit_h": mapped, "shifts": shifts, "warnings": list(dict.fromkeys(warnings))}
    if quantile_models:
        response["uncertainty"] = {"models": quantile_models, "definition": (
            "uncertainty_ppm = 1.96 x shift_std_ppm of the CSP5q model, a Gaussian-equivalent 95% half-width "
            "((q90 - q10)/2.563 plus conformer variance), on the same seeded conformer ensemble as the point "
            "model. interval_95_ppm = [q2.5, q97.5] from the calibrated quantiles (interpolated from the 2/3% "
            "and 97/98% quantiles); its long, mostly upper tails make it wider and asymmetric about shift_ppm, "
            "which stays the point-model value.")}
    return response


if __name__ == "__main__":
    from contextlib import redirect_stdout

    def _one(smiles, request):
        try:  # CSP5 caches loaded models, so later molecules reuse them.
            return _run_in_engine(smiles, **request)
        except Exception as error:
            return {"error": str(error)}

    try:
        request = json.load(sys.stdin)
        with redirect_stdout(sys.stderr):
            response = {"results": [_one(smiles, request) for smiles in request.pop("molecules")]}
        print(json.dumps(response, allow_nan=False))
    except Exception as error:
        sys.exit(str(error))
