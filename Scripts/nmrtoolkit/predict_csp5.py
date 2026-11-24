"""Run the forward CSP5 models in an isolated Python environment."""

import json
import math
from pathlib import Path
import sys


def predict(smiles: str, *, solvent: str, conformers: int, workdir: Path,
            executable: str | None = None, temperature_k: float = 298.15) -> dict:
    """Return ppm per atom, indexed from zero in RDKit's explicit-H input order."""
    if conformers < 1:
        raise ValueError("Choose at least one conformer.")
    from .prediction_worker import run_worker
    request = {"smiles": smiles, "solvent": solvent, "conformers": conformers, "temperature_k": temperature_k}
    return run_worker("csp5", __file__, request, workdir, executable)


def _mapped_structure(mol):
    from rdkit import Chem

    copy = Chem.Mol(mol)
    for atom in copy.GetAtoms():
        atom.SetAtomMapNum(atom.GetIdx() + 1)
    return Chem.MolToSmiles(copy)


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
    shifts, models, states, warnings = [], {}, {}, []
    if any(a.GetIsotope() for a in molecule.GetAtoms()):
        warnings.append("Explicit isotope labels are present. The shift model has no isotope-effect term.")
    solvent_key = None
    for nucleus, atomic_num in [("1H", 1), ("13C", 6)]:
        atoms = {a.GetIdx() for a in molecule.GetAtoms() if a.GetAtomicNum() == atomic_num}
        if not atoms:
            continue
        result = csp5.predict_smiles(
            smiles, nucleus=nucleus, solvent=solvent, device="cpu",
            num_conformers=conformers, boltzmann_temperature_k=temperature_k, random_seed=42, num_workers=1,
        )
        if result.failures or len(result.molecule_records) != 1:
            raise RuntimeError(f"{nucleus}: {result.failures or 'no molecule record'}")
        if _mapped_structure(result.molecule_records[0].mol) != mapped:
            raise ValueError(f"CSP5 atom numbering differs from the input for {nucleus}.")
        rows = result.predictions
        if len(rows) != len(atoms) or set(rows["atom_index"]) != atoms:
            raise ValueError(f"CSP5 returned incomplete or duplicate {nucleus} atom assignments.")
        for row in rows.itertuples(index=False):
            isotope = molecule.GetAtomWithIdx(int(row.atom_index)).GetIsotope()
            if isotope and isotope != int(nucleus[:-1]):
                continue
            shift = float(row.shift_ppm)
            if not math.isfinite(shift):
                raise ValueError(f"Non-finite {nucleus} shift at atom {row.atom_index}.")
            shifts.append({"nucleus": nucleus, "atom_index": int(row.atom_index), "shift_ppm": shift})
        models[nucleus] = result.model_id
        states[nucleus] = len(result.conformer_mol_records) or 1
        warnings.extend(result.warnings)
        solvent_key = result.solvent_key
    if not shifts:
        raise ValueError("The candidate has no hydrogen or carbon atoms.")
    return {"engine": "CSP5", "version": csp5.__version__, "models": models,
            "rdkit_version": rdBase.rdkitVersion, "torch_version": str(torch.__version__),
            "solvent": solvent, "solvent_key": solvent_key,
            "conformers_requested": conformers, "conformers_used": states,
            "device": "cpu", "random_seed": 42, "temperature_K": temperature_k,
            "atom_index_convention": "Zero-based index in Chem.AddHs(Chem.MolFromSmiles(smiles)); atom map = index + 1",
            "mapped_smiles_explicit_h": mapped, "shifts": shifts, "warnings": list(dict.fromkeys(warnings))}


if __name__ == "__main__":
    from contextlib import redirect_stdout

    try:
        with redirect_stdout(sys.stderr):
            response = _run_in_engine(**json.load(sys.stdin))
        print(json.dumps(response, allow_nan=False))
    except Exception as error:
        sys.exit(str(error))
