"""Optional adapter for the Jonas Lab's FullSSPrUCe Predictor and packaged models.

Upstream interface reviewed at thejonaslab/fullsspruce-public@de4fcad.
Run this worker using a prepared FullSSPrUCe Python environment.
"""

from __future__ import annotations

import contextlib
from importlib.metadata import version
import json
from math import isfinite
from pathlib import Path
import sys


def predict(smiles: str, *, solvent: str, conformers: int, workdir: Path,
            executable: str | None = None) -> dict:
    from .prediction_worker import run_worker

    return run_worker("fullsspruce", __file__, {"smiles": smiles, "solvent": solvent,
                      "conformers": conformers}, workdir, executable)


def _couplings(mol, records):
    """Report only the four coupling classes evaluated in the paper."""
    from rdkit import Chem

    distances = Chem.GetDistanceMatrix(mol)
    pairs = []
    for row in records:
        i, j = int(row["atom_idx1"]), int(row["atom_idx2"])
        distance = int(distances[i, j])
        symbols = "".join(sorted(mol.GetAtomWithIdx(k).GetSymbol() for k in (i, j)))
        if (symbols == "CH" and distance == 1) or (symbols == "HH" and 2 <= distance <= 4):
            pairs.append({"atom_index_1": i, "atom_index_2": j, "bond_count": distance,
                          "nuclei": symbols, "coupling_hz": float(row["coup_mu"]),
                          "uncertainty_hz": float(row["coup_std"])})
    return pairs


def _evaluate(request):
    try:
        from rdkit import Chem, rdBase
        import torch
        from fullsspruce.predictor import DEFAULT_MODELS, Predictor, defaultGeometry
    except ImportError as exc:
        raise RuntimeError(f"The selected Python needs the upstream FullSSPrUCe Conda environment: {exc}") from exc

    count = request["conformers"]
    if count < 1:
        raise ValueError("FullSSPrUCe requires a positive number of conformers.")
    source = Chem.MolFromSmiles(request["smiles"])
    if source is None or source.GetNumAtoms() == 0 or len(Chem.GetMolFrags(source)) != 1:
        raise ValueError("Provide one connected molecule.")
    mol = Chem.AddHs(source)
    if any(a.GetNumRadicalElectrons() for a in mol.GetAtoms()):
        raise ValueError("Radicals are outside the validated neutral closed-shell training domain.")
    atoms = [a.GetAtomicNum() for a in mol.GetAtoms()]
    props = [prop for prop, z in (("1H", 1), ("13C", 6)) if z in atoms]
    if not props:
        raise ValueError("The structure has no hydrogen or carbon nuclei.")
    warnings = ["The default FullSSPrUCe models have no solvent or temperature input."]
    if any(a.GetFormalCharge() for a in mol.GetAtoms()):
        warnings.append("The structure contains formal charges. Check experimental reference coverage.")
    stereo = Chem.FindPotentialStereo(source)
    if any(info.specified == Chem.StereoSpecified.Unspecified for info in stereo):
        warnings.append("Upstream ETKDG chooses a configuration for unspecified stereochemistry.")
    if len(atoms) > 64:
        warnings.append("The coupling checkpoint supports at most 64 atoms including hydrogen.")
    elif atoms.count(1) >= 2 or any(a.GetAtomicNum() == 6 and a.GetTotalNumHs(includeNeighbors=True)
                                    for a in mol.GetAtoms()):
        props.append("coupling")
    geometry = defaultGeometry(save_confs=True, num_threads=1)
    geometry.exp_config["num_confs"] = count
    engine = Predictor(models={prop: DEFAULT_MODELS[prop] for prop in props}, geometry=geometry,
                       use_gpu=False, num_workers=0)
    valid, reason = engine.is_valid_mol(mol, properties=props)
    if not valid:
        raise ValueError(f"FullSSPrUCe rejected the structure: {reason}")
    result, meta = engine.predict(mol, properties=props)
    shifts = [{"nucleus": prop, "atom_index": int(s["atom_idx"]),
               "shift_ppm": float(s["pred_mu"]), "uncertainty_ppm": float(s["pred_std"])}
              for prop in ("1H", "13C") for s in result.get(prop, [])]
    if {s["atom_index"] for s in shifts} != {i for i, z in enumerate(atoms) if z in (1, 6)}:
        raise ValueError("FullSSPrUCe returned an incomplete set of atom-indexed shifts.")
    couplings = _couplings(mol, result["coupling"]) if "coupling" in result else []
    if any(not isfinite(x["coupling_hz"]) or not isfinite(x["uncertainty_hz"]) for x in couplings):
        raise ValueError("Upstream returned nonfinite coupling parameters.")
    return {"engine": "FullSSPrUCe", "version": version("FullSSPrUCe"),
            "models": {p: Path(DEFAULT_MODELS[p]["checkpoint"]).name for p in props},
            "device": "cpu", "torch_version": str(torch.__version__), "rdkit_version": rdBase.rdkitVersion,
            "solvent_requested": request["solvent"], "solvent_model": "none", "temperature_K": None,
            "geometry": "Upstream ETKDG with MMFF optimization; uniformly averaged geometry features.",
            "conformers_requested": count, "conformers_generated": meta["mols_with_confs"][0].GetNumConformers(),
            "atom_index_basis": "0-based RDKit AddHs(MolFromSmiles(input)) order",
            "uncertainty_definition": "Standard deviations reported by the upstream models.",
            "shifts": shifts, "couplings": couplings, "warnings": warnings}


if __name__ == "__main__" and sys.argv[1:] == ["--worker"]:
    with contextlib.redirect_stdout(sys.stderr):
        output = _evaluate(json.load(sys.stdin))
    print(json.dumps(output, allow_nan=False))
