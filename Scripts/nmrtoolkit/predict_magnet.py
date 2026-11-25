"""MagNET-Zero/PCM shifts on one locally AIMNet2-optimized geometry."""
import json
from pathlib import Path
import sys


SOLVENTS = {
    "cdcl3": "chloroform", "chloroform-d": "chloroform", "chcl3": "chloroform",
    "cd2cl2": "dichloromethane", "dichloromethane-d2": "dichloromethane", "dcm": "dichloromethane", "ch2cl2": "dichloromethane",
    "c6d6": "benzene", "benzene-d6": "benzene", "c6h6": "benzene",
    "cd3cn": "acetonitrile", "acetonitrile-d3": "acetonitrile", "mecn": "acetonitrile", "acn": "acetonitrile", "ch3cn": "acetonitrile",
    "cd3od": "methanol", "methanol-d4": "methanol", "meod": "methanol", "ch3oh": "methanol",
    "d2o": "water", "deuterium oxide": "water", "h2o": "water",
    "acetone-d6": "acetone", "(cd3)2co": "acetone", "cd3cocd3": "acetone",
    "dmso-d6": "dimethylsulfoxide", "dmso": "dimethylsulfoxide", "d6-dmso": "dimethylsulfoxide", "(cd3)2so": "dimethylsulfoxide",
    "thf-d8": "tetrahydrofuran", "thf": "tetrahydrofuran",
    "toluene-d8": "toluene",
    "chlorobenzene-d5": "chlorobenzene", "c6d5cl": "chlorobenzene",
    "trifluoroethanol-d3": "trifluoroethanol", "tfe": "trifluoroethanol", "cf3cd2od": "trifluoroethanol",
}


def predict(molecules: list[str], *, solvent: str, conformers: int, workdir: Path,
            executable: str | None = None) -> list[dict]:
    """One result per SMILES, or {"error": ...}. Models load once per batch."""
    from .prediction_worker import run_worker

    return run_worker("magnet", __file__, {"molecules": molecules, "solvent": solvent, "conformers": conformers},
                      workdir, executable)["results"]


def _calculate_all(molecules, solvent, conformers):
    """Relax each candidate, then run MagNET once on all geometries so its checkpoints load once."""
    from aimnet2calc import AIMNet2Calculator
    import magnet
    import torch

    label = solvent.strip().lower()
    resolved = SOLVENTS.get(label, label)
    if resolved not in SOLVENTS.values():
        raise ValueError("Choose a calibrated MagNET solvent: " + ", ".join(sorted(SOLVENTS.values())))
    models = Path(sys.prefix) / "share" / "magnet"
    potential = models / "aimnet2_wb97m_0.jpt"
    if not potential.is_file() or not (models / "model_checkpoints").is_dir():
        raise ValueError("Missing local model files. Run Scripts/shift_engines/setup_magnet.py.")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(42)
    base = AIMNet2Calculator(str(potential))
    results, ready = [None] * len(molecules), []
    for i, smiles in enumerate(molecules):
        try:
            ready.append((i, *_relax(smiles, conformers, base)))
        except Exception as error:
            results[i] = {"error": str(error)}

    def shifts(items):
        return magnet.predict_shifts([g.numbers for _, _, g, _ in items], [g.positions for _, _, g, _ in items],
                                     solvent=resolved, device="cpu", checkpoints_dir=str(models / "model_checkpoints"))

    try:
        outputs = shifts(ready) if ready else []
    except Exception:  # isolate the molecule that breaks the shared pass
        outputs = [None] * len(ready)
    for item, out in zip(ready, outputs):
        try:
            results[item[0]] = _format(*item[1:], shifts([item])[0] if out is None else out, resolved)
        except Exception as error:
            results[item[0]] = {"error": str(error)}
    return results


def _relax(smiles, conformers, base):
    """One AIMNet2-relaxed geometry with connectivity and stereo checks."""
    from ase import Atoms
    from ase.optimize import BFGS
    from aimnet2calc import AIMNet2ASE
    import numpy as np
    from rdkit import Chem
    from rdkit.Chem import AllChem, rdDetermineBonds

    source = Chem.MolFromSmiles(smiles)
    if source is None or len(Chem.GetMolFrags(source)) != 1:
        raise ValueError("MagNET expects one connected molecule.")
    mol = Chem.AddHs(source)
    atoms = list(mol.GetAtoms())
    allowed = {"H", "C", "N", "O", "F", "Cl", "S"}
    if any(a.GetSymbol() not in allowed for a in atoms):
        raise ValueError("MagNET supports molecules containing H, C, N, O, F, Cl and S.")
    if Chem.GetFormalCharge(mol) or any(a.GetNumRadicalElectrons() for a in atoms):
        raise ValueError("This geometry/shift workflow supports closed-shell neutral molecules.")
    if conformers < 1 or not AllChem.MMFFHasAllMoleculeParams(mol):
        raise ValueError("Candidate needs at least one starting geometry and MMFF parameters.")
    settings = AllChem.ETKDGv3()
    settings.randomSeed = 42
    ids = AllChem.EmbedMultipleConfs(mol, numConfs=conformers, params=settings)
    optimized = AllChem.MMFFOptimizeMoleculeConfs(mol, numThreads=1, maxIters=1000)
    candidates = [(e, cid) for cid, (status, e) in zip(ids, optimized) if status == 0 and np.isfinite(e)]
    if not candidates:
        raise ValueError("No starting geometry converged in MMFF.")
    _, best = min(candidates)
    geometry = Atoms(numbers=[a.GetAtomicNum() for a in atoms], positions=mol.GetConformer(best).GetPositions())
    geometry.calc = AIMNet2ASE(base)
    optimizer = BFGS(geometry, logfile=None)
    if not optimizer.run(fmax=0.015, steps=250):
        raise ValueError("AIMNet2 geometry failed the 0.015 eV/Å force criterion after 250 steps.")
    # Check inferred connectivity with the same rule on both sides of relaxation.
    final = Chem.Mol(mol)
    for i, xyz in enumerate(geometry.positions):
        final.GetConformer(best).SetAtomPosition(i, xyz)

    def geometric_bonds(m):
        inferred = Chem.MolFromXYZBlock(Chem.MolToXYZBlock(m, confId=best))
        rdDetermineBonds.DetermineConnectivity(inferred, useVdw=True, covFactor=1.25)
        return {tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))) for b in inferred.GetBonds()}

    if geometric_bonds(final) != geometric_bonds(mol):
        raise ValueError("AIMNet2 relaxation changed the apparent connectivity.")
    Chem.AssignStereochemistryFrom3D(final, confId=best)
    for a in atoms:
        tag = a.GetChiralTag()
        if tag != Chem.ChiralType.CHI_UNSPECIFIED and final.GetAtomWithIdx(a.GetIdx()).GetChiralTag() != tag:
            raise ValueError("AIMNet2 relaxation changed a specified stereocenter.")
    for b in mol.GetBonds():
        tag = b.GetStereo()
        if tag in (Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOZ) and final.GetBondWithIdx(b.GetIdx()).GetStereo() != tag:
            raise ValueError("AIMNet2 relaxation changed a specified alkene geometry.")
    return atoms, geometry, {"conformers_requested": conformers, "mmff_converged": len(candidates),
                             "aimnet2_steps": optimizer.nsteps}


def _format(atoms, geometry, details, out, resolved):
    from importlib.metadata import version
    import numpy as np

    if len(out) != len(atoms):
        raise ValueError("MagNET returned an unexpected number of shielding values.")
    shifts = [{"atom_index": a.GetIdx(), "nucleus": "1H" if a.GetSymbol() == "H" else "13C",
               "shift_ppm": float(value)} for a, value in zip(atoms, out) if a.GetSymbol() in ("H", "C")]
    if not shifts or not all(np.isfinite(row["shift_ppm"]) for row in shifts):
        raise ValueError("MagNET returned no finite set of H/C shifts.")
    return {"engine": "MagNET", "version": version("magnet-nmr"), "solvent": resolved,
            "geometry": "Lowest MMFF94 start optimized with AIMNet2-wB97M member 0, ASE BFGS",
            "coordinates_angstrom": geometry.positions.tolist(), "atom_symbols": [a.GetSymbol() for a in atoms],
            **details, "model": "MagNET-Zero + MagNET-PCM, upstream solvent-specific scaling",
            "seed": 42, "force_tolerance_eV_per_angstrom": 0.015, "device": "cpu",
            "shifts": shifts, "warnings": ["One AIMNet2 geometry represents the candidate."]}


if __name__ == "__main__":
    from contextlib import redirect_stdout

    try:
        with redirect_stdout(sys.stderr):
            response = {"results": _calculate_all(**json.load(sys.stdin))}
        print(json.dumps(response, allow_nan=False))
    except Exception as error:
        sys.exit(str(error))
