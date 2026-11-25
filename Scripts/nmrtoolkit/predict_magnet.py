"""MagNET-Zero/PCM shifts Boltzmann-averaged over locally AIMNet2-relaxed conformers."""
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


MMFF_WINDOW_KCAL = 5.0  # MMFF minima further above the lowest are not relaxed
AIMNET2_WINDOW_KCAL = 2.0  # relaxed conformers further above (<3.4% of the lowest's population at 298 K) skip MagNET
KCAL_PER_EV = 23.0605
R_KCAL = 0.0019872  # gas constant, kcal mol-1 K-1


def predict(molecules: list[str], *, solvent: str, conformers: int, workdir: Path,
            executable: str | None = None, temperature_k: float = 298.15) -> list[dict]:
    """One Boltzmann-averaged result per SMILES, or {"error": ...}. Models load once per batch."""
    from .prediction_worker import run_worker

    request = {"molecules": molecules, "solvent": solvent, "conformers": conformers, "temperature_k": temperature_k}
    return run_worker("magnet", __file__, request, workdir, executable)["results"]


def _calculate_all(molecules, solvent, conformers, temperature_k=298.15):
    """Relax each candidate's conformers, then run MagNET once on every geometry so its checkpoints load once."""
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

    def shifts(geometries):
        return magnet.predict_shifts([g.numbers for g in geometries], [g.positions for g in geometries],
                                     solvent=resolved, device="cpu", checkpoints_dir=str(models / "model_checkpoints"))

    geometries = [g for _, _, ensemble, _ in ready for _, g, _ in ensemble]
    try:
        outputs = shifts(geometries) if geometries else []
    except Exception:  # isolate the candidate that breaks the shared pass
        outputs = None
    start = 0
    for i, atoms, ensemble, details in ready:
        try:
            out = shifts([g for _, g, _ in ensemble]) if outputs is None else outputs[start:start + len(ensemble)]
            results[i] = _format(atoms, ensemble, details, out, resolved, temperature_k)
        except Exception as error:
            results[i] = {"error": str(error)}
        start += len(ensemble)
    return results


def _rmsd(a, b):
    """RMSD after optimal superposition (Kabsch)."""
    import numpy as np
    a, b = a - a.mean(0), b - b.mean(0)
    u, s, vt = np.linalg.svd(a.T @ b)
    if np.linalg.det(u @ vt) < 0:
        s[-1] = -s[-1]
    return float(np.sqrt(max((a * a).sum() + (b * b).sum() - 2 * s.sum(), 0.0) / len(a)))


def _distinct(items, keys):
    """Indices of (kcal/mol, xyz) items in energy order without repeats: within 0.1 kcal/mol and 0.2 Å over
    heavy atoms and heteroatom H, so methyl-H rotations count as repeats."""
    kept = []
    for i in sorted(range(len(items)), key=lambda k: items[k][0]):
        if not any(abs(items[i][0] - items[j][0]) <= 0.1 and _rmsd(items[i][1][keys], items[j][1][keys]) <= 0.2
                   for j in kept):
            kept.append(i)
    return kept


def _changed(mol, start, final):
    """Why relaxation from `start` to `final` coordinates is unusable, or None."""
    from rdkit import Chem
    from rdkit.Chem import rdDetermineBonds

    def placed(xyz):
        copy, conf = Chem.Mol(mol), Chem.Conformer(mol.GetNumAtoms())
        for i, p in enumerate(xyz):
            conf.SetAtomPosition(i, p.tolist())
        copy.RemoveAllConformers()
        copy.AddConformer(conf)
        return copy

    def bonds(m):  # same inference rule on both sides of the relaxation
        inferred = Chem.MolFromXYZBlock(Chem.MolToXYZBlock(m))
        rdDetermineBonds.DetermineConnectivity(inferred, useVdw=True, covFactor=1.25)
        return {tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))) for b in inferred.GetBonds()}

    after = placed(final)
    if bonds(placed(start)) != bonds(after):
        return "connectivity changed"
    Chem.AssignStereochemistryFrom3D(after)
    if any(a.GetChiralTag() not in (Chem.ChiralType.CHI_UNSPECIFIED, after.GetAtomWithIdx(a.GetIdx()).GetChiralTag())
           for a in mol.GetAtoms()):
        return "a specified stereocenter changed"
    if any(b.GetStereo() in (Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOZ)
           and after.GetBondWithIdx(b.GetIdx()).GetStereo() != b.GetStereo() for b in mol.GetBonds()):
        return "a specified alkene geometry changed"
    return None


def _relax(smiles, conformers, base):
    """Distinct MMFF minima relaxed with AIMNet2; geometries that change connectivity or stereo are dropped."""
    from ase import Atoms
    from ase.optimize import BFGS
    from aimnet2calc import AIMNet2ASE
    import numpy as np
    from rdkit import Chem
    from rdkit.Chem import AllChem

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
    candidates = sorted((e, cid) for cid, (status, e) in zip(ids, optimized) if status == 0 and np.isfinite(e))
    if not candidates:
        raise ValueError("No starting geometry converged in MMFF.")
    keys = [a.GetIdx() for a in atoms if a.GetAtomicNum() != 1 or a.GetNeighbors()[0].GetAtomicNum() != 6]
    pool = [(e, mol.GetConformer(cid).GetPositions()) for e, cid in candidates
            if e - candidates[0][0] <= MMFF_WINDOW_KCAL]
    relaxed, rejected = [], {}
    for k in _distinct(pool, keys):
        geometry = Atoms(numbers=[a.GetAtomicNum() for a in atoms], positions=pool[k][1])
        geometry.calc = AIMNet2ASE(base)
        optimizer = BFGS(geometry, logfile=None)
        reason = _changed(mol, pool[k][1], geometry.positions) if optimizer.run(fmax=0.015, steps=250) \
            else "force criterion not met in 250 steps"
        if reason:
            rejected[reason] = rejected.get(reason, 0) + 1
        else:
            energy = float(np.ravel(geometry.get_potential_energy())[0]) * KCAL_PER_EV
            relaxed.append((energy, geometry, optimizer.nsteps))
    if not relaxed:
        raise ValueError("No AIMNet2 geometry was usable: " + "; ".join(f"{n} {r}" for r, n in rejected.items()))
    distinct = [relaxed[k] for k in _distinct([(e, g.positions) for e, g, _ in relaxed], keys)]
    # MagNET costs ~30-40 s per geometry on CPU; sparsely populated conformers are left out.
    ensemble = [c for c in distinct if c[0] - distinct[0][0] <= AIMNET2_WINDOW_KCAL]
    return atoms, ensemble, {"conformers_requested": conformers, "mmff_converged": len(candidates),
                             "aimnet2_relaxed": len(relaxed) + sum(rejected.values()),
                             "aimnet2_rejected": rejected, "aimnet2_distinct": len(distinct),
                             "conformers_used": len(ensemble)}


def _format(atoms, ensemble, details, outputs, resolved, temperature_k):
    from importlib.metadata import version
    import numpy as np

    values = np.array(outputs, dtype=float)
    if values.shape != (len(ensemble), len(atoms)):
        raise ValueError("MagNET returned an unexpected number of shielding values.")
    relative = np.array([e for e, _, _ in ensemble]) - min(e for e, _, _ in ensemble)
    weights = np.exp(-relative / (R_KCAL * temperature_k))
    weights /= weights.sum()
    mean = weights @ values
    spread = np.sqrt(weights @ (values - mean) ** 2)
    keep = [a.GetIdx() for a in atoms if a.GetSymbol() in ("H", "C")]
    if not keep or not np.isfinite(mean[keep]).all():
        raise ValueError("MagNET returned no finite set of H/C shifts.")
    shifts = [{"atom_index": i, "nucleus": "1H" if atoms[i].GetSymbol() == "H" else "13C",
               "shift_ppm": float(mean[i]), "conformer_sd_ppm": float(spread[i])} for i in keep]
    warnings = ["Conformer weights use gas-phase AIMNet2 energies."]
    if len(ensemble) == 1:
        warnings.append("One AIMNet2 geometry represents the candidate.")
    if details["aimnet2_rejected"]:
        warnings.append("AIMNet2 geometries discarded: "
                        + "; ".join(f"{n} {r}" for r, n in details["aimnet2_rejected"].items()) + ".")
    return {"engine": "MagNET", "version": version("magnet-nmr"), "solvent": resolved,
            "geometry": f"Distinct MMFF94 minima within {MMFF_WINDOW_KCAL:g} kcal/mol (ETKDGv3, seed 42) relaxed with "
                        f"AIMNet2-wB97M member 0 (ASE BFGS); distinct minima within {AIMNET2_WINDOW_KCAL:g} kcal/mol "
                        "Boltzmann-weighted by AIMNet2 energy",
            "temperature_K": temperature_k, **details,
            "ensemble": [{"relative_energy_kcal_mol": float(r), "weight": float(w), "aimnet2_steps": steps}
                         for r, w, (_, _, steps) in zip(relative, weights, ensemble)],
            "coordinates_angstrom": ensemble[0][1].positions.tolist(), "atom_symbols": [a.GetSymbol() for a in atoms],
            "model": "MagNET-Zero + MagNET-PCM, upstream solvent-specific scaling",
            "seed": 42, "force_tolerance_eV_per_angstrom": 0.015, "device": "cpu",
            "shifts": shifts, "warnings": warnings}


if __name__ == "__main__":
    from contextlib import redirect_stdout

    try:
        with redirect_stdout(sys.stderr):
            response = {"results": _calculate_all(**json.load(sys.stdin))}
        print(json.dumps(response, allow_nan=False))
    except Exception as error:
        sys.exit(str(error))
