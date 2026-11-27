"""Run the forward CSP5 models in an isolated Python environment."""

import json
import math
from pathlib import Path
import sys

if __package__:
    from . import _conformer_utils
else:
    import importlib.util
    _spec = importlib.util.spec_from_file_location("_conformer_utils", Path(__file__).with_name("_conformer_utils.py"))
    _conformer_utils = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_conformer_utils)


NAME = "CSP5"
ELEMENTS = {"H", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Br", "I"}
NUCLEI = (1, 6)
NEUTRAL_ONLY = False
REQUIRES_MMFF = False
SOLVENTS = None
# Worker deadline allowance; worst case is 5 embedding attempts x 5 s per conformer (typical < 1 s).
TIMEOUT_PER_CONFORMER_S = 30
ENERGY_WINDOW_KCAL = 8.0
R_KCAL = 0.00198720426


def _mapped_structure(mol):
    from rdkit import Chem

    copy = Chem.Mol(mol)
    for atom in copy.GetAtoms():
        atom.SetAtomMapNum(atom.GetIdx() + 1)
    return Chem.MolToSmiles(copy)


def _stereo_preserved(reference, mol, conf_id):
    from rdkit import Chem

    probe = Chem.Mol(mol, confId=int(conf_id))
    Chem.AssignStereochemistryFrom3D(probe)
    if any(a.GetChiralTag() not in (Chem.ChiralType.CHI_UNSPECIFIED, probe.GetAtomWithIdx(a.GetIdx()).GetChiralTag())
           for a in reference.GetAtoms()):
        return False
    if any(b.GetStereo() in (Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOZ)
           and probe.GetBondWithIdx(b.GetIdx()).GetStereo() != b.GetStereo() for b in reference.GetBonds()):
        return False
    return True


def _conformers(smiles, count, temperature_k):
    """Embed polar-H-unpruned starts, require 2000-step MMFF94/UFF convergence, and deduplicate minima."""
    from rdkit import Chem
    from rdkit.Chem import AllChem
    import numpy as np

    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError("RDKit could not read the input SMILES.")
    mol = Chem.AddHs(mol)
    reference = Chem.Mol(mol)
    params = AllChem.ETKDGv3()
    if hasattr(params, "timeout"):
        params.timeout = 5
    ids = []
    for attempt in range(5):
        mol.RemoveAllConformers()
        params.randomSeed = 42 + attempt
        params.useRandomCoords = attempt > 0
        ids = [int(cid) for cid in AllChem.EmbedMultipleConfs(mol, numConfs=count, params=params) if cid >= 0]
        if ids:
            break
    if not ids:
        raise ValueError("3D embedding yielded no conformers.")
    if AllChem.MMFFHasAllMoleculeParams(mol):
        method = "MMFF94"
        optimized = AllChem.MMFFOptimizeMoleculeConfs(mol, numThreads=1, maxIters=2000, mmffVariant="MMFF94")
    elif AllChem.UFFHasAllMoleculeParams(mol):
        method = "UFF"
        optimized = AllChem.UFFOptimizeMoleculeConfs(mol, numThreads=1, maxIters=2000)
    else:
        raise ValueError("Neither MMFF94 nor UFF force-field parameters are available for this structure.")
    converged = sorted((float(e), cid) for cid, (status, e) in zip(ids, optimized)
                       if status == 0 and math.isfinite(e) and _stereo_preserved(reference, mol, cid))
    if not converged:
        raise ValueError(f"{method} optimization did not converge within 2000 iterations for any stereo-valid conformer.")
    min_energy = converged[0][0]
    within_window = [(energy, cid) for energy, cid in converged if energy - min_energy <= ENERGY_WINDOW_KCAL]
    kept = _conformer_utils.deduplicate_conformers(mol, within_window)
    relative = np.array([energy - kept[0][0] for energy, _ in kept], dtype=float)
    weights = np.exp(-relative / (R_KCAL * temperature_k))
    weights /= weights.sum()
    ensemble = [{"conformer_id": cid, "relative_energy_kcal_mol": float(delta), "weight": float(w)}
                for (_, cid), delta, w in zip(kept, relative, weights)]
    sites = _conformer_utils.tetrahedral_ch2_sites(mol)
    conf_mols = [_conformer_utils.canonicalize_ch2_mol(Chem.Mol(mol, confId=cid), sites) for _, cid in kept]
    return mol, conf_mols, weights, ensemble, len(converged), method


def _checked_matrix(result, nucleus, atoms, n_conf, columns=("shift_ppm",)):
    """Atom x conformer arrays. `predict_mols` indexes atoms on the Mol objects passed in, so a complete
    atom set per conformer is the remaining check."""
    import numpy as np

    if result.failures or len(result.molecule_records) != n_conf:
        raise RuntimeError(f"{nucleus}: {result.failures or 'incomplete conformer records'}")
    df = result.predictions
    matrices = {}
    for col in columns:
        piv = df.pivot(index="atom_index", columns="molecule_id", values=col)
        if set(piv.index) != atoms or list(piv.columns) != list(range(n_conf)):
            raise ValueError(f"CSP5 returned incomplete or duplicate {nucleus} atom assignments.")
        arr = piv.to_numpy(dtype=float)
        if not np.isfinite(arr).all():
            raise ValueError(f"Missing or nonfinite per-conformer CSP5 {col}.")
        matrices[col] = (piv.index.to_list(), arr)
    return matrices


def _run_in_engine(smiles, solvent, conformers, temperature_k=298.15):
    import csp5
    import numpy as np
    import torch
    from rdkit import rdBase

    torch.set_num_threads(min(4, torch.get_num_threads()))
    molecule, conf_mols, weights, ensemble, n_converged, energy_method = _conformers(smiles, conformers, temperature_k)
    n_conf = len(conf_mols)
    smiles_batch = [smiles] * n_conf
    shifts, models, quantile_models, states, warnings = [], {}, {}, {}, []
    if n_converged < conformers:
        warnings.append(f"{n_converged} of {conformers} requested embeddings converged in {energy_method}.")
    solvent_key = None
    for nucleus, atomic_num in [("1H", 1), ("13C", 6)]:
        atoms = {a.GetIdx() for a in molecule.GetAtoms() if a.GetAtomicNum() == atomic_num}
        if not atoms:
            continue
        result = csp5.predict_mols(conf_mols, smiles=smiles_batch, nucleus=nucleus, solvent=solvent, device="cpu")
        atom_order, values = _checked_matrix(result, nucleus, atoms, n_conf)["shift_ppm"]
        means = values @ weights
        spreads = np.sqrt(np.maximum(((values - means[:, None]) ** 2) @ weights, 0.0))
        try:
            quantiles = csp5.predict_mols(conf_mols, smiles=smiles_batch, nucleus=nucleus,
                                          model_name=f"CSP5q-{nucleus}", solvent=solvent, device="cpu")
            qmat = _checked_matrix(quantiles, nucleus, atoms, n_conf,
                                   columns=("shift_ppm", "shift_std_ppm", "shift_q02_ppm", "shift_q03_ppm",
                                            "shift_q97_ppm", "shift_q98_ppm"))
            q_med = qmat["shift_ppm"][1]
            q_std = qmat["shift_std_ppm"][1]
            q_avg = q_med @ weights
            total_std = np.sqrt(np.maximum((q_std ** 2 + (q_med - q_avg[:, None]) ** 2) @ weights, 0.0))
            low = ((qmat["shift_q02_ppm"][1] + qmat["shift_q03_ppm"][1]) / 2.0) @ weights
            high = ((qmat["shift_q97_ppm"][1] + qmat["shift_q98_ppm"][1]) / 2.0) @ weights
            half_width = {int(a): 1.96 * float(s) for a, s in zip(qmat["shift_ppm"][0], total_std)}
            tails = {int(a): [float(lo), float(hi)] for a, lo, hi in zip(qmat["shift_ppm"][0], low, high)}
            if not all(math.isfinite(w) and w > 0 for w in half_width.values()) \
                    or not all(math.isfinite(x) for pair in tails.values() for x in pair):
                raise ValueError("non-finite or non-positive interval width")
            quantile_models[nucleus] = quantiles.model_id
        except Exception as error:
            half_width = {}
            warnings.append(f"{nucleus} uncertainty omitted: the CSP5q quantile run failed ({error}).")
        for atom_idx, mean, sd, per_conf in zip(atom_order, means, spreads, values):
            shift = round(float(mean), 4)
            if not math.isfinite(shift):
                raise ValueError(f"Non-finite {nucleus} shift at atom {atom_idx}.")
            entry = {"nucleus": nucleus, "atom_index": int(atom_idx), "shift_ppm": shift,
                     "conformer_shifts_ppm": per_conf.tolist(), "conformer_sd_ppm": float(sd)}
            if int(atom_idx) in half_width:
                entry["uncertainty_ppm"] = round(half_width[int(atom_idx)], 3)
                entry["interval_95_ppm"] = [round(x, 3) for x in tails[int(atom_idx)]]
            shifts.append(entry)
        models[nucleus] = result.model_id
        states[nucleus] = n_conf
        warnings.extend(result.warnings)
        solvent_key = result.solvent_key
    if not shifts:
        raise ValueError("The candidate has no hydrogen or carbon atoms.")
    response = {"engine": NAME, "version": csp5.__version__, "models": models,
                "rdkit_version": rdBase.rdkitVersion, "torch_version": str(torch.__version__),
                "solvent": solvent, "solvent_key": solvent_key,
                "conformers_requested": conformers, "conformers_converged": n_converged, "conformers_used": states,
                "energy_method": energy_method, "device": "cpu", "random_seed": 42, "temperature_K": temperature_k,
                "ensemble": ensemble, "ff_max_iters": 2000, "energy_window_kcal_mol": ENERGY_WINDOW_KCAL,
                "atom_index_convention": "Zero-based index in Chem.AddHs(Chem.MolFromSmiles(smiles)); atom map = index + 1",
                "mapped_smiles_explicit_h": _mapped_structure(molecule), "shifts": shifts, "warnings": list(dict.fromkeys(warnings))}
    if quantile_models:
        response["uncertainty"] = {"models": quantile_models, "definition": (
            "uncertainty_ppm = 1.96 x shift_std_ppm of the CSP5q model, a Gaussian-equivalent core half-width "
            "((q90 - q10)/2.563 plus conformer variance), on the same converged, deduplicated conformer ensemble "
            "as the point model. interval_95_ppm = [q2.5, q97.5] averages the per-conformer quantile endpoints; "
            "long upper tails make it wider and asymmetric about shift_ppm.")}
    return response


if __name__ == "__main__":
    from contextlib import redirect_stdout

    def _one(smiles, request):
        try:  # CSP5 caches loaded models, so later molecules reuse them.
            res = _run_in_engine(smiles, **request)
            json.dumps(res, allow_nan=False)
            return res
        except Exception as error:
            return {"error": str(error)}

    try:
        request = json.load(sys.stdin)
        with redirect_stdout(sys.stderr):
            response = {"results": [_one(smiles, request) for smiles in request.pop("molecules")]}
        print(json.dumps(response, allow_nan=False))
    except Exception as error:
        sys.exit(str(error))
