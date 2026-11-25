"""Local CASCADE-2.0 Exp22K-FF-GPR carbon shifts, indexed in input SMILES order.

Weights and network architecture: Bhadauria et al., doi:10.26434/chemrxiv-2025-r8m9m
and https://github.com/asbhd/CASCADE-2.0 (MIT). The worker uses the authors'
published atom tokenizer, graph features, readout, and output rescaling.
"""

from __future__ import annotations

import contextlib
import functools
import json
import math
import os
from pathlib import Path
import pickle
import sys


REVISION = "d97042eb411bb01166722d0ece044664f2828092"


def predict(molecules: list[str], *, solvent: str, conformers: int, workdir: Path,
            executable: str | None = None, temperature_k: float = 298.15) -> list[dict]:
    """¹³C shifts per neutral organic candidate (or {"error": ...}); the model loads once per batch."""
    if conformers < 1:
        raise ValueError("Specify at least one conformer.")
    from .prediction_worker import run_worker
    request = {"molecules": molecules, "solvent": solvent, "conformers": conformers, "temperature_k": temperature_k}
    return run_worker("cascade", __file__, request, workdir, executable)["results"]


def atomic_number_tokenizer(atom):
    """Upstream serialized preprocessor references this function by name."""
    return atom.GetAtomicNum()


def _conformers(smiles, count, temperature_k):
    from rdkit import Chem
    from rdkit.Chem import AllChem, rdMolAlign

    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError("Supply a valid nonempty SMILES.")
    if len(Chem.GetMolFrags(mol)) != 1 or Chem.GetFormalCharge(mol) != 0:
        raise ValueError("Use a single net-neutral molecule. Ionic species and separate counterions "
                         "are outside this adapter's validated scope.")
    allowed = {"H", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Br", "I"}
    unsupported = sorted({a.GetSymbol() for a in mol.GetAtoms()} - allowed)
    if unsupported:
        raise ValueError(f"Unsupported CASCADE carbon-model elements: {', '.join(unsupported)}.")
    if any(a.GetNumRadicalElectrons() for a in mol.GetAtoms()):
        raise ValueError("Open-shell structures are outside the CASCADE training scope.")
    # RDKit 2023 can flag ordinary four-coordinate silicon in a TBS ether as
    # a potential square-planar center. Assess organic tetrahedral/E-Z stereo.
    allow_nontetrahedral = Chem.GetAllowNontetrahedralChirality()
    try:
        Chem.SetAllowNontetrahedralChirality(False)
        stereo = list(Chem.FindPotentialStereo(mol))
    finally:
        Chem.SetAllowNontetrahedralChirality(allow_nontetrahedral)
    has_unassigned_stereo = any(info.specified != Chem.StereoSpecified.Specified for info in stereo)
    only_enantiomers = len(stereo) == 1 and stereo[0].type == Chem.StereoType.Atom_Tetrahedral
    if has_unassigned_stereo and not only_enantiomers:
        raise ValueError("Specify each stereocenter and alkene geometry, or predict its explicit candidates separately.")
    if has_unassigned_stereo:
        mol.GetAtomWithIdx(stereo[0].centeredOn).SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CCW)
    mol = Chem.AddHs(mol)
    if not any(a.GetAtomicNum() == 6 for a in mol.GetAtoms()):
        raise ValueError("The carbon model requires at least one carbon atom.")
    if not AllChem.MMFFHasAllMoleculeParams(mol):
        raise ValueError("MMFF94 parameters are missing for this molecule.")

    params = AllChem.ETKDGv3()
    params.randomSeed = 50268
    ids = list(AllChem.EmbedMultipleConfs(mol, numConfs=count, params=params))
    if not ids:
        raise ValueError("3D embedding yielded no conformers.")
    optimized = AllChem.MMFFOptimizeMoleculeConfs(mol, numThreads=1, maxIters=1000,
                                                   mmffVariant="MMFF94")
    candidates = sorted((float(energy), cid) for cid, (status, energy) in zip(ids, optimized)
                        if status == 0 and math.isfinite(energy))
    if not candidates:
        raise ValueError("MMFF optimization did not converge for any conformer.")
    # Ignore equivalent methyl-H permutations, but retain hydrogen-bond orientations.
    mapped = [(a.GetIdx(), a.GetIdx()) for a in mol.GetAtoms()
              if a.GetAtomicNum() != 1 or a.GetNeighbors()[0].GetAtomicNum() != 6]
    kept = []
    for energy, cid in candidates:
        duplicate = any(energy - old_energy <= 0.10
                        and rdMolAlign.GetAlignmentTransform(mol, mol, cid, old_id, mapped)[0] <= 0.20
                        for old_energy, old_id in kept)
        if not duplicate:
            kept.append((energy, cid))
    min_energy = kept[0][0]
    factors = [math.exp(-(energy - min_energy) / (0.00198720426 * temperature_k)) for energy, _ in kept]
    total = sum(factors)
    ensemble = [(cid, energy - min_energy, factor / total) for (energy, cid), factor in zip(kept, factors)]
    return mol, ensemble, len(candidates), has_unassigned_stereo


@functools.cache
def _model():
    """Load the pinned preprocessor and network once per worker process."""
    import tensorflow as tf

    assets = Path(sys.prefix) / "share" / "cascade2"
    if not (assets / "revision.txt").is_file() or (assets / "revision.txt").read_text().strip() != REVISION:
        raise ValueError("Pinned CASCADE assets are missing. Rerun Scripts/shift_engines/setup_cascade.py.")
    # The upstream module loads its inducing points from its working directory.
    os.chdir(assets)
    sys.path[:0] = [str(assets), str(assets / "modules")]
    from model import make_model

    tf.get_logger().setLevel("ERROR")
    tf.keras.backend.set_floatx("float64")
    with (assets / "preprocessor_orig.p").open("rb") as handle:
        preprocessor = pickle.load(handle)["preprocessor"]
    model = make_model()
    model.load_weights(str(assets / "best_model_val_mae.h5"))
    return preprocessor, model


def _evaluate(data):
    from rdkit import Chem, rdBase
    import numpy as np
    import tensorflow as tf

    temperature_k = data.get("temperature_k", 298.15)
    mol, ensemble, n_converged, chose_enantiomer = _conformers(data["smiles"], data["conformers"], temperature_k)
    preprocessor, model = _model()
    indices = np.array([a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 6])
    predictions, half_widths = [], []
    for cid, _, _ in ensemble:
        single = Chem.Mol(mol, confId=cid)
        features = preprocessor.construct_feature_matrices((single, indices))
        # One graph per forward pass. This preserves the reference atom order and
        # needs no offsets for concatenating independent graphs in the same tensor.
        tensors = {k: tf.ragged.constant(np.expand_dims(features[k], 0), ragged_rank=1)
                   for k in ("node_attributes", "node_coordinates", "edge_indices", "atom_index")}
        tensors["n_pro"] = tf.ragged.constant([[len(indices)]], ragged_rank=1)
        result = model(tensors, training=False)
        predictions.append(result.mean().numpy().ravel() * 50.484337 + 99.798111)
        half_widths.append(result.stddev().numpy().ravel() * 50.484337 * 1.96)
    values = np.array(predictions)
    if values.shape != (len(ensemble), len(indices)) or not np.isfinite(values).all():
        raise ValueError("CASCADE returned missing or nonfinite shifts.")
    if not np.isfinite(half_widths).all():
        raise ValueError("CASCADE returned nonfinite uncertainty estimates.")
    weights = np.array([weight for _, _, weight in ensemble])
    avg = np.average(values, weights=weights, axis=0)
    spread = np.sqrt(np.average((values - avg) ** 2, weights=weights, axis=0))
    # Upstream confidence thresholds describe individual geometries. Give the
    # dominant conformer's result separately from variation over conformers.
    dominant_width = half_widths[0]
    shifts = []
    for atom, shift, sd, width in zip(indices, avg, spread, dominant_width):
        confidence = "low" if width >= 1.485774 else "moderate" if width >= 1.419831 else "high"
        shifts.append({"nucleus": "13C", "atom_index": int(atom), "shift_ppm": float(shift),
                       "uncertainty_ppm": float(width), "confidence": confidence, "conformer_sd_ppm": float(sd)})
    warnings = ["The carbon model has no solvent input. Conformer weights use gas-phase MMFF94 energies."]
    if chose_enantiomer:
        warnings.append("One representative enantiomer was used for the single unspecified stereocenter.")
    if n_converged < data["conformers"]:
        warnings.append(f"{n_converged} of {data['conformers']} requested embeddings converged.")
    if any(a.GetFormalCharge() for a in mol.GetAtoms()):
        warnings.append("The net-neutral structure contains formally charged atoms. Check local reference coverage.")
    return {"engine": "CASCADE-2.0", "version": REVISION, "model": "Exp22K-FF-GPR",
            "solvent_requested": data["solvent"], "solvent_model": "none",
            "atom_index_basis": "0-based RDKit AddHs(MolFromSmiles(input)) order",
            "conformers_requested": data["conformers"], "conformers_converged": n_converged,
            "geometry": f"RDKit {rdBase.rdkitVersion} ETKDGv3, seed 50268; MMFF94; deduplicate at 0.20 A/0.10 kcal mol-1",
            "device": "cpu", "temperature_K": temperature_k,
            "uncertainty_definition": "uncertainty_ppm is the 95% half-width (1.96 sigma) of the GPR prediction for the "
                                      "dominant conformer; confidence uses the upstream half-width thresholds.",
            "ensemble": [{"conformer_id": cid, "relative_energy_kcal_mol": energy, "weight": weight}
                         for cid, energy, weight in ensemble],
            "shifts": shifts, "warnings": warnings}


if __name__ == "__main__" and sys.argv[1:] == ["--worker"]:
    def _one(smiles, request):
        try:
            return _evaluate({**request, "smiles": smiles})
        except Exception as error:
            return {"error": str(error)}

    request = json.load(sys.stdin)
    with contextlib.redirect_stdout(sys.stderr):
        output = {"results": [_one(smiles, request) for smiles in request.pop("molecules")]}
    print(json.dumps(output, ensure_ascii=True, allow_nan=False))
