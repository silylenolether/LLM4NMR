"""Local CASCADE-2.0 Exp22K-FF-GPR carbon shifts, indexed in input SMILES order.

Weights and network architecture: Bhadauria et al., doi:10.26434/chemrxiv-2025-r8m9m
and https://github.com/asbhd/CASCADE-2.0 (MIT). The worker uses the authors'
published atom tokenizer, graph features, readout, and output rescaling.
"""

import contextlib
import functools
import json
import math
import os
from pathlib import Path
import pickle
import sys


NAME = "CASCADE-2.0"
REVISION = "d97042eb411bb01166722d0ece044664f2828092"
ELEMENTS = {"H", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Br", "I"}
NUCLEI = (6,)
NEUTRAL_ONLY = True
REQUIRES_MMFF = True
SOLVENTS = None
# Worker deadline allowance (typical ~1-2 s per conformer). The pinned RDKit 2023.09 has no per-embedding
# timeout, so the worker deadline is the bound on a stalled embedding.
TIMEOUT_PER_CONFORMER_S = 30
R_KCAL = 0.00198720426


def atomic_number_tokenizer(atom):
    """Upstream serialized preprocessor references this function by name."""
    return atom.GetAtomicNum()


def _conformers(smiles, count, temperature_k):
    from rdkit import Chem
    from rdkit.Chem import AllChem, rdMolAlign

    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError("Supply a valid nonempty SMILES.")
    mol = Chem.AddHs(mol)
    if not AllChem.MMFFHasAllMoleculeParams(mol):
        raise ValueError("MMFF94 parameters are missing for this molecule.")

    params = AllChem.ETKDGv3()
    params.randomSeed = 50268
    ids = [int(cid) for cid in AllChem.EmbedMultipleConfs(mol, numConfs=count, params=params) if cid >= 0]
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
    factors = [math.exp(-(energy - min_energy) / (R_KCAL * temperature_k)) for energy, _ in kept]
    total = sum(factors)
    ensemble = [(cid, energy - min_energy, factor / total) for (energy, cid), factor in zip(kept, factors)]
    return mol, ensemble, len(candidates)


def _per_carbon(output, count):
    """One value per target carbon from a single-graph forward pass.

    The pinned upstream `modules/repeat.py` duplicates the pooled embedding at inference when the only graph
    in the batch has one target carbon, so that case must return two equal entries; N > 1 carbons return N."""
    import numpy as np
    flat = np.asarray(output, dtype=float).ravel()
    if count == 1:
        if flat.size != 2 or not np.isclose(flat[0], flat[1]):
            raise ValueError(f"CASCADE returned {flat.size} outputs for 1 target carbon; the pinned model "
                             "repeats a lone carbon into two equal entries.")
        return flat[:1]
    if flat.size != count:
        raise ValueError(f"CASCADE returned {flat.size} outputs for {count} target carbons.")
    return flat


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
    mol, ensemble, n_converged = _conformers(data["smiles"], data["conformers"], temperature_k)
    preprocessor, model = _model()
    indices = np.array([a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 6])
    if not len(indices):
        raise ValueError("The carbon model requires at least one carbon atom.")
    predictions, half_widths = [], []
    for cid, _, _ in ensemble:
        single = Chem.Mol(mol, confId=cid)
        features = preprocessor.construct_feature_matrices((single, indices))
        tensors = {k: tf.ragged.constant(np.expand_dims(features[k], 0), ragged_rank=1)
                   for k in ("node_attributes", "node_coordinates", "edge_indices", "atom_index")}
        tensors["n_pro"] = tf.ragged.constant([[len(indices)]], ragged_rank=1)
        result = model(tensors, training=False)
        predictions.append(_per_carbon(result.mean(), len(indices)) * 50.484337 + 99.798111)
        half_widths.append(_per_carbon(result.stddev(), len(indices)) * 50.484337 * 1.96)
    values, half_widths = np.array(predictions), np.array(half_widths)
    if not np.isfinite(values).all():
        raise ValueError("CASCADE returned nonfinite shifts.")
    if not np.isfinite(half_widths).all():
        raise ValueError("CASCADE returned nonfinite uncertainty estimates.")
    weights = np.array([weight for _, _, weight in ensemble])
    avg = np.average(values, weights=weights, axis=0)
    spread = np.sqrt(np.average((values - avg) ** 2, weights=weights, axis=0))
    dominant_width = half_widths[0]
    shifts = []
    for atom, shift, sd, width, individual in zip(indices, avg, spread, dominant_width, values.T):
        confidence = "low" if width >= 1.485774 else "moderate" if width >= 1.419831 else "high"
        shifts.append({"nucleus": "13C", "atom_index": int(atom), "shift_ppm": float(shift),
                       "uncertainty_ppm": float(width), "confidence": confidence, "conformer_sd_ppm": float(sd),
                       "conformer_shifts_ppm": individual.tolist()})
    warnings = ["The carbon model has no solvent input. Conformer weights use gas-phase MMFF94 energies."]
    if n_converged < data["conformers"]:
        warnings.append(f"{n_converged} of {data['conformers']} requested embeddings converged.")
    if any(a.GetFormalCharge() for a in mol.GetAtoms()):
        warnings.append("The net-neutral structure contains formally charged atoms. Check local reference coverage.")
    return {"engine": NAME, "version": REVISION, "model": "Exp22K-FF-GPR",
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


if __name__ == "__main__":
    def _one(smiles, request):
        try:
            res = _evaluate({**request, "smiles": smiles})
            json.dumps(res, allow_nan=False)
            return res
        except Exception as error:
            return {"error": str(error)}

    try:
        request = json.load(sys.stdin)
        with contextlib.redirect_stdout(sys.stderr):
            output = {"results": [_one(smiles, request) for smiles in request.pop("molecules")]}
        print(json.dumps(output, ensure_ascii=True, allow_nan=False))
    except Exception as error:
        sys.exit(str(error))
