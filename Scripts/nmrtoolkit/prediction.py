"""Forward shift predictions for proposed structures, running one isolated engine per call."""
import csv
import math
from pathlib import Path
import re
from time import monotonic

from . import predict_cascade, predict_csp5, predict_magnet
from .prediction_worker import run_worker
from .storage import write_json


ADAPTERS = {"csp5": predict_csp5, "cascade": predict_cascade, "magnet": predict_magnet}
ENGINES = {key: adapter.NAME for key, adapter in ADAPTERS.items()}
NUCLEI = {1: "1H", 6: "13C"}
DEFAULT_CONFORMERS = 10
DEFAULT_TEMPERATURE_K = 298.15
WORKER_STARTUP_S = 300  # interpreter, library and weight loading allowance in the worker deadline
CONFIDENCE_RANK = {"high": 0, "moderate": 1, "low": 2}
WINDOWS_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}
SOLVENT_ALIASES = {
    "chloroform": "cdcl3", "chloroform-d": "cdcl3", "chcl3": "cdcl3",
    "dichloromethane": "cd2cl2", "dichloromethane-d2": "cd2cl2", "dcm": "cd2cl2",
    "methylene chloride": "cd2cl2", "ch2cl2": "cd2cl2",
    "benzene": "c6d6", "benzene-d6": "c6d6", "c6h6": "c6d6",
    "acetonitrile": "cd3cn", "acetonitrile-d3": "cd3cn", "mecn": "cd3cn", "acn": "cd3cn", "ch3cn": "cd3cn",
    "methanol": "cd3od", "methanol-d4": "cd3od", "meod": "cd3od", "ch3oh": "cd3od", "cd3oh": "cd3od",
    "water": "d2o", "deuterium oxide": "d2o", "h2o": "d2o",
    "acetone": "acetone-d6", "(cd3)2co": "acetone-d6", "cd3cocd3": "acetone-d6",
    "dmso": "dmso-d6", "d6-dmso": "dmso-d6", "(cd3)2so": "dmso-d6",
    "dimethylsulfoxide": "dmso-d6", "dimethyl sulfoxide": "dmso-d6",
    "thf": "thf-d8", "tetrahydrofuran": "thf-d8", "tetrahydrofuran-d8": "thf-d8",
    "toluene": "toluene-d8",
    "dmf": "dmf-d7", "dimethylformamide": "dmf-d7", "n,n-dimethylformamide": "dmf-d7",
    "chlorobenzene": "chlorobenzene-d5", "c6d5cl": "chlorobenzene-d5",
    "trifluoroethanol": "trifluoroethanol-d3", "tfe": "trifluoroethanol-d3", "cf3cd2od": "trifluoroethanol-d3",
}


def _normalize_solvent(solvent):
    if not solvent or not solvent.strip():
        raise ValueError("Specify a non-empty solvent.")
    key = solvent.strip().lower()
    if "/" in key:
        parts = [SOLVENT_ALIASES.get(p.strip(), p.strip()) for p in key.split("/") if p.strip()]
        if not parts:
            raise ValueError("Specify a non-empty solvent.")
        return parts[0] if all(p == parts[0] for p in parts) else "/".join(parts)
    return SOLVENT_ALIASES.get(key, key)


def _ineligible_reason(engine, molecule, solvent):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    adapter = ADAPTERS[engine]
    atoms = list(molecule.GetAtoms())
    atomic_nums = {a.GetAtomicNum() for a in atoms}
    if adapter.NUCLEI == (6,):
        if 6 not in atomic_nums:
            return f"{adapter.NAME} predicts 13C only and requires at least one carbon atom."
    elif not (set(adapter.NUCLEI) & atomic_nums):
        return f"{adapter.NAME} requires at least one hydrogen or carbon atom."
    unsupported = sorted({a.GetSymbol() for a in atoms} - adapter.ELEMENTS)
    if unsupported:
        return (f"Unsupported elements for {adapter.NAME}: {', '.join(unsupported)} "
                f"(supports {', '.join(sorted(adapter.ELEMENTS))}).")
    if adapter.NEUTRAL_ONLY and Chem.GetFormalCharge(molecule) != 0:
        return f"{adapter.NAME} requires a net-neutral molecule."
    if adapter.SOLVENTS is not None and solvent not in adapter.SOLVENTS:
        return (f"Unsupported solvent for {adapter.NAME}: {solvent!r} "
                f"(calibrated for {', '.join(sorted(adapter.SOLVENTS))}).")
    if adapter.REQUIRES_MMFF and not AllChem.MMFFHasAllMoleculeParams(molecule):
        return f"{adapter.NAME} requires MMFF94 force-field parameters, which are missing for this structure."
    if not adapter.REQUIRES_MMFF and not AllChem.MMFFHasAllMoleculeParams(molecule) \
            and not AllChem.UFFHasAllMoleculeParams(molecule):
        return f"{adapter.NAME} requires MMFF94 or UFF force-field parameters, which are missing for this structure."
    return None


def _read_mol_file(path, *, single_sdf=False):
    from rdkit import Chem
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".mol":
        return Chem.MolFromMolFile(str(path))
    if suffix == ".sdf":
        records = Chem.SDMolSupplier(str(path))
        if single_sdf and len(records) != 1:
            raise ValueError("Expected one molecule in the SDF file.")
        return records[0] if len(records) else None
    raise ValueError("Use a .mol or .sdf structure file.")


def _are_mirror_enantiomers(first, second):
    from rdkit import Chem
    inverted = Chem.Mol(first)
    for atom in inverted.GetAtoms():
        tag = atom.GetChiralTag()
        if tag == Chem.ChiralType.CHI_TETRAHEDRAL_CW:
            atom.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CCW)
        elif tag == Chem.ChiralType.CHI_TETRAHEDRAL_CCW:
            atom.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CW)
    return Chem.MolToSmiles(inverted, isomericSmiles=True) == Chem.MolToSmiles(second, isomericSmiles=True)


def _can_realize_3d(molecule):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    for use_random in (False, True):
        probe = Chem.Mol(molecule)
        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        params.useRandomCoords = use_random
        if hasattr(params, "timeout"):
            params.timeout = 2
        if AllChem.EmbedMolecule(probe, params) == 0:
            Chem.AssignStereochemistryFrom3D(probe)
            if all(a.GetChiralTag() in (Chem.ChiralType.CHI_UNSPECIFIED, probe.GetAtomWithIdx(a.GetIdx()).GetChiralTag())
                   for a in molecule.GetAtoms()):
                return True
    return False


def _structure(smiles, structure):
    try:
        from rdkit import Chem
        from rdkit.Chem import rdDepictor
        from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers, StereoEnumerationOptions
    except ImportError as exc:
        raise RuntimeError("Structure input requires RDKit in the toolkit environment (reports extra).") from exc
    if (smiles is None) == (structure is None):
        raise ValueError("Supply one SMILES string or one MOL/SDF file.")
    source = Chem.MolFromSmiles(smiles) if structure is None else _read_mol_file(structure, single_sdf=True)
    if source is None or source.GetNumAtoms() == 0:
        raise ValueError("Could not read a molecular structure.")
    if len(Chem.GetMolFrags(source)) != 1:
        raise ValueError("Supply one connected structure per prediction. Specify the proposed charge explicitly.")
    if any(a.GetIsotope() for a in source.GetAtoms()):
        raise ValueError("These prediction adapters currently support natural-isotopic-abundance structures.")
    if any(a.GetNumRadicalElectrons() for a in source.GetAtoms()):
        raise ValueError("These solution-shift models require a closed-shell structure.")
    if any(group.GetGroupType() != Chem.StereoGroupType.STEREO_ABSOLUTE for group in source.GetStereoGroups()):
        raise ValueError("Specify one stereoisomer for an AND/OR stereo group before predicting its shifts.")
    input_2d_block = (Chem.MolToMolBlock(source)
                      if structure is not None and source.GetNumConformers() and not source.GetConformer().Is3D()
                      else None)
    allow_nontetrahedral = Chem.GetAllowNontetrahedralChirality()
    try:
        Chem.SetAllowNontetrahedralChirality(False)
        stereo = list(Chem.FindPotentialStereo(source))
    finally:
        Chem.SetAllowNontetrahedralChirality(allow_nontetrahedral)
    unassigned = [s for s in stereo if s.specified != Chem.StereoSpecified.Specified]
    ring_specified = sum(s.specified == Chem.StereoSpecified.Specified and source.GetAtomWithIdx(s.centeredOn).IsInRing()
                         for s in stereo if s.type == Chem.StereoType.Atom_Tetrahedral)
    warnings = []
    if unassigned:
        if len(stereo) == 1 and unassigned[0].type == Chem.StereoType.Atom_Tetrahedral:
            source.GetAtomWithIdx(unassigned[0].centeredOn).SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CCW)
            warnings.append("One representative enantiomer was used for the single unspecified stereocenter.")
        else:
            options = StereoEnumerationOptions(onlyUnassigned=True, unique=True, maxIsomers=3, tryEmbedding=True)
            isomers = list(EnumerateStereoisomers(source, options=options))
            if len(isomers) == 1:
                source = isomers[0]
            elif (len(isomers) == 2 and all(s.type == Chem.StereoType.Atom_Tetrahedral for s in unassigned)
                  and _are_mirror_enantiomers(isomers[0], isomers[1])):
                source = isomers[0]
                warnings.append("One representative enantiomer was used for the unassigned enantiomeric framework.")
            else:
                raise ValueError("Specify each stereocenter and alkene geometry, or predict its explicit candidates separately.")
    canonical = Chem.MolToSmiles(source, isomericSmiles=True)
    molecule = Chem.AddHs(Chem.MolFromSmiles(canonical))
    if not unassigned and ring_specified >= 2 and not _can_realize_3d(molecule):
        raise ValueError("The specified ring stereochemistry could not be realized in 3D.")
    rdDepictor.Compute2DCoords(molecule)
    molblock = Chem.MolToMolBlock(molecule)
    if input_2d_block is not None:
        molecule.SetProp("_input_layout_molblock", input_2d_block)
    return canonical, molecule, molblock, warnings


def _methyl_parent(atom):
    """Index of the CH3/CH4 carbon whose H average by rotation, else None."""
    parent = atom.GetNeighbors()[0] if atom.GetAtomicNum() == 1 and atom.GetDegree() == 1 else None
    if parent is not None and parent.GetAtomicNum() == 6 and parent.GetDegree() == 4 \
            and sum(n.GetAtomicNum() == 1 for n in parent.GetNeighbors()) in (3, 4):
        return parent.GetIdx()
    return None


def _positions(engine, result, molecule):
    """Preserve individual predictions. Only average H on the same rotating CH3."""
    rows = []
    groups = {}
    atom_count = molecule.GetNumAtoms()
    seen = set()
    for shift in result["shifts"]:
        index = shift["atom_index"]
        if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < atom_count or index in seen:
            raise ValueError(f"{engine} returned a repeated or invalid atom index: {index!r}")
        seen.add(index)
        atom = molecule.GetAtomWithIdx(index)
        nucleus = shift["nucleus"]
        if nucleus != NUCLEI.get(atom.GetAtomicNum()):
            raise ValueError(f"{engine} returned {nucleus} for atom {index} ({atom.GetSymbol()}).")
        ppm = float(shift["shift_ppm"])
        if not math.isfinite(ppm):
            raise ValueError(f"{engine} returned a nonfinite shift for atom {index}.")
        parent = atom.GetNeighbors()[0] if nucleus == "1H" and atom.GetDegree() == 1 else None
        parent_index = parent.GetIdx() if parent is not None else None
        width = shift.get("uncertainty_ppm")
        row = {"engine": engine, "nucleus": nucleus, "atom_index": index,
               "attached_atom_index": parent_index, "shift_ppm": ppm,
               "uncertainty_ppm": None if width is None else float(width), "confidence": shift.get("confidence"),
               "conformer_sd_ppm": shift.get("conformer_sd_ppm")}
        rows.append(row)
        methyl = _methyl_parent(atom)
        groups.setdefault((nucleus, index if methyl is None else methyl), []).append(row)
    if not rows:
        raise ValueError(f"{engine} returned no shifts.")
    return rows, [_center(members) for members in groups.values()]


def _center(members):
    """Average shift of grouped atoms; keep the widest uncertainty and lowest confidence."""
    widths = [m["uncertainty_ppm"] for m in members if m["uncertainty_ppm"] is not None]
    labels = [m["confidence"] for m in members if m["confidence"]]
    return {"engine": members[0]["engine"], "nucleus": members[0]["nucleus"],
            "atom_indices": " ".join(str(m["atom_index"]) for m in members), "atom_count": len(members),
            "shift_ppm": sum(m["shift_ppm"] for m in members) / len(members),
            "uncertainty_ppm": max(widths) if widths else None,
            "confidence": max(labels, key=lambda c: CONFIDENCE_RANK.get(c, 3)) if labels else None}


def _correlations(rows, molecule):
    """Predicted HSQC (1-bond) and HMBC (2-3-bond) H-C pairs from shortest bond-graph distances."""
    from rdkit import Chem
    distance = Chem.GetDistanceMatrix(molecule)
    carbons = [a for a in molecule.GetAtoms() if a.GetAtomicNum() == 6]
    hsqc, hmbc = [], []
    by_atom = {row["atom_index"]: row for row in rows}
    has_h = any(r["nucleus"] == "1H" for r in rows)
    groups = {}
    for atom in molecule.GetAtoms():
        if atom.GetAtomicNum() == 1 and atom.GetDegree() == 1:
            if has_h:
                methyl = _methyl_parent(atom)
                key = ("H", atom.GetIdx()) if methyl is None else ("C", methyl)
            else:  # 13C-only engines have no per-H shifts; avoid duplicate blank-1H CH2/NH2 rows.
                key = ("P", atom.GetNeighbors()[0].GetIdx())
            groups.setdefault(key, []).append(atom.GetIdx())
    for members in groups.values():
        h = _center([by_atom[i] for i in members]) if all(i in by_atom for i in members) else None
        parent = molecule.GetAtomWithIdx(members[0]).GetNeighbors()[0]
        for carbon in carbons:
            bonds, c = int(distance[members[0], carbon.GetIdx()]), by_atom.get(carbon.GetIdx())
            if bonds > 3 or c is None:
                continue
            n_h = sum(n.GetAtomicNum() == 1 for n in carbon.GetNeighbors())
            row = {"engine": c["engine"], "h_atoms": " ".join(map(str, members)),
                   "h_attached_to": f"{parent.GetSymbol()}{parent.GetIdx()}",
                   "shift_h_ppm": h and h["shift_ppm"], "uncertainty_h_ppm": h and h["uncertainty_ppm"],
                   "c_atom": carbon.GetIdx(), "c_type": "C" + (f"H{n_h}" if n_h > 1 else "H" * n_h),
                   "shift_c_ppm": c["shift_ppm"], "uncertainty_c_ppm": c["uncertainty_ppm"],
                   "confidence_c": c["confidence"]}
            (hsqc if bonds == 1 else hmbc).append(row if bonds == 1 else {**row, "bonds": bonds})
    return hsqc, hmbc


def _write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _valid_batch_name(name):
    if not name or not re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9_-])?", name):
        return False
    lower = name.casefold()
    if lower in {"batch.json", "_workers"} or name.split(".")[0].upper() in WINDOWS_RESERVED:
        return False
    return True


def _read_batch(path, root):
    """Candidates from a CSV with `name` and `smiles` or `structure` columns (optional `layout`)."""
    path = Path(path)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    items, seen = [], set()
    for number, row in enumerate(rows, 2):
        value = {k: (row.get(k) or "").strip() or None for k in ("name", "smiles", "structure", "layout")}
        name = value["name"]
        if not _valid_batch_name(name) or name.casefold() in seen:
            raise ValueError(f"Batch row {number}: give a unique, valid folder name of letters, digits, '.', '_' or '-'.")
        seen.add(name.casefold())
        for key in ("structure", "layout"):
            if value[key]:
                value[key] = path.parent / value[key]
        items.append({**value, "dest": root / name})
    if not items:
        raise ValueError("The batch file lists no candidates.")
    return items


def _layout(item):
    """Explicit layout file, else a 2D input MOL/SDF, whose orientation the structure figure follows."""
    from rdkit import Chem
    if item.get("layout"):
        try:
            mol = _read_mol_file(item["layout"])
        except Exception as exc:
            item["info"]["warnings"].append(f"Layout template ignored ({exc}); the default depiction was used.")
            return None
        if mol is None or not mol.GetNumConformers() or mol.GetConformer().Is3D():
            item["info"]["warnings"].append("Layout template ignored because it has no 2D coordinates; the default depiction was used.")
            return None
        return mol
    if item["molecule"].HasProp("_input_layout_molblock"):
        return Chem.MolFromMolBlock(item["molecule"].GetProp("_input_layout_molblock"))
    return None


def _record(item, engine, result, seconds, batch_size):
    try:
        if "error" in result:
            raise RuntimeError(result["error"])
        rows, centers = _positions(engine, result, item["molecule"])
        (item["dest"] / engine).mkdir(exist_ok=True)
        write_json(item["dest"] / engine / "prediction.json", result)
        item["rows"], item["centers"] = rows, centers
        item["info"]["engines"][engine] = {"status": "complete", "seconds": seconds, "batch_size": batch_size,
                                           "atom_count": len(rows), "warnings": result.get("warnings", []),
                                           "details": f"{engine}/prediction.json"}
    except Exception as exc:
        item["info"]["engines"][engine] = {"status": "failed", "error": str(exc)}
        item["errors"].append(f"{engine}: {exc}")


def _write_outputs(item, engine, plot, correlations):
    dest, info = item["dest"], item["info"]
    try:
        if item.get("rows"):
            rows, centers = item["rows"], item["centers"]
            _write_csv(dest / "shifts.csv", rows)
            _write_csv(dest / "positions.csv", centers)
            if correlations:
                for name, table in zip(("hsqc", "hmbc"), _correlations(rows, item["molecule"])):
                    info.setdefault("correlation_rows", {})[name] = len(table)
                    if table:
                        _write_csv(dest / f"{name}.csv", table)
            if plot:
                panels = [(ENGINES[engine], {r["atom_index"]: r["shift_ppm"] for r in rows})]
                try:
                    from .structure_figure import draw_shift_structures
                    info["warnings"] += draw_shift_structures(item["molecule"], panels, dest / "structure_shifts.png",
                                                              layout=_layout(item))
                except Exception as exc:
                    info["warnings"].append(f"Structure figure not drawn: {exc}")
    except Exception as exc:
        item["errors"].append(f"output: {exc}")
        info["output_error"] = str(exc)
    write_json(dest / "run.json", info)


def run_prediction(*, smiles=None, structure=None, batch=None, engine="csp5", solvent="cdcl3",
                   conformers=DEFAULT_CONFORMERS, temperature_k=DEFAULT_TEMPERATURE_K, plot=True,
                   correlations=False, layout=None, output, executable=None, worker_timeout_s=None):
    """Write a new run directory for one engine.

    `batch` is a CSV of candidates; each gets its own subfolder, and the engine's interpreter,
    libraries and weights load once for the whole batch. `executable` overrides the engine's Python.
    `worker_timeout_s` is the worker's wall-clock deadline; by default it scales with the workload."""
    if engine not in ADAPTERS:
        raise ValueError(f"Select one engine from {', '.join(ADAPTERS)}.")
    conformers = DEFAULT_CONFORMERS if conformers is None else conformers
    temperature_k = DEFAULT_TEMPERATURE_K if temperature_k is None else temperature_k
    if isinstance(conformers, bool) or not isinstance(conformers, int) or conformers < 1:
        raise ValueError("Specify a positive conformer count.")
    if not math.isfinite(temperature_k) or temperature_k <= 0:
        raise ValueError("Conformer weighting temperature must be a positive finite value in kelvin.")
    if worker_timeout_s is not None and (not math.isfinite(worker_timeout_s) or worker_timeout_s <= 0):
        raise ValueError("The worker timeout must be a positive finite number of seconds.")
    if batch is not None and layout is not None:
        raise ValueError("Specify per-candidate layouts in the batch CSV 'layout' column rather than --layout.")
    solvent_norm = _normalize_solvent(solvent)
    root = Path(output).resolve()
    items = [{"name": None, "smiles": smiles, "structure": structure, "layout": layout, "dest": root}] \
        if batch is None else _read_batch(batch, root)
    prepared = []
    for item in items:
        try:
            canonical, molecule, molblock, warnings = _structure(item["smiles"], item["structure"])
            skip_reason = _ineligible_reason(engine, molecule, solvent_norm)
            if skip_reason and batch is None:
                raise ValueError(f"{engine}: {skip_reason}")
        except Exception as exc:
            if batch is None:
                raise
            item["error"] = str(exc)
            continue
        if skip_reason:
            warnings.append(f"{engine} skipped: {skip_reason}")
        item.update(molecule=molecule, molblock=molblock, skipped=bool(skip_reason), errors=[], info={
            "name": item["name"], "smiles": canonical,
            "input": item["smiles"] if item["structure"] is None else str(Path(item["structure"]).resolve()),
            "atom_indices": "Zero-based positions in structure.sdf, including explicit hydrogens.",
            "solvent_requested": solvent, "solvent_normalized": solvent_norm,
            "conformers_requested": conformers, "temperature_K_requested": temperature_k, "warnings": warnings,
            "position_convention": "One position per atom, with protons on each CH3 or CH4 carbon averaged. "
                                   "Other sites require manual equivalence checking.",
            "engines": {engine: {"status": "skipped", "reason": skip_reason}} if skip_reason else {}})
        prepared.append(item)
    members = [item for item in prepared if not item["skipped"]]
    if not members:
        reasons = [f"{item['name']}: {item.get('error') or item['info']['engines'][engine]['reason']}" for item in items]
        raise ValueError(" | ".join(reasons))
    root.mkdir(parents=True, exist_ok=False)
    for item in prepared:
        item["dest"].mkdir(exist_ok=True)
        (item["dest"] / "structure.sdf").write_text(item["molblock"] + "$$$$\n", encoding="utf-8")
    workdir = root if batch is None else root / "_workers" / engine
    if worker_timeout_s is None:
        worker_timeout_s = WORKER_STARTUP_S + len(members) * conformers * ADAPTERS[engine].TIMEOUT_PER_CONFORMER_S
    start = monotonic()
    try:
        request = {"molecules": [item["info"]["smiles"] for item in members],
                   "solvent": solvent_norm, "conformers": conformers, "temperature_k": temperature_k}
        results = run_worker(engine, ADAPTERS[engine].__file__, request, workdir, executable,
                             timeout_s=worker_timeout_s)["results"]
        if len(results) != len(members):
            raise ValueError(f"{engine} returned {len(results)} results for {len(members)} structures.")
        seconds = round(monotonic() - start, 2)
    except Exception as exc:
        results, seconds = [{"error": str(exc)}] * len(members), None
    for item, result in zip(members, results):
        _record(item, engine, result, seconds, len(members))
    for item in prepared:
        _write_outputs(item, engine, plot, correlations)
    if batch is None:
        if prepared[0]["errors"]:
            raise RuntimeError(f"Results in {root}. " + " | ".join(prepared[0]["errors"]))
        return root
    for directory in (workdir, workdir.parent):
        if directory.is_dir() and not any(directory.iterdir()):
            directory.rmdir()
    write_json(root / "batch.json", {"engine": engine, "engines": [engine], "solvent_normalized": solvent_norm,
                                     "conformers_requested": conformers, "elapsed_seconds": seconds, "candidates": [
        {"name": item["name"],
         "input": item["smiles"] or (str(item["structure"]) if item["structure"] else None),
         "error": item.get("error") or (item["info"].get("output_error") if "info" in item else None),
         "engines": {e: s["status"] for e, s in item["info"]["engines"].items()} if "info" in item else {}}
        for item in items]})
    failed = [item["name"] for item in items if item.get("error") or item.get("errors")]
    if failed:
        raise RuntimeError(f"Results in {root}. Failures for {', '.join(failed)}; see batch.json and run.json files.")
    return root
