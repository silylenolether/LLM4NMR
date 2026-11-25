"""Forward shift predictions for proposed structures, with separate engine results."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from importlib import import_module
import math
from pathlib import Path
import re
from time import monotonic

from .storage import write_json


ENGINES = {"csp5": ("CSP5", "#006b6b"), "cascade": ("CASCADE-2.0", "#965110"), "magnet": ("MagNET", "#855392")}
NUCLEI = {1: "1H", 6: "13C"}
CONFIDENCE_RANK = {"high": 0, "moderate": 1, "low": 2}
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
ENGINE_ELEMENTS = {
    "csp5": {"H", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Br", "I"},
    "cascade": {"H", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Br", "I"},
    "magnet": {"H", "C", "N", "O", "F", "Cl", "S"},
}
MAGNET_SOLVENTS = {
    "cdcl3", "cd2cl2", "c6d6", "cd3cn", "cd3od", "d2o", "acetone-d6",
    "dmso-d6", "thf-d8", "toluene-d8", "chlorobenzene-d5", "trifluoroethanol-d3",
}


def _normalize_solvent(solvent):
    if not solvent or not solvent.strip():
        raise ValueError("Specify a positive conformer count and a solvent.")
    key = solvent.strip().lower()
    if "/" in key:
        parts = [SOLVENT_ALIASES.get(p.strip(), p.strip()) for p in key.split("/") if p.strip()]
        if not parts:
            raise ValueError("Specify a positive conformer count and a solvent.")
        return parts[0] if all(p == parts[0] for p in parts) else "/".join(parts)
    return SOLVENT_ALIASES.get(key, key)


def _ineligible_reason(engine, molecule, solvent):
    from rdkit import Chem
    atoms = list(molecule.GetAtoms())
    atomic_nums = {a.GetAtomicNum() for a in atoms}
    if engine == "cascade":
        if 6 not in atomic_nums:
            return "CASCADE-2.0 predicts 13C only and requires at least one carbon atom."
    elif not ({1, 6} & atomic_nums):
        return f"{ENGINES[engine][0]} requires at least one hydrogen or carbon atom."
    allowed = ENGINE_ELEMENTS.get(engine)
    if allowed is not None:
        unsupported = sorted({a.GetSymbol() for a in atoms} - allowed)
        if unsupported:
            return (f"Unsupported elements for {ENGINES[engine][0]}: {', '.join(unsupported)} "
                    f"(supports {', '.join(sorted(allowed))}).")
    if engine in ("cascade", "magnet") and Chem.GetFormalCharge(molecule) != 0:
        return f"{ENGINES[engine][0]} requires a net-neutral molecule."
    if engine == "magnet" and solvent not in MAGNET_SOLVENTS:
        return (f"Unsupported solvent for MagNET: {solvent!r} "
                f"(calibrated for {', '.join(sorted(MAGNET_SOLVENTS))}).")
    return None


def _structure(smiles, structure):
    try:
        from rdkit import Chem
        from rdkit.Chem import rdDepictor
    except ImportError as exc:
        raise RuntimeError("Structure input requires RDKit in the toolkit environment (reports extra).") from exc
    if (smiles is None) == (structure is None):
        raise ValueError("Supply one SMILES string or one MOL/SDF file.")
    if structure is None:
        source = Chem.MolFromSmiles(smiles)
    else:
        path = Path(structure)
        if path.suffix.lower() == ".mol":
            source = Chem.MolFromMolFile(str(path))
        elif path.suffix.lower() == ".sdf":
            records = Chem.SDMolSupplier(str(path))
            if len(records) != 1:
                raise ValueError("Expected one molecule in the SDF file.")
            source = records[0]
        else:
            raise ValueError("Use a .mol or .sdf structure file.")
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
    allow_nontetrahedral = Chem.GetAllowNontetrahedralChirality()
    try:
        Chem.SetAllowNontetrahedralChirality(False)
        stereo = list(Chem.FindPotentialStereo(source))
    finally:
        Chem.SetAllowNontetrahedralChirality(allow_nontetrahedral)
    has_unassigned_stereo = any(s.specified != Chem.StereoSpecified.Specified for s in stereo)
    only_enantiomers = len(stereo) == 1 and stereo[0].type == Chem.StereoType.Atom_Tetrahedral
    if has_unassigned_stereo and not only_enantiomers:
        raise ValueError("Specify each stereocenter and alkene geometry, or predict its explicit candidates separately.")
    warnings = []
    if has_unassigned_stereo:
        source.GetAtomWithIdx(stereo[0].centeredOn).SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CCW)
        warnings.append("One representative enantiomer was used for the single unspecified stereocenter.")
    canonical = Chem.MolToSmiles(source, isomericSmiles=True)
    molecule = Chem.AddHs(Chem.MolFromSmiles(canonical))
    rdDepictor.Compute2DCoords(molecule)
    return canonical, molecule, Chem.MolToMolBlock(molecule), warnings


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
        if nucleus not in NUCLEI.values() or nucleus != NUCLEI.get(atom.GetAtomicNum()):
            raise ValueError(f"{engine} returned {nucleus} for atom {index} ({atom.GetSymbol()}).")
        ppm = float(shift["shift_ppm"])
        if not math.isfinite(ppm):
            raise ValueError(f"{engine} returned a nonfinite shift for atom {index}.")
        parent = atom.GetNeighbors()[0] if nucleus == "1H" and atom.GetDegree() == 1 else None
        parent_index = parent.GetIdx() if parent is not None else None
        width = shift.get("uncertainty_ppm")
        row = {"engine": engine, "nucleus": nucleus, "atom_index": index,
               "attached_atom_index": parent_index, "shift_ppm": ppm,
               "uncertainty_ppm": None if width is None else float(width), "confidence": shift.get("confidence")}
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
    """Predicted HSQC (1-bond) and HMBC (2-3-bond) H-C pairs from bond-graph distances."""
    from rdkit import Chem
    distance = Chem.GetDistanceMatrix(molecule)
    groups = {}
    for atom in molecule.GetAtoms():
        if atom.GetAtomicNum() == 1 and atom.GetDegree() == 1:
            methyl = _methyl_parent(atom)
            groups.setdefault(("H", atom.GetIdx()) if methyl is None else ("C", methyl), []).append(atom.GetIdx())
    carbons = [a for a in molecule.GetAtoms() if a.GetAtomicNum() == 6]
    hsqc, hmbc = [], []
    for engine in dict.fromkeys(row["engine"] for row in rows):
        by_atom = {row["atom_index"]: row for row in rows if row["engine"] == engine}
        for members in groups.values():
            h = _center([by_atom[i] for i in members]) if all(i in by_atom for i in members) else None
            parent = molecule.GetAtomWithIdx(members[0]).GetNeighbors()[0]
            for carbon in carbons:
                bonds, c = int(distance[members[0], carbon.GetIdx()]), by_atom.get(carbon.GetIdx())
                if bonds > 3 or c is None:
                    continue
                n_h = sum(n.GetAtomicNum() == 1 for n in carbon.GetNeighbors())
                row = {"engine": engine, "h_atoms": " ".join(map(str, members)),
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


def _plot_positions(path, centers, engines):
    from matplotlib.figure import Figure
    nuclei = [key for key in NUCLEI.values() if any(p["nucleus"] == key for p in centers)]
    figure = Figure(figsize=(8, 1.9 * len(nuclei) + 0.55), layout="constrained")
    for panel, nucleus in enumerate(nuclei, 1):
        axis = figure.add_subplot(len(nuclei), 1, panel)
        rows = [row for row in centers if row["nucleus"] == nucleus]
        present = [engine for engine in engines if any(row["engine"] == engine for row in rows)]
        for i, engine in enumerate(present):
            x = [row["shift_ppm"] for row in rows if row["engine"] == engine]
            axis.vlines(x, i - 0.28, i + 0.28, color=ENGINES[engine][1], linewidth=1.6)
        bounds = [row["shift_ppm"] for row in rows]
        pad = max(0.2 if nucleus == "1H" else 2.0, 0.05 * (max(bounds) - min(bounds)))
        axis.set_xlim(max(bounds) + pad, min(bounds) - pad)
        axis.set_ylim(len(present) - 0.5, -0.5)
        axis.set_yticks(range(len(present)), [ENGINES[engine][0] for engine in present])
        axis.set_xlabel(("¹H" if nucleus == "1H" else "¹³C") + " chemical shift (ppm)")
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.tick_params(axis="y", length=0)
    figure.suptitle("Predicted resonance positions")
    figure.savefig(path, dpi=150)


def _read_batch(path, root):
    """Candidates from a CSV with `name` and `smiles` or `structure` columns (optional `layout`)."""
    path = Path(path)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    items, names = [], set()
    for number, row in enumerate(rows, 2):
        value = {k: (row.get(k) or "").strip() or None for k in ("name", "smiles", "structure", "layout")}
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", value["name"] or "") or value["name"] in names:
            raise ValueError(f"Batch row {number}: give a unique name of letters, digits, '.', '_' or '-'.")
        names.add(value["name"])
        for key in ("structure", "layout"):
            if value[key]:
                value[key] = path.parent / value[key]
        items.append({**value, "dest": root / value["name"]})
    if not items:
        raise ValueError("The batch file lists no candidates.")
    return items


def _layout(item):
    """Explicit layout file, else a 2D input MOL/SDF, whose orientation the structure figure follows."""
    from rdkit import Chem
    path = item.get("layout") or item.get("structure")
    if not path:
        return None
    mol = Chem.MolFromMolFile(str(path)) if Path(path).suffix.lower() == ".mol" \
        else next(iter(Chem.SDMolSupplier(str(path))), None)
    if mol is None or not mol.GetNumConformers() or (mol.GetConformer().Is3D() and not item.get("layout")):
        return None
    return mol


def _record(item, engine, result, seconds, batch_size, temperature_k):
    try:
        if "error" in result:
            raise RuntimeError(result["error"])
        if temperature_k is not None and engine not in ("csp5", "cascade"):
            result.setdefault("warnings", []).append(f"{engine} does not use the requested weighting temperature.")
        rows, centers = _positions(engine, result, item["molecule"])
        (item["dest"] / engine).mkdir(exist_ok=True)
        write_json(item["dest"] / engine / "prediction.json", result)
        item["by_engine"][engine] = (rows, centers)
        item["info"]["engines"][engine] = {"status": "complete", "seconds": seconds, "batch_size": batch_size,
                                           "atom_count": len(rows), "warnings": result.get("warnings", []),
                                           "details": f"{engine}/prediction.json"}
    except Exception as exc:
        item["info"]["engines"][engine] = {"status": "failed", "error": str(exc)}
        item["errors"].append(f"{engine}: {exc}")


def _write_outputs(item, engines, plot, correlations):
    by_engine, dest, info = item["by_engine"], item["dest"], item["info"]
    if by_engine:
        rows = [row for engine in engines if engine in by_engine for row in by_engine[engine][0]]
        centers = [row for engine in engines if engine in by_engine for row in by_engine[engine][1]]
        _write_csv(dest / "shifts.csv", rows)
        _write_csv(dest / "positions.csv", centers)
        if correlations:
            for name, table in zip(("hsqc", "hmbc"), _correlations(rows, item["molecule"])):
                info.setdefault("correlation_rows", {})[name] = len(table)
                if table:
                    _write_csv(dest / f"{name}.csv", table)
        if plot:
            _plot_positions(dest / "sticks.png", centers, engines)
            panels = [(ENGINES[e][0], {r["atom_index"]: r["shift_ppm"] for r in by_engine[e][0]})
                      for e in engines if e in by_engine]
            try:
                from .structure_figure import draw_shift_structures
                info["warnings"] += draw_shift_structures(item["molecule"], panels, dest / "structure_shifts.png",
                                                          layout=_layout(item))
            except Exception as exc:
                info["warnings"].append(f"Structure figure not drawn: {exc}")
    write_json(dest / "run.json", info)


def run_prediction(*, smiles=None, structure=None, batch=None, engines=("csp5",), solvent="cdcl3", conformers=5,
                   temperature_k=None, plot=True, correlations=False, layout=None, output, executables=None):
    """Write a new run directory. Retain successful predictions if a sibling engine fails.

    `batch` is a CSV of candidates; each gets its own subfolder, and each engine's interpreter,
    libraries and weights load once for the whole batch."""
    if not engines or len(set(engines)) != len(engines) or any(e not in ENGINES for e in engines):
        raise ValueError(f"Select unique engines from {', '.join(ENGINES)}.")
    if conformers < 1:
        raise ValueError("Specify a positive conformer count and a solvent.")
    solvent_norm = _normalize_solvent(solvent)
    if temperature_k is not None and (not math.isfinite(temperature_k) or temperature_k <= 0):
        raise ValueError("Conformer weighting temperature must be a positive finite value in kelvin.")
    root = Path(output).resolve()
    items = [{"name": None, "smiles": smiles, "structure": structure, "layout": layout, "dest": root}] \
        if batch is None else _read_batch(batch, root)
    prepared = []
    for item in items:
        try:
            canonical, molecule, molblock, warnings = _structure(item["smiles"], item["structure"])
            skipped = {e: r for e in engines if (r := _ineligible_reason(e, molecule, solvent_norm))}
            if len(skipped) == len(engines):
                raise ValueError(" | ".join(f"{engine}: {reason}" for engine, reason in skipped.items()))
        except Exception as exc:
            if batch is None:
                raise
            item["error"] = str(exc)
            continue
        warnings += [f"{engine} skipped: {reason}" for engine, reason in skipped.items()]
        item.update(molecule=molecule, molblock=molblock, skipped=skipped, by_engine={}, errors=[], info={
            "name": item["name"], "smiles": canonical,
            "input": item["smiles"] if item["structure"] is None else str(Path(item["structure"]).resolve()),
            "atom_indices": "Zero-based positions in structure.sdf, including explicit hydrogens.",
            "solvent_requested": solvent, "solvent_normalized": solvent_norm, "conformers_requested": conformers,
            "temperature_K_requested": temperature_k, "warnings": warnings,
            "position_convention": "One position per atom, with protons on each CH3 or CH4 carbon averaged. "
                                   "Other sites can overlap. Stick lengths are identifiers.",
            "engines": {engine: {"status": "skipped", "reason": reason} for engine, reason in skipped.items()}})
        prepared.append(item)
    if not prepared:
        raise ValueError(" | ".join(f"{item['name']}: {item['error']}" for item in items))
    root.mkdir(parents=True, exist_ok=False)
    for item in prepared:
        item["dest"].mkdir(exist_ok=True)
        (item["dest"] / "structure.sdf").write_text(item["molblock"] + "$$$$\n", encoding="utf-8")
    workers = root if batch is None else root / "_workers"

    def run(engine, members):
        start = monotonic()
        options = {"temperature_k": temperature_k} if temperature_k is not None and engine in ("csp5", "cascade") else {}
        adapter = import_module(f".predict_{engine}", __package__)
        results = adapter.predict([item["info"]["smiles"] for item in members], solvent=solvent_norm,
                                  conformers=conformers, workdir=workers / engine,
                                  executable=(executables or {}).get(engine), **options)
        if len(results) != len(members):
            raise ValueError(f"{engine} returned {len(results)} results for {len(members)} structures.")
        return results, round(monotonic() - start, 2)

    jobs = {e: [item for item in prepared if e not in item["skipped"]] for e in engines}
    jobs = {e: members for e, members in jobs.items() if members}
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        tasks = {pool.submit(run, engine, members): engine for engine, members in jobs.items()}
        for task in as_completed(tasks):
            engine, members = tasks[task], jobs[tasks[task]]
            try:
                results, seconds = task.result()
            except Exception as exc:
                results, seconds = [{"error": str(exc)}] * len(members), None
            for item, result in zip(members, results):
                _record(item, engine, result, seconds, len(members), temperature_k)
    for item in prepared:
        _write_outputs(item, engines, plot, correlations)
    if batch is None:
        if prepared[0]["errors"]:
            raise RuntimeError(f"Results in {root}. " + " | ".join(prepared[0]["errors"]))
        return root
    for directory in [*(workers / e for e in jobs), workers]:
        if directory.is_dir() and not any(directory.iterdir()):
            directory.rmdir()
    write_json(root / "batch.json", {"engines": list(engines), "solvent_normalized": solvent_norm, "candidates": [
        {"name": item["name"], "input": item["smiles"] or str(item["structure"]), "error": item.get("error"),
         "engines": {e: s["status"] for e, s in item["info"]["engines"].items()} if "info" in item else {}}
        for item in items]})
    failed = [item["name"] for item in items if item.get("error") or item.get("errors")]
    if failed:
        raise RuntimeError(f"Results in {root}. Failures for {', '.join(failed)}; see batch.json and run.json files.")
    return root
