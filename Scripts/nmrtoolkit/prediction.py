"""Forward shift predictions for one proposed structure, with separate engine results."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from importlib import import_module
import math
from pathlib import Path
from time import monotonic

from .storage import write_json


ENGINES = {"csp5": ("CSP5", "#006b6b"), "cascade": ("CASCADE-2.0", "#965110"),
           "fullsspruce": ("FullSSPrUCe", "#355f9c"), "magnet": ("MagNET", "#855392")}
NUCLEI = {1: "1H", 6: "13C"}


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
    canonical = Chem.MolToSmiles(source, isomericSmiles=True)
    molecule = Chem.AddHs(Chem.MolFromSmiles(canonical))
    rdDepictor.Compute2DCoords(molecule)
    warnings = []
    if any(s.specified == Chem.StereoSpecified.Unspecified for s in Chem.FindPotentialStereo(source)):
        warnings.append("The input leaves stereochemistry unspecified. A 3D engine may select one configuration.")
    return canonical, molecule, Chem.MolToMolBlock(molecule), warnings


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
        row = {"engine": engine, "nucleus": nucleus, "atom_index": index,
               "attached_atom_index": parent_index, "shift_ppm": ppm}
        rows.append(row)
        group = (nucleus, index)
        if parent is not None and parent.GetAtomicNum() == 6 and parent.GetDegree() == 4:
            hydrogens = sum(n.GetAtomicNum() == 1 for n in parent.GetNeighbors())
            if hydrogens in (3, 4):
                group = (nucleus, parent_index)
        groups.setdefault(group, []).append(row)
    if not rows:
        raise ValueError(f"{engine} returned no shifts.")
    centers = [{"engine": engine, "nucleus": members[0]["nucleus"],
                "atom_indices": " ".join(str(item["atom_index"]) for item in members),
                "atom_count": len(members),
                "shift_ppm": sum(item["shift_ppm"] for item in members) / len(members)}
               for members in groups.values()]
    return rows, centers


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


def run_prediction(*, smiles=None, structure=None, engines=("csp5",), solvent="cdcl3",
                   conformers=1, temperature_k=None, plot=True, output, executables=None):
    """Write a new run directory. Retain successful predictions if a sibling engine fails."""
    if not engines or len(set(engines)) != len(engines) or any(e not in ENGINES for e in engines):
        raise ValueError(f"Select unique engines from {', '.join(ENGINES)}.")
    if conformers < 1 or not solvent or not solvent.strip():
        raise ValueError("Specify a positive conformer count and a solvent.")
    if temperature_k is not None and (not math.isfinite(temperature_k) or temperature_k <= 0):
        raise ValueError("Conformer weighting temperature must be a positive finite value in kelvin.")
    canonical, molecule, molblock, warnings = _structure(smiles, structure)
    destination = Path(output).resolve()
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "structure.sdf").write_text(molblock + "$$$$\n", encoding="utf-8")
    info = {"smiles": canonical, "input": smiles if structure is None else str(Path(structure).resolve()),
            "atom_indices": "Zero-based positions in structure.sdf, including explicit hydrogens.",
            "solvent_requested": solvent, "conformers_requested": conformers,
            "temperature_K_requested": temperature_k, "warnings": warnings,
            "position_convention": "One position per atom, with protons on each CH3 or CH4 carbon averaged. "
                                   "Other sites can overlap. Stick lengths are identifiers.",
            "engines": {}}
    by_engine = {}
    errors = []

    def run(engine):
        start = monotonic()
        directory = destination / engine
        directory.mkdir()
        adapter = import_module(f".predict_{engine}", __package__)
        options = {"temperature_k": temperature_k} if temperature_k is not None and engine in ("csp5", "cascade") else {}
        result = adapter.predict(canonical, solvent=solvent.strip(), conformers=conformers, workdir=directory,
                                 executable=(executables or {}).get(engine), **options)
        if temperature_k is not None and not options:
            result.setdefault("warnings", []).append(f"{engine} does not use the requested weighting temperature.")
        rows, centers = _positions(engine, result, molecule)
        write_json(directory / "prediction.json", result)
        return rows, centers, round(monotonic() - start, 2), result.get("warnings", [])

    with ThreadPoolExecutor(max_workers=len(engines)) as pool:
        tasks = {pool.submit(run, engine): engine for engine in engines}
        for task in as_completed(tasks):
            engine = tasks[task]
            try:
                rows, centers, seconds, engine_warnings = task.result()
                by_engine[engine] = (rows, centers)
                info["engines"][engine] = {"status": "complete", "seconds": seconds,
                                          "atom_count": len(rows), "warnings": engine_warnings,
                                          "details": f"{engine}/prediction.json"}
            except Exception as exc:
                info["engines"][engine] = {"status": "failed", "error": str(exc)}
                errors.append(f"{engine}: {exc}")
    if by_engine:
        rows = [row for engine in engines if engine in by_engine for row in by_engine[engine][0]]
        centers = [row for engine in engines if engine in by_engine for row in by_engine[engine][1]]
        _write_csv(destination / "shifts.csv", rows)
        _write_csv(destination / "positions.csv", centers)
        if plot:
            _plot_positions(destination / "sticks.png", centers, engines)
    write_json(destination / "run.json", info)
    if errors:
        raise RuntimeError(f"Results in {destination}. " + " | ".join(errors))
    return destination
