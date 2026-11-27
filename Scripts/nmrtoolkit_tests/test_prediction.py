import csv
import json
import sys
import time

import pytest

from nmrtoolkit import prediction
from nmrtoolkit.cli import main
from nmrtoolkit.prediction_worker import run_worker


Chem = pytest.importorskip("rdkit.Chem")


def fake_worker(monkeypatch, responder):
    """Patch prediction.run_worker once and record (engine, request) calls."""
    calls = []

    def _run(engine, script, request, workdir, executable=None, timeout_s=None):
        calls.append((engine, dict(request, executable=executable, timeout_s=timeout_s)))
        return {"results": [responder(engine, s, request) for s in request["molecules"]]}

    monkeypatch.setattr(prediction, "run_worker", _run)
    return calls


def test_worker_removes_scratch_and_keeps_failure_diagnostic(tmp_path):
    script = tmp_path / "sample_worker.py"
    script.write_text("import json, sys\nfrom pathlib import Path\n"
                      "Path('intermediate.txt').write_text('scratch')\n"
                      "req = json.load(sys.stdin)\n"
                      "if req.get('bad_json'): print('not-json'); raise SystemExit(0)\n"
                      "if req['fail']:\n"
                      "    sys.stderr.write('engine failed\\nUserWarning: deprecated\\n')\n"
                      "    raise SystemExit(3)\n"
                      "print('{}')\n")
    out = tmp_path / "engine"
    assert run_worker("test", script, {"fail": False}, out, sys.executable) == {}
    assert list(out.iterdir()) == []
    with pytest.raises(RuntimeError, match=r"engine failed \(exit 3\)"):
        run_worker("test", script, {"fail": True}, out, sys.executable)
    assert [p.name for p in out.iterdir()] == ["error.log"]
    with pytest.raises(RuntimeError, match="invalid JSON"):
        run_worker("test", script, {"fail": False, "bad_json": True}, out, sys.executable)
    assert "not-json" in (out / "error.log").read_text(encoding="utf-8")


def test_worker_deadline_kills_a_stalled_engine(tmp_path):
    script = tmp_path / "stalled_worker.py"
    script.write_text("import sys, time\nsys.stderr.write('embedding...\\n'); sys.stderr.flush()\ntime.sleep(60)\n")
    out = tmp_path / "engine"
    with pytest.raises(RuntimeError, match=r"exceeded its 3 s deadline for 2 structure\(s\) x 3 conformer\(s\)"):
        run_worker("test", script, {"molecules": ["C", "CC"], "conformers": 3}, out, sys.executable, timeout_s=3)
    log = (out / "error.log").read_text(encoding="utf-8")
    assert "Timeout reported after" in log and "embedding..." in log

    # A request far larger than a pipe buffer, sent to a worker that stalls before reading it.
    big = {"molecules": ["C" * 64] * 60000, "conformers": 1}
    start = time.monotonic()
    with pytest.raises(RuntimeError, match="deadline"):
        run_worker("test", script, big, tmp_path / "big", sys.executable, timeout_s=0.5)
    assert time.monotonic() - start < 10


def test_worker_interpreter_explicit_paths_never_fall_back_to_path(tmp_path, monkeypatch):
    from nmrtoolkit import prediction_worker
    monkeypatch.setattr(prediction_worker.shutil, "which", lambda name: sys.executable)
    script = tmp_path / "ok_worker.py"
    script.write_text("print('{}')\n")
    explicit_paths = ["./missing-python.exe", str(tmp_path / "missing-python.exe"), tmp_path / "missing.exe"]
    if sys.platform == "win32":
        explicit_paths.append(".\\missing-python.exe")
    for explicit in explicit_paths:
        with pytest.raises(FileNotFoundError, match="missing"):
            run_worker("test", script, {}, tmp_path / "w", explicit)
    assert run_worker("test", script, {}, tmp_path / "w", "python-on-path") == {}  # bare name uses PATH


def test_cascade_readout_follows_upstream_single_carbon_repeat():
    from nmrtoolkit.predict_cascade import _per_carbon

    assert _per_carbon([[0.4], [0.4]], 1).tolist() == [0.4]  # Repeat layer doubles a lone target carbon
    assert _per_carbon([0.1, 0.2], 2).tolist() == [0.1, 0.2]
    for output, count in (([0.4], 1), ([0.4, 0.5], 1), ([0.4] * 3, 1), ([0.1, 0.2, 0.3], 2), ([0.1], 2)):
        with pytest.raises(ValueError, match="outputs for"):
            _per_carbon(output, count)


@pytest.mark.parametrize("smiles,error", [
    ("[CH3]", "closed-shell"),
    ("N[C@H](C)[C@H](F)[C@H](Cl)O |&1:3,5|", "stereoisomer"),
    ("CC(O)C(O)C", "stereocenter"),
    ("C[C@H](O)C(O)C", "stereocenter"),
    ("CC1CC2CCC1C2", "stereocenter"),
    ("CC1C[C@H]2CC[C@@H]1C2", "stereocenter"),
    ("O[C@H]1CC2CCC1C2", "stereocenter"),
    ("C1C[C@H]2CC[C@H]1C2", "realized in 3D"),
    ("CC=CC", "alkene geometry"),
])
def test_unsupported_state_fails_before_inference(smiles, error):
    with pytest.raises(ValueError, match=error):
        prediction._structure(smiles, None)


def test_single_stereocenter_and_cages_pass_preflight():
    canonical, _, _, warnings = prediction._structure("CC(O)CC", None)
    assert "@" in canonical
    assert any("enantiomer" in w for w in warnings)
    for achiral_cage in ("C1C2CC3CC1CC(C2)C3", "C1CC2CCC1C2", "C1CN2CCN1CC2",
                         "CC(C)C12CCC(C)(CC1)O2", "CC1(C)OC2CCC1(C)CC2"):
        _, _, _, cage_warnings = prediction._structure(achiral_cage, None)
        assert cage_warnings == []
    _, _, _, norbornanone_warnings = prediction._structure("O=C1CC2CCC1C2", None)
    assert any("enantiomer" in w for w in norbornanone_warnings)


def test_cli_takes_one_engine_and_its_interpreter_and_deadline(tmp_path, monkeypatch):
    dest = tmp_path / "multi"
    with pytest.raises(SystemExit) as rejected:
        main(["predict", "--smiles", "CCO", "--engine", "csp5", "cascade", "--out", str(dest)])
    assert rejected.value.code == 2 and not dest.exists()

    calls = fake_worker(monkeypatch, lambda engine, s, req: {"shifts": [{"nucleus": "13C", "atom_index": 0,
                                                                          "shift_ppm": 1.0}]})
    python = tmp_path / "engine-python.exe"
    assert main(["predict", "--smiles", "C", "--engine", "magnet", "--engine-python", str(python),
                 "--conformers", "4", "--no-plot", "--out", str(tmp_path / "default")]) == 0
    assert main(["predict", "--smiles", "C", "--engine", "csp5", "--worker-timeout-seconds", "45",
                 "--no-plot", "--out", str(tmp_path / "override")]) == 0
    assert [(e, r["executable"], r["timeout_s"]) for e, r in calls] == [
        ("magnet", str(python), prediction.WORKER_STARTUP_S + 4 * prediction.predict_magnet.TIMEOUT_PER_CONFORMER_S),
        ("csp5", None, 45.0)]
    for bad in ("0", "nan"):
        assert main(["predict", "--smiles", "C", "--worker-timeout-seconds", bad,
                     "--out", str(tmp_path / "bad_deadline")]) == 2
    assert not (tmp_path / "bad_deadline").exists()


def test_forward_cli_groups_rotating_methyl_and_preserves_other_h(tmp_path, monkeypatch):
    def responder(engine, smiles, req):
        molecule = Chem.AddHs(Chem.MolFromSmiles(smiles))
        shifts = [{"atom_index": a.GetIdx(), "nucleus": prediction.NUCLEI[a.GetAtomicNum()],
                   "shift_ppm": a.GetIdx() + 0.25}
                  for a in molecule.GetAtoms() if a.GetAtomicNum() in prediction.NUCLEI]
        return {"shifts": shifts}

    fake_worker(monkeypatch, responder)
    dest = tmp_path / "result"
    assert main(["predict", "--smiles", "CCO", "--out", str(dest)]) == 0
    with (dest / "positions.csv").open() as stream:
        centers = list(csv.DictReader(stream))
    proton_rows = [p for p in centers if p["nucleus"] == "1H"]
    assert sorted(int(p["atom_count"]) for p in proton_rows) == [1, 1, 1, 3]
    methyl = next(p for p in proton_rows if p["atom_count"] == "3")
    indices = [int(i) for i in methyl["atom_indices"].split()]
    assert float(methyl["shift_ppm"]) == pytest.approx(sum(indices) / 3 + 0.25)
    assert not (dest / "sticks.png").exists()
    assert (dest / "structure_shifts.png").read_bytes().startswith(b"\x89PNG")
    saved = Chem.SDMolSupplier(str(dest / "structure.sdf"), removeHs=False)[0]
    assert saved.GetNumAtoms() == 9
    assert all(saved.GetAtomWithIdx(i).GetAtomicNum() == 1 for i in indices)
    assert main(["predict", "--smiles", "CCO", "--out", str(dest)]) == 2


def test_correlation_tables_and_uncertainty_columns(tmp_path, monkeypatch):
    def responder(engine, smiles, req):  # ethanol: C0 methyl, C1 CH2, O2; H3-5 on C0, H6-7 on C1, H8 on O
        molecule = Chem.AddHs(Chem.MolFromSmiles(smiles))
        nuclei = (6,) if engine == "cascade" else (1, 6)
        return {"shifts": [{"atom_index": a.GetIdx(), "nucleus": prediction.NUCLEI[a.GetAtomicNum()],
                            "shift_ppm": float(a.GetIdx()), "uncertainty_ppm": 0.1 * (a.GetIdx() + 1),
                            "conformer_sd_ppm": 0.02 * a.GetIdx(),
                            "confidence": "low" if a.GetIdx() == 4 else "high"}
                           for a in molecule.GetAtoms() if a.GetAtomicNum() in nuclei]}

    fake_worker(monkeypatch, responder)
    dest = tmp_path / "corr"
    assert main(["predict", "--smiles", "CCO", "--correlations", "--no-plot", "--out", str(dest)]) == 0
    read = lambda root, name: list(csv.DictReader((root / name).open()))
    assert float(next(s for s in read(dest, "shifts.csv") if s["atom_index"] == "3")["conformer_sd_ppm"]) == pytest.approx(.06)
    methyl = next(p for p in read(dest, "positions.csv") if p["atom_indices"] == "3 4 5")
    assert float(methyl["uncertainty_ppm"]) == pytest.approx(0.6) and methyl["confidence"] == "low"
    hsqc = read(dest, "hsqc.csv")
    assert [(r["c_atom"], r["c_type"], r["h_atoms"]) for r in hsqc] == [("0", "CH3", "3 4 5"), ("1", "CH2", "6"),
                                                                        ("1", "CH2", "7")]
    assert float(hsqc[0]["shift_h_ppm"]) == pytest.approx(4.0) and float(hsqc[1]["uncertainty_c_ppm"]) == pytest.approx(0.2)
    hmbc = {(r["h_atoms"], r["c_atom"], r["bonds"]) for r in read(dest, "hmbc.csv")}
    assert hmbc == {("3 4 5", "1", "2"), ("6", "0", "2"), ("7", "0", "2"), ("8", "1", "2"), ("8", "0", "3")}

    # 13C-only engine (cascade) groups CH2 protons instead of emitting duplicate blank-1H rows.
    dest_c = tmp_path / "corr_cascade"
    assert main(["predict", "--smiles", "CCO", "--engine", "cascade", "--correlations", "--no-plot",
                 "--out", str(dest_c)]) == 0
    assert [(r["c_atom"], r["c_type"], r["h_atoms"], r["shift_h_ppm"]) for r in read(dest_c, "hsqc.csv")] == [
        ("0", "CH3", "3 4 5", ""), ("1", "CH2", "6 7", "")]
    assert {(r["h_atoms"], r["c_atom"], r["bonds"]) for r in read(dest_c, "hmbc.csv")} == {
        ("3 4 5", "1", "2"), ("6 7", "0", "2"), ("8", "1", "2"), ("8", "0", "3")}


def test_batch_loads_engine_once_isolates_bad_candidates_and_checks_names(tmp_path, monkeypatch, capsys):
    calls = fake_worker(
        monkeypatch,
        lambda engine, s, req: {"error": "no geometry"} if s == "CO" else
        {"shifts": [{"nucleus": "13C", "atom_index": 0, "shift_ppm": 50.0}]},
    )
    table = tmp_path / "candidates.csv"
    table.write_text("name,smiles\nmethane,C\nmethanol,CO\nsilane,C[SiH3]\nbroken,C1CC\n", encoding="utf-8")
    dest = tmp_path / "batch"
    assert main(["predict", "--batch", str(table), "--engine", "magnet", "--no-plot", "--out", str(dest)]) == 2
    assert "Failures for methanol, broken;" in capsys.readouterr().err  # silane only skips MagNET
    assert calls == [("magnet", {"molecules": ["C", "CO"], "solvent": "cdcl3", "conformers": 10,
                                 "temperature_k": 298.15, "executable": None,
                                 "timeout_s": prediction.WORKER_STARTUP_S + 2 * 10 * 180})]
    summary = {c["name"]: c for c in json.loads((dest / "batch.json").read_text())["candidates"]}
    assert summary["methane"]["engines"] == {"magnet": "complete"}
    assert summary["methanol"]["engines"] == {"magnet": "failed"}
    assert summary["silane"]["engines"] == {"magnet": "skipped"}
    assert summary["broken"]["error"] and not (dest / "broken").exists()
    assert (dest / "methane" / "magnet" / "prediction.json").is_file() and not (dest / "_workers").exists()
    assert json.loads((dest / "methanol" / "run.json").read_text())["engines"]["magnet"]["error"] == "no geometry"

    for bad_rows in ("name,smiles\nSampleA,C\nsamplea,CO\n", "name,smiles\nbatch.json,C\n",
                     "name,smiles\nCON,C\n", "name,smiles\ntrailing.,C\n"):
        bad_csv = tmp_path / "bad.csv"
        bad_csv.write_text(bad_rows, encoding="utf-8")
        assert main(["predict", "--batch", str(bad_csv), "--no-plot", "--out", str(tmp_path / "bad_out")]) == 2

    assert main(["predict", "--batch", str(table), "--layout", str(tmp_path / "x.mol"),
                 "--out", str(tmp_path / "layout_batch")]) == 2

    # Per-candidate output write failure is isolated and recorded in both run.json and batch.json.
    real_write_csv = prediction._write_csv

    def flaky_csv(path, rows):
        if path.parent.name == "methane":
            raise OSError("disk quota")
        real_write_csv(path, rows)

    monkeypatch.setattr(prediction, "_write_csv", flaky_csv)
    out_err_csv = tmp_path / "out_err.csv"
    out_err_csv.write_text("name,smiles\nmethane,C\nethane,CC\nempty,\n", encoding="utf-8")
    dest2 = tmp_path / "batch_out_err"
    assert main(["predict", "--batch", str(out_err_csv), "--engine", "csp5", "--no-plot", "--out", str(dest2)]) == 2
    batch_candidates = {c["name"]: c for c in json.loads((dest2 / "batch.json").read_text())["candidates"]}
    assert batch_candidates["methane"]["error"] == "disk quota"
    assert batch_candidates["ethane"]["error"] is None and (dest2 / "ethane" / "shifts.csv").is_file()
    assert batch_candidates["empty"]["input"] is None and batch_candidates["empty"]["error"]


def test_symmetry_aware_conformer_deduplication():
    from pathlib import Path
    import subprocess
    import numpy as np
    from rdkit.Chem import AllChem, rdMolTransforms
    from nmrtoolkit import _conformer_utils as _conformers

    def embed_one(smiles, seed=42):
        mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
        assert AllChem.EmbedMolecule(mol, randomSeed=seed) == 0
        if AllChem.MMFFHasAllMoleculeParams(mol):
            AllChem.MMFFOptimizeMolecule(mol, maxIters=2000)
        else:
            AllChem.UFFOptimizeMolecule(mol, maxIters=2000)
        return mol

    def add_xyz(mol, xyz):
        conf = Chem.Conformer(mol.GetNumAtoms())
        for idx, pos in enumerate(xyz):
            conf.SetAtomPosition(idx, (float(pos[0]), float(pos[1]), float(pos[2])))
        return mol.AddConformer(conf, assignId=True)

    # Proper rotation + translation gives 0 RMSD; mirror reflection stays > 0.20 A; energy gate is respected.
    rng = np.random.default_rng(0)
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    rotation *= np.sign(np.linalg.det(rotation))
    chiral = embed_one("CC[C@H](O)C")
    xyz = chiral.GetConformer(0).GetPositions()
    cid_rot = add_xyz(chiral, xyz @ rotation.T + 3.0)
    mirror = xyz * [-1, 1, 1]
    cid_mir = add_xyz(chiral, mirror)
    stripped_chiral, _ = _conformers.strip_carbon_hs(chiral)
    assert _conformers.symmetry_rmsd(stripped_chiral, 0, cid_rot) == pytest.approx(0.0, abs=1e-7)
    assert _conformers.symmetry_rmsd(stripped_chiral, 0, cid_mir) > 0.20
    assert _conformers.deduplicate_positions(
        chiral, [(0.05, xyz + 0.01), (0.0, xyz), (0.0, mirror), (0.15, xyz @ rotation.T)]
    ) == [1, 2, 3]
    assert _conformers.deduplicate_conformers(chiral, (x for x in ())) == []
    assert _conformers.deduplicate_conformers(chiral, np.array([[0.0, 0]])) == [(0.0, 0)]
    assert _conformers.deduplicate_positions(chiral, (x for x in ())) == []
    for bad_xyz in (xyz[:-1], xyz[:, :2], np.c_[xyz, xyz[:, :1]]):
        with pytest.raises(ValueError, match="coordinates"):
            _conformers.deduplicate_positions(chiral, [(0.0, bad_xyz)])

    # Isotopic -CHD- and mapped CH2 retain H identity so mirror reflections do not collapse to planar F-C-Cl.
    chd = embed_one("F[C@H]([2H])Cl")
    chd_xyz = chd.GetConformer(0).GetPositions()
    assert _conformers.deduplicate_positions(chd, [(0.0, chd_xyz), (0.0, chd_xyz * [-1, 1, 1])]) == [0, 1]
    parser = Chem.SmilesParserParams()
    parser.removeHs = False
    mapped_ch2 = Chem.MolFromSmiles("FC([H:1])([H:2])Cl", parser)
    assert AllChem.EmbedMolecule(mapped_ch2, randomSeed=42) == 0
    m_xyz = mapped_ch2.GetConformer(0).GetPositions()
    assert _conformers.deduplicate_positions(mapped_ch2, [(0.0, m_xyz), (0.0, m_xyz * [-1, 1, 1])]) == [0, 1]

    # Conjugated carboxylate O swap on meta-fluorobenzoate (asymmetric ring) collapses without mutating coords.
    benzoate = embed_one("O=C([O-])c1cccc(F)c1")
    b_xyz = benzoate.GetConformer(0).GetPositions()
    perm = list(range(benzoate.GetNumAtoms()))
    oxygens = [a.GetIdx() for a in benzoate.GetAtoms() if a.GetAtomicNum() == 8]
    perm[oxygens[0]], perm[oxygens[1]] = perm[oxygens[1]], perm[oxygens[0]]
    cid_perm = add_xyz(benzoate, b_xyz[perm] @ rotation.T - 1.5)
    stripped_benz, _ = _conformers.strip_carbon_hs(benzoate)
    stripped_before = stripped_benz.GetConformer(cid_perm).GetPositions().copy()
    assert _conformers.symmetry_rmsd(stripped_benz, cid_perm, 0) == pytest.approx(0.0, abs=1e-6)
    assert np.array_equal(stripped_benz.GetConformer(cid_perm).GetPositions(), stripped_before)
    assert _conformers.deduplicate_conformers(benzoate, [(0.04, cid_perm), (0.0, 0)]) == [(0.0, 0)]

    # Multi-rotor symmetric siloxane ((TBS)2O, 10 CH3 groups) avoids explicit-CH3 blowup and merges t-Bu permutations.
    tbs2o = embed_one("CC(C)(C)[Si](C)(C)O[Si](C)(C)C(C)(C)C")
    stripped_tbs, keep_tbs = _conformers.strip_carbon_hs(tbs2o)
    assert len(keep_tbs) == 15 and stripped_tbs.GetNumAtoms() == 15
    t_xyz = tbs2o.GetConformer(0).GetPositions()
    t_perm = list(range(tbs2o.GetNumAtoms()))
    tbu_c = next(a for a in tbs2o.GetAtoms() if a.GetAtomicNum() == 6 and
                 sum(n.GetAtomicNum() == 6 for n in a.GetNeighbors()) == 3)
    me_c = [n.GetIdx() for n in tbu_c.GetNeighbors() if n.GetAtomicNum() == 6]
    t_perm[me_c[0]], t_perm[me_c[1]], t_perm[me_c[2]] = me_c[1], me_c[2], me_c[0]
    assert _conformers.deduplicate_positions(tbs2o, [(0.0, t_xyz), (0.02, t_xyz[t_perm])]) == [0]

    # TMB C3-relabeled copies collapse without shifting two-state Boltzmann weights; 1-atom stripped methane works.
    tmb = embed_one("COc1cc(OC)cc(OC)c1")
    tmb_match = Chem.RemoveAllHs(Chem.Mol(tmb)).GetSubstructMatches(Chem.RemoveAllHs(Chem.Mol(tmb)), uniquify=False)[1]
    tmb_xyz = tmb.GetConformer(0).GetPositions()
    tmb_perm = list(range(tmb.GetNumAtoms()))
    for src, dst in enumerate(tmb_match):
        tmb_perm[src] = dst
    tmb_alt = tmb_xyz.copy()
    tmb_alt[0, 2] += 1.5  # distinct second state
    kept_two = _conformers.deduplicate_positions(tmb, [(0.0, tmb_xyz), (0.4, tmb_alt)])
    kept_with_copies = _conformers.deduplicate_positions(
        tmb, [(0.0, tmb_xyz), (0.01, tmb_xyz[tmb_perm]), (0.02, tmb_xyz @ rotation.T), (0.4, tmb_alt)]
    )
    assert kept_two == [0, 1] and kept_with_copies == [0, 3]
    methane = embed_one("C")
    add_xyz(methane, methane.GetConformer(0).GetPositions() @ rotation.T)
    assert _conformers.deduplicate_conformers(methane, [(0.0, 0), (0.0, 1)]) == [(0.0, 0)]

    # Achiral mirror-image conformers (gauche+ vs gauche- butane) and polar-H rotamers (guaiacol) stay distinct.
    butane = embed_one("CCCC")
    rdMolTransforms.SetDihedralDeg(butane.GetConformer(0), 0, 1, 2, 3, 65.0)
    b_gplus = butane.GetConformer(0).GetPositions().copy()
    cid_gminus = add_xyz(butane, b_gplus * [-1, 1, 1])
    assert len(_conformers.deduplicate_conformers(butane, [(0.0, 0), (0.0, cid_gminus)])) == 2

    guaiacol = embed_one("COc1ccccc1O")
    oh_o = next(a for a in guaiacol.GetAtoms() if a.GetAtomicNum() == 8 and
                any(n.GetAtomicNum() == 1 for n in a.GetNeighbors()))
    oh_h = next(n.GetIdx() for n in oh_o.GetNeighbors() if n.GetAtomicNum() == 1)
    oh_c = next(n for n in oh_o.GetNeighbors() if n.GetAtomicNum() == 6)
    ortho_c = next(n.GetIdx() for n in oh_c.GetNeighbors() if n.GetAtomicNum() == 6)
    rdMolTransforms.SetDihedralDeg(guaiacol.GetConformer(0), ortho_c, oh_c.GetIdx(), oh_o.GetIdx(), oh_h, 0.0)
    g_syn = guaiacol.GetConformer(0).GetPositions().copy()
    rdMolTransforms.SetDihedralDeg(guaiacol.GetConformer(0), ortho_c, oh_c.GetIdx(), oh_o.GetIdx(), oh_h, 180.0)
    g_anti = guaiacol.GetConformer(0).GetPositions().copy()
    assert _conformers.deduplicate_positions(guaiacol, [(0.0, g_syn), (0.02, g_anti)]) == [0, 1]

    # Worker modules load _conformers cleanly under python -I without package context.
    for worker_name in ("predict_csp5.py", "predict_cascade.py", "predict_magnet.py"):
        worker_path = Path(prediction.__file__).with_name(worker_name)
        proc = subprocess.run(
            [sys.executable, "-I", "-c",
             f"import importlib.util; s = importlib.util.spec_from_file_location('w', {str(worker_path)!r}); "
             f"m = importlib.util.module_from_spec(s); s.loader.exec_module(m); assert hasattr(m, '_conformer_utils')"],
            capture_output=True, text=True, check=False,
        )
        assert proc.returncode == 0, proc.stderr


def test_tetrahedral_ch2_canonicalization_prevents_prochiral_index_swaps():
    import numpy as np
    from rdkit.Chem import AllChem, rdDepictor
    from nmrtoolkit import _conformer_utils

    # Styrene oxide: exchanging only the two oxirane CH2 H coordinates (+ proper rotation) canonicalizes back
    # to the identical stereotopic H ordering in both Mol and array paths.
    epoxide = Chem.AddHs(Chem.MolFromSmiles("c1ccc([C@H]2CO2)cc1"))
    assert AllChem.EmbedMolecule(epoxide, randomSeed=42) == 0
    AllChem.MMFFOptimizeMolecule(epoxide, maxIters=2000)
    sites = _conformer_utils.tetrahedral_ch2_sites(epoxide)
    assert len(sites) == 1
    n0, n1, h0, h1 = sites[0]

    rng = np.random.default_rng(7)
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    rotation *= np.sign(np.linalg.det(rotation))

    base_xyz = epoxide.GetConformer(0).GetPositions().copy()
    swapped_xyz = base_xyz.copy()
    swapped_xyz[[h0, h1]] = swapped_xyz[[h1, h0]]
    rotated_swapped_xyz = swapped_xyz @ rotation.T + np.array([1.2, -0.7, 2.4])
    assert (_conformer_utils._signed_det6(base_xyz[n0], base_xyz[n1], base_xyz[h0], base_xyz[h1])
            * _conformer_utils._signed_det6(rotated_swapped_xyz[n0], rotated_swapped_xyz[n1],
                                            rotated_swapped_xyz[h0], rotated_swapped_xyz[h1])) < 0

    canon_a = _conformer_utils.canonicalize_ch2_positions(base_xyz, sites)
    canon_b = _conformer_utils.canonicalize_ch2_positions(rotated_swapped_xyz, sites)
    unrotated_b = (canon_b - np.array([1.2, -0.7, 2.4])) @ rotation
    assert np.allclose(canon_a, unrotated_b, atol=1e-12)
    assert np.array_equal(_conformer_utils.canonicalize_ch2_positions(canon_a, sites), canon_a)

    mol_copy = Chem.Mol(epoxide)
    conf2 = Chem.Conformer(epoxide.GetNumAtoms())
    for idx, pos in enumerate(swapped_xyz):
        conf2.SetAtomPosition(idx, (float(pos[0]), float(pos[1]), float(pos[2])))
    cid2 = mol_copy.AddConformer(conf2, assignId=True)
    _conformer_utils.canonicalize_ch2_mol(mol_copy)
    assert np.allclose(mol_copy.GetConformer(0).GetPositions(), canon_a, atol=1e-12)
    assert np.allclose(mol_copy.GetConformer(cid2).GetPositions(), canon_a, atol=1e-12)

    # Multi-CH2 chiral cage (camphor) embeds mixed H signs across conformers; canonicalization aligns every site.
    camphor = Chem.AddHs(Chem.MolFromSmiles("CC1(C)[C@@H]2CC[C@@]1(C)C(=O)C2"))
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    AllChem.EmbedMultipleConfs(camphor, numConfs=10, params=params)
    camphor_sites = _conformer_utils.tetrahedral_ch2_sites(camphor)
    assert len(camphor_sites) == 3
    assert any(
        {
            _conformer_utils._signed_det6(*(camphor.GetConformer(cid).GetPositions()[k] for k in site)) > 0
            for cid in range(camphor.GetNumConformers())
        } == {True, False}
        for site in camphor_sites
    )
    _conformer_utils.canonicalize_ch2_mol(camphor, camphor_sites)
    for cid in range(camphor.GetNumConformers()):
        pos = camphor.GetConformer(cid).GetPositions()
        for n0, n1, h0, h1 in camphor_sites:
            assert _conformer_utils._signed_det6(pos[n0], pos[n1], pos[h0], pos[h1]) > 1.0

    # Trigonal =CH2, isotopic -CHD-, and atom-mapped CH2 are excluded; 2D zero-volume and bad shapes are handled.
    styrene = Chem.AddHs(Chem.MolFromSmiles("C=Cc1ccccc1"))
    assert _conformer_utils.tetrahedral_ch2_sites(styrene) == []
    chd = Chem.AddHs(Chem.MolFromSmiles("F[C@H]([2H])Cl"))
    assert AllChem.EmbedMolecule(chd, randomSeed=42) == 0
    Chem.AssignStereochemistryFrom3D(chd)
    chd_tag = chd.GetAtomWithIdx(1).GetChiralTag()
    assert _conformer_utils.tetrahedral_ch2_sites(chd) == []
    assert _conformer_utils.tetrahedral_ch2_sites(Chem.AddHs(Chem.MolFromSmiles("FC([2H])Cl"))) == []
    _conformer_utils.canonicalize_ch2_mol(chd)
    Chem.AssignStereochemistryFrom3D(chd)
    assert chd.GetAtomWithIdx(1).GetChiralTag() == chd_tag
    parser = Chem.SmilesParserParams()
    parser.removeHs = False
    mapped = Chem.MolFromSmiles("FC([H:1])([H:2])Cl", parser)
    assert _conformer_utils.tetrahedral_ch2_sites(mapped) == []
    with pytest.raises(ValueError, match="coordinates"):
        _conformer_utils.canonicalize_ch2_positions(base_xyz[:, :2], sites)
    flat = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    rdDepictor.Compute2DCoords(flat)
    flat_before = flat.GetConformer(0).GetPositions().copy()
    _conformer_utils.canonicalize_ch2_mol(flat)
    assert np.array_equal(flat.GetConformer(0).GetPositions(), flat_before)


def test_structure_file_and_engine_failure_recording(tmp_path, monkeypatch, capsys):
    source = tmp_path / "carbon.mol"
    Chem.MolToMolFile(Chem.MolFromSmiles("C"), str(source))

    def fail_worker(engine, script, request, workdir, executable=None, timeout_s=None):
        raise RuntimeError("engine unavailable")

    monkeypatch.setattr(prediction, "run_worker", fail_worker)
    dest = tmp_path / "run"
    assert main(["predict", "--structure", str(source), "--engine", "csp5", "--out", str(dest)]) == 2
    assert "engine unavailable" in capsys.readouterr().err
    engines = json.loads((dest / "run.json").read_text())["engines"]
    assert engines["csp5"]["status"] == "failed"


def test_default_conformers_and_temperature_reach_each_engine(tmp_path, monkeypatch):
    calls = fake_worker(monkeypatch, lambda engine, s, req: {"shifts": [{"nucleus": "13C", "atom_index": 0, "shift_ppm": 2.5}]})
    for engine in ("csp5", "cascade", "magnet"):
        dest = tmp_path / f"out_{engine}"
        assert main(["predict", "--smiles", "C", "--engine", engine, "--temperature-k", "310",
                     "--no-plot", "--out", str(dest)]) == 0
        assert (dest / "positions.csv").is_file() and not (dest / "structure_shifts.png").exists()
    assert [(e, r["conformers"], r["temperature_k"]) for e, r in calls] == [
        ("csp5", 10, 310.0), ("cascade", 10, 310.0), ("magnet", 10, 310.0)]

    prediction.run_prediction(smiles="C", engine="csp5", conformers=None, temperature_k=None, plot=False,
                              output=tmp_path / "api_defaults")
    assert (calls[-1][1]["conformers"], calls[-1][1]["temperature_k"]) == (10, 298.15)

    invalid = tmp_path / "invalid"
    assert main(["predict", "--smiles", "C", "--temperature-k", "nan", "--out", str(invalid)]) == 2
    assert main(["predict", "--smiles", "C", "--conformers", "0", "--out", str(invalid)]) == 2
    assert not invalid.exists()


def test_element_mmff_and_solvent_checks(tmp_path, monkeypatch):
    calls = fake_worker(monkeypatch, lambda engine, s, req: {"shifts": [{"nucleus": "13C", "atom_index": 0, "shift_ppm": -4.0}]})
    dest = tmp_path / "si-check"
    assert main(["predict", "--smiles", "C[SiH3]", "--engine", "csp5", "--solvent", "MeOD",
                 "--no-plot", "--out", str(dest)]) == 0
    assert calls[0][1]["solvent"] == "cd3od"
    assert json.loads((dest / "run.json").read_text())["solvent_normalized"] == "cd3od"

    only_ineligible = tmp_path / "only-magnet"
    assert main(["predict", "--smiles", "C[SiH3]", "--engine", "magnet", "--out", str(only_ineligible)]) == 2
    assert not only_ineligible.exists()

    # Missing MMFF94 parameters: rejected for cascade/magnet, allowed for csp5 when UFF covers the structure.
    silanolate = Chem.AddHs(Chem.MolFromSmiles("C[Si](C)(C)[O-]"))
    assert prediction._ineligible_reason("csp5", silanolate, "cdcl3") is None
    sf5 = Chem.AddHs(Chem.MolFromSmiles("CS(F)(F)(F)(F)F"))
    assert "MMFF94" in prediction._ineligible_reason("cascade", sf5, "cdcl3")
    assert "MMFF94" in prediction._ineligible_reason("magnet", sf5, "cdcl3")

    assert prediction._normalize_solvent("THF") == "thf-d8"
    assert prediction._normalize_solvent("H2O/D2O") == "d2o"
    with pytest.raises(ValueError, match="non-empty solvent"):
        prediction._normalize_solvent("   ")
