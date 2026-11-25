import csv
import json
from types import SimpleNamespace
import sys

import pytest

from nmrtoolkit import prediction
from nmrtoolkit.cli import main
from nmrtoolkit.prediction_worker import run_worker


Chem = pytest.importorskip("rdkit.Chem")


def batched(predict):
    """Fake adapter: the real ones take a list of SMILES and return one result per entry."""
    return SimpleNamespace(predict=lambda molecules, **kwargs: [predict(s, **kwargs) for s in molecules])


def test_worker_removes_scratch_and_keeps_failure_diagnostic(tmp_path):
    script = tmp_path / "sample_worker.py"
    script.write_text("import json, sys\nfrom pathlib import Path\n"
                      "Path('intermediate.txt').write_text('scratch')\n"
                      "if json.load(sys.stdin)['fail']: sys.exit('engine failed')\nprint('{}')\n")
    out = tmp_path / "engine"
    assert run_worker("test", script, {"fail": False}, out, sys.executable) == {}
    assert list(out.iterdir()) == []
    with pytest.raises(RuntimeError, match="engine failed"):
        run_worker("test", script, {"fail": True}, out, sys.executable)
    assert [p.name for p in out.iterdir()] == ["error.log"]


@pytest.mark.parametrize("smiles,error", [
    ("[CH3]", "closed-shell"),
    ("N[C@H](C)[C@H](F)[C@H](Cl)O |&1:3,5|", "stereoisomer"),
    ("CC(O)C(O)C", "stereocenter"),
    ("C[C@H](O)C(O)C", "stereocenter"),
    ("CC=CC", "alkene geometry"),
])
def test_unsupported_state_fails_before_inference(smiles, error):
    with pytest.raises(ValueError, match=error):
        prediction._structure(smiles, None)


def test_single_unspecified_stereocenter_uses_one_enantiomer():
    canonical, _, _, warnings = prediction._structure("CC(O)CC", None)
    assert "@" in canonical
    assert any("enantiomer" in w for w in warnings)


def test_forward_cli_groups_rotating_methyl_and_preserves_other_h(tmp_path, monkeypatch):
    def predict(smiles, **kwargs):
        molecule = Chem.AddHs(Chem.MolFromSmiles(smiles))
        shifts = [{"atom_index": a.GetIdx(), "nucleus": prediction.NUCLEI[a.GetAtomicNum()],
                   "shift_ppm": a.GetIdx() + 0.25}
                  for a in molecule.GetAtoms() if a.GetAtomicNum() in prediction.NUCLEI]
        return {"shifts": shifts}

    monkeypatch.setattr(prediction, "import_module", lambda *args: batched(predict))
    dest = tmp_path / "result"
    assert main(["predict", "--smiles", "CCO", "--out", str(dest)]) == 0
    with (dest / "positions.csv").open() as stream:
        centers = list(csv.DictReader(stream))
    proton_rows = [p for p in centers if p["nucleus"] == "1H"]
    assert sorted(int(p["atom_count"]) for p in proton_rows) == [1, 1, 1, 3]
    methyl = next(p for p in proton_rows if p["atom_count"] == "3")
    indices = [int(i) for i in methyl["atom_indices"].split()]
    assert float(methyl["shift_ppm"]) == pytest.approx(sum(indices) / 3 + 0.25)
    assert (dest / "sticks.png").read_bytes().startswith(b"\x89PNG")
    assert (dest / "structure_shifts.png").read_bytes().startswith(b"\x89PNG")
    saved = Chem.SDMolSupplier(str(dest / "structure.sdf"), removeHs=False)[0]
    assert saved.GetNumAtoms() == 9
    assert all(saved.GetAtomWithIdx(i).GetAtomicNum() == 1 for i in indices)
    assert main(["predict", "--smiles", "CCO", "--out", str(dest)]) == 2


def test_correlation_tables_and_uncertainty_columns(tmp_path, monkeypatch):
    def predict(smiles, **kwargs):  # ethanol: C0 methyl, C1 CH2, O2; H3-5 on C0, H6-7 on C1, H8 on O
        molecule = Chem.AddHs(Chem.MolFromSmiles(smiles))
        return {"shifts": [{"atom_index": a.GetIdx(), "nucleus": prediction.NUCLEI[a.GetAtomicNum()],
                            "shift_ppm": float(a.GetIdx()), "uncertainty_ppm": 0.1 * (a.GetIdx() + 1),
                            "confidence": "low" if a.GetIdx() == 4 else "high"}
                           for a in molecule.GetAtoms() if a.GetAtomicNum() in prediction.NUCLEI]}

    monkeypatch.setattr(prediction, "import_module", lambda *args: batched(predict))
    dest = tmp_path / "corr"
    assert main(["predict", "--smiles", "CCO", "--correlations", "--no-plot", "--out", str(dest)]) == 0
    read = lambda name: list(csv.DictReader((dest / name).open()))
    methyl = next(p for p in read("positions.csv") if p["atom_indices"] == "3 4 5")
    assert float(methyl["uncertainty_ppm"]) == pytest.approx(0.6) and methyl["confidence"] == "low"
    hsqc = read("hsqc.csv")
    assert [(r["c_atom"], r["c_type"], r["h_atoms"]) for r in hsqc] == [("0", "CH3", "3 4 5"), ("1", "CH2", "6"),
                                                                       ("1", "CH2", "7")]
    assert float(hsqc[0]["shift_h_ppm"]) == pytest.approx(4.0) and float(hsqc[1]["uncertainty_c_ppm"]) == pytest.approx(0.2)
    hmbc = {(r["h_atoms"], r["c_atom"], r["bonds"]) for r in read("hmbc.csv")}
    assert hmbc == {("3 4 5", "1", "2"), ("6", "0", "2"), ("7", "0", "2"), ("8", "1", "2"), ("8", "0", "3")}


def test_batch_loads_each_engine_once_and_isolates_bad_candidates(tmp_path, monkeypatch, capsys):
    calls = []

    def load_engine(name, package):
        def predict(molecules, **kwargs):
            calls.append((name, list(molecules)))
            return [{"error": "no geometry"} if s == "CO" else
                    {"shifts": [{"nucleus": "13C", "atom_index": 0, "shift_ppm": 50.0}]} for s in molecules]
        return SimpleNamespace(predict=predict)

    monkeypatch.setattr(prediction, "import_module", load_engine)
    table = tmp_path / "candidates.csv"
    table.write_text("name,smiles\nmethane,C\nmethanol,CO\nsilane,C[SiH3]\nbroken,C1CC\n", encoding="utf-8")
    dest = tmp_path / "batch"
    assert main(["predict", "--batch", str(table), "--engines", "csp5", "magnet", "--no-plot", "--out", str(dest)]) == 2
    assert "Failures for methanol, broken;" in capsys.readouterr().err  # silane only skips MagNET
    assert sorted(calls) == [(".predict_csp5", ["C", "CO", "C[SiH3]"]), (".predict_magnet", ["C", "CO"])]
    summary = {c["name"]: c for c in json.loads((dest / "batch.json").read_text())["candidates"]}
    assert summary["methane"]["engines"] == {"csp5": "complete", "magnet": "complete"}
    assert summary["methanol"]["engines"] == {"csp5": "failed", "magnet": "failed"}
    assert summary["silane"]["engines"] == {"magnet": "skipped", "csp5": "complete"}
    assert summary["broken"]["error"] and not (dest / "broken").exists()
    assert (dest / "methane" / "csp5" / "prediction.json").is_file() and not (dest / "_workers").exists()
    assert json.loads((dest / "methanol" / "run.json").read_text())["engines"]["csp5"]["error"] == "no geometry"


def test_magnet_conformer_repeats_use_proper_superposition():
    import numpy as np
    from nmrtoolkit.predict_magnet import _distinct, _rmsd

    rng = np.random.default_rng(0)
    xyz = rng.normal(size=(12, 3))
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    rotation *= np.sign(np.linalg.det(rotation))
    assert _rmsd(xyz, xyz @ rotation.T + 3.0) == pytest.approx(0.0, abs=1e-9)
    mirror = xyz * [-1, 1, 1]
    assert _rmsd(xyz, mirror) > 0.2  # an enantiomeric arrangement is a different conformer
    keys = list(range(12))
    assert _distinct([(0.05, xyz + 0.01), (0.0, xyz), (0.0, mirror)], keys) == [1, 2]


def test_structure_file_and_partial_engine_failure(tmp_path, monkeypatch, capsys):
    source = tmp_path / "carbon.mol"
    Chem.MolToMolFile(Chem.MolFromSmiles("C"), str(source))
    def load_engine(name, package):
        def predict(smiles, **kwargs):
            if name.endswith("csp5"):
                raise RuntimeError("engine unavailable")
            return {"shifts": [{"nucleus": "13C", "atom_index": 0, "shift_ppm": -2.5}]}
        return batched(predict)

    monkeypatch.setattr(prediction, "import_module", load_engine)
    dest = tmp_path / "run"
    assert main(["predict", "--structure", str(source), "--engines", "csp5", "cascade", "--out", str(dest)]) == 2
    assert "engine unavailable" in capsys.readouterr().err
    engines = json.loads((dest / "run.json").read_text())["engines"]
    assert engines["csp5"]["status"] == "failed"
    assert engines["cascade"]["status"] == "complete"
    assert (dest / "cascade" / "prediction.json").is_file()


def test_temperature_reaches_every_ensemble_engine(tmp_path, monkeypatch):
    calls = {}

    def load_engine(name, package):
        def predict(smiles, **kwargs):
            calls[name] = kwargs
            return {"shifts": [{"nucleus": "13C", "atom_index": 0, "shift_ppm": 2.5}]}
        return batched(predict)

    monkeypatch.setattr(prediction, "import_module", load_engine)
    dest = tmp_path / "machine-readable"
    assert main(["predict", "--smiles", "C", "--engines", "cascade", "magnet", "--temperature-k", "310",
                 "--no-plot", "--out", str(dest)]) == 0
    assert calls[".predict_cascade"]["temperature_k"] == 310
    assert calls[".predict_cascade"]["conformers"] == 5
    assert calls[".predict_magnet"]["temperature_k"] == 310
    assert (dest / "positions.csv").is_file() and not (dest / "sticks.png").exists()
    invalid = tmp_path / "invalid"
    assert main(["predict", "--smiles", "C", "--temperature-k", "nan", "--out", str(invalid)]) == 2
    assert not invalid.exists()


def test_element_and_solvent_checks_skip_ineligible_engines_and_normalize_aliases(tmp_path, monkeypatch, capsys):
    calls = {}

    def load_engine(name, package):
        def predict(smiles, **kwargs):
            calls[name] = kwargs
            return {"shifts": [{"nucleus": "13C", "atom_index": 0, "shift_ppm": -4.0}]}
        return batched(predict)

    monkeypatch.setattr(prediction, "import_module", load_engine)
    dest = tmp_path / "si-check"
    assert main(["predict", "--smiles", "C[SiH3]", "--engines", "csp5", "magnet", "--solvent", "MeOD",
                 "--no-plot", "--out", str(dest)]) == 0
    assert "magnet skipped" in capsys.readouterr().err
    assert calls[".predict_csp5"]["solvent"] == "cd3od"
    assert ".predict_magnet" not in calls
    manifest = json.loads((dest / "run.json").read_text())
    assert manifest["solvent_normalized"] == "cd3od"
    assert manifest["engines"]["magnet"]["status"] == "skipped"
    assert "Si" in manifest["engines"]["magnet"]["reason"]
    assert manifest["engines"]["csp5"]["status"] == "complete"

    only_ineligible = tmp_path / "only-magnet"
    assert main(["predict", "--smiles", "C[SiH3]", "--engines", "magnet", "--out", str(only_ineligible)]) == 2
    assert not only_ineligible.exists()
    assert prediction._normalize_solvent("THF") == "thf-d8"
    assert prediction._normalize_solvent("H2O/D2O") == "d2o"
