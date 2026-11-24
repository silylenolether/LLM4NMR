import csv
import json
from types import SimpleNamespace
import sys

import pytest

from nmrtoolkit import prediction
from nmrtoolkit.cli import main
from nmrtoolkit.prediction_worker import run_worker


Chem = pytest.importorskip("rdkit.Chem")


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


@pytest.mark.parametrize("smiles,error", [("[CH3]", "closed-shell"), ("N[C@H](C)[C@H](F)[C@H](Cl)O |&1:3,5|", "stereoisomer")])
def test_unsupported_state_fails_before_inference(smiles, error):
    with pytest.raises(ValueError, match=error):
        prediction._structure(smiles, None)


def test_forward_cli_groups_rotating_methyl_and_preserves_other_h(tmp_path, monkeypatch):
    def predict(smiles, **kwargs):
        molecule = Chem.AddHs(Chem.MolFromSmiles(smiles))
        shifts = [{"atom_index": a.GetIdx(), "nucleus": prediction.NUCLEI[a.GetAtomicNum()],
                   "shift_ppm": a.GetIdx() + 0.25}
                  for a in molecule.GetAtoms() if a.GetAtomicNum() in prediction.NUCLEI]
        return {"shifts": shifts}

    monkeypatch.setattr(prediction, "import_module", lambda *args: SimpleNamespace(predict=predict))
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
    saved = Chem.SDMolSupplier(str(dest / "structure.sdf"), removeHs=False)[0]
    assert saved.GetNumAtoms() == 9
    assert all(saved.GetAtomWithIdx(i).GetAtomicNum() == 1 for i in indices)
    assert main(["predict", "--smiles", "CCO", "--out", str(dest)]) == 2


def test_structure_file_and_partial_engine_failure(tmp_path, monkeypatch, capsys):
    source = tmp_path / "carbon.mol"
    Chem.MolToMolFile(Chem.MolFromSmiles("C"), str(source))
    def load_engine(name, package):
        def predict(smiles, **kwargs):
            if name.endswith("csp5"):
                raise RuntimeError("engine unavailable")
            return {"shifts": [{"nucleus": "13C", "atom_index": 0, "shift_ppm": -2.5}]}
        return SimpleNamespace(predict=predict)

    monkeypatch.setattr(prediction, "import_module", load_engine)
    dest = tmp_path / "run"
    assert main(["predict", "--structure", str(source), "--engines", "csp5", "cascade", "--out", str(dest)]) == 2
    assert "engine unavailable" in capsys.readouterr().err
    engines = json.loads((dest / "run.json").read_text())["engines"]
    assert engines["csp5"]["status"] == "failed"
    assert engines["cascade"]["status"] == "complete"
    assert (dest / "cascade" / "prediction.json").is_file()


def test_temperature_applies_only_to_ensemble_engines(tmp_path, monkeypatch):
    calls = {}

    def load_engine(name, package):
        def predict(smiles, **kwargs):
            calls[name] = kwargs
            return {"shifts": [{"nucleus": "13C", "atom_index": 0, "shift_ppm": 2.5}]}
        return SimpleNamespace(predict=predict)

    monkeypatch.setattr(prediction, "import_module", load_engine)
    dest = tmp_path / "machine-readable"
    assert main(["predict", "--smiles", "C", "--engines", "cascade", "fullsspruce", "--temperature-k", "310",
                 "--no-plot", "--out", str(dest)]) == 0
    assert calls[".predict_cascade"]["temperature_k"] == 310
    assert "temperature_k" not in calls[".predict_fullsspruce"]
    manifest = json.loads((dest / "run.json").read_text())
    assert manifest["engines"]["fullsspruce"]["warnings"]
    assert (dest / "positions.csv").is_file() and not (dest / "sticks.png").exists()
    invalid = tmp_path / "invalid"
    assert main(["predict", "--smiles", "C", "--temperature-k", "nan", "--out", str(invalid)]) == 2
    assert not invalid.exists()
