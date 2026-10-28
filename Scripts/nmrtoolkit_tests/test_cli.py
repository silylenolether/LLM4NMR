from pathlib import Path
import json
import numpy as np
import pytest
from nmrtoolkit.cli import main, run_processing
from nmrtoolkit.models import Spectrum2D
from nmrtoolkit.storage import save_spectrum

ROOT = Path(__file__).resolve().parents[2]


def test_raw_hsqc_inspect_reports_validated_mode(capsys):
    path = ROOT/"RawSpectra/CL-022-091026-1Col21to23_HSQC-2-1.jdf"
    if not path.exists():
        pytest.skip("Project raw spectrum absent")
    code = main(["inspect", str(path)])
    output = capsys.readouterr()
    assert code == 0 and '"mode": "hsqc_nus"' in output.out and '"supported": true' in output.out


def test_malformed_jdf_has_concise_error(tmp_path, capsys):
    path = tmp_path / "truncated.jdf"
    path.write_bytes(b"JEOL.NMR")
    assert main(["inspect", str(path)]) == 2
    output = capsys.readouterr()
    assert "nmr:" in output.err and "Traceback" not in output.err


def test_2d_plot_command_and_overwrite_refusal(tmp_path, capsys):
    import matplotlib
    matplotlib.use("Agg")
    x = np.linspace(1, 3, 50)
    xx, yy = np.meshgrid(x, x)
    z = np.exp(-((xx-2)**2+(yy-2)**2)/.02)
    s = Spectrum2D(x,x,{"map":z},500,500,metadata={"display":{"contour_fraction":.001}})
    path = tmp_path / "map.npz"
    save_spectrum(path,s)
    output = tmp_path / "map.png"
    args = ["plot",str(path),"--region","1.5","2.5","--out",str(output)]
    assert main(args) == 0 and output.stat().st_size > 1000
    original = output.read_bytes()
    assert main(args) == 2
    assert output.read_bytes() == original


@pytest.mark.parametrize("mode", ["hsqc", "hmbc"])
def test_heteronuclear_process_dispatch_and_run_exports(tmp_path, monkeypatch, mode):
    from nmrtoolkit import heteronuclear, reading
    calls = []
    def inspect(path):
        calls.append(("inspect",))
        return {"supported": True}
    def process(path, settings):
        calls.append((mode, settings))
        return Spectrum2D([1, 2], [20, 40], {"schedule_fft": np.ones((2, 2))},
                          500, 125, "1H", "13C"), {"schedule_indices": np.array([0, 1])}
    monkeypatch.setattr(reading, "inspect_jdf", inspect)
    monkeypatch.setattr(heteronuclear, "process_" + mode, process)
    recipe = tmp_path / "recipe.json"
    recipe.write_text(json.dumps({"source": "input.jdf", "mode": mode, "processing": {"direct_skip": 20}}))
    folder = run_processing(recipe, tmp_path / "run")
    assert calls == [("inspect",), (mode, {"direct_skip": 20})]
    for name in ("spectrum.npz", "processing.json", "intermediates.npz", "overview.png", "completed.json"):
        assert (folder / name).is_file()
    assert json.loads((folder / "completed.json").read_text())["mode"] == mode
    with pytest.raises(FileExistsError):
        run_processing(recipe, folder)


@pytest.mark.parametrize("recipe,message", [
    ({"source": "input.jdf", "mode": "1d", "processing": {}, "smaple": {}}, "Unknown recipe"),
    ({"source": "input.jdf", "mode": "1d", "processing": {}, "plot_options": {"contour": .1}}, "Unknown plot_options"),
    ({"source": "input.jdf", "processing": {}}, "Missing recipe"),
])
def test_process_rejects_recipe_key_errors_before_creating_a_run(tmp_path, recipe, message):
    path = tmp_path / "recipe.json"
    path.write_text(json.dumps(recipe))
    with pytest.raises(ValueError, match=message):
        run_processing(path, tmp_path / "run")
    assert not (tmp_path / "run").exists()


def test_measure_requires_the_block_of_a_processing_recipe(tmp_path):
    from nmrtoolkit.cli import run_measurement
    from nmrtoolkit.models import Spectrum1D
    x = np.linspace(0, 3, 301)
    source = tmp_path / "spectrum.npz"
    save_spectrum(source, Spectrum1D(x, np.exp(-((x - 1.5) / .05)**2), 500))
    recipe = tmp_path / "recipe.json"
    recipe.write_text(json.dumps({"source": "input.jdf", "mode": "1d", "processing": {}}))
    with pytest.raises(ValueError, match=r"Missing recipe settings: \['measurements'\]"):
        run_measurement(source, recipe, tmp_path / "measured")
    standalone = tmp_path / "integrals.json"
    standalone.write_text(json.dumps({"integrals": [
        {"label": "peak", "region": [1.3, 1.7], "baseline_regions": [[.5, .8], [2.2, 2.5]]}]}))
    folder = run_measurement(source, standalone, tmp_path / "measured")
    result = json.loads((folder / "measurements.json").read_text())
    assert result["integrals"][0]["net_area"] == pytest.approx(.05 * np.sqrt(np.pi), rel=1e-3)


def test_correlate_exports_regions_profiles_and_refuses_overwrite(tmp_path):
    x, y = np.linspace(1, 3, 5), np.linspace(10, 90, 5)
    z = np.zeros((5, 5)); z[2, 2] = 7
    source = tmp_path / "map.npz"
    save_spectrum(source, Spectrum2D(x, y, {"sensitive": z}, 500, 125, "1H", "13C"))
    recipe = tmp_path / "recipe.json"
    recipe.write_text(json.dumps({"correlations": {
        "regions": [{"label": "control", "proton_region": [1.5, 2.5], "carbon_region": [30, 70]}],
        "profiles": [{"label": "carbon strip", "region": [1.5, 2.5], "along": "carbon"}]}}))
    folder = tmp_path / "correlations"
    args = ["correlate", str(source), "--recipe", str(recipe), "--out", str(folder)]
    assert main(args) == 0
    result = json.loads((folder / "correlations.json").read_text())
    peak = result["regions"][0]["maps"]["sensitive"]
    assert (peak["proton_ppm"], peak["carbon_ppm"], peak["intensity"]) == (2, 50, 7)
    assert result["profiles"][0]["values"] == [0, 0, 7, 0, 0]
    assert (folder / "maxima.csv").is_file() and (folder / "profile_01.csv").is_file()
    original = (folder / "correlations.json").read_bytes()
    assert main(args) == 2
    assert (folder / "correlations.json").read_bytes() == original


@pytest.mark.parametrize("region_args,expected", [
    (["--region", "1.5", "2.5", "--yregion", "40", "100"], ((2.5, 1.5), (100, 40))),
    (["--region", "1.5", "2.5"], ((2.5, 1.5), (150, 10))),
    (["--yregion", "40", "100"], ((3, 1), (100, 40))),
])
def test_heteronuclear_plot_has_independent_carbon_limits(tmp_path, monkeypatch, region_args, expected):
    from nmrtoolkit import cli
    x, y = np.linspace(1, 3, 40), np.linspace(10, 150, 50)
    xx, yy = np.meshgrid(x, y)
    z = np.exp(-((xx-2)**2/.02 + (yy-70)**2/30))
    source = tmp_path / "hsqc.npz"
    save_spectrum(source, Spectrum2D(x, y, {"sensitive": z}, 500, 125, "1H", "13C"))
    limits = []
    save = cli._savefig
    def capture(fig, path):
        limits.append((fig.axes[0].get_xlim(), fig.axes[0].get_ylim()))
        save(fig, path)
    monkeypatch.setattr(cli, "_savefig", capture)
    assert main(["plot", str(source), *region_args,
                 "--out", str(tmp_path / "plot.png")]) == 0
    assert limits == [expected]
