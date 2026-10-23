from pathlib import Path
import numpy as np
import pytest
from nmrtoolkit.cli import main
from nmrtoolkit.models import Spectrum2D
from nmrtoolkit.storage import save_spectrum

ROOT = Path(__file__).resolve().parents[2]


def test_raw_hsqc_inspect_explains_unsupported(capsys):
    path = ROOT/"RawSpectra/CL-022-091026-1Col21to23_HSQC-2-1.jdf"
    if not path.exists():
        pytest.skip("Project raw spectrum absent")
    code = main(["inspect", str(path)])
    output = capsys.readouterr()
    assert code == 0 and '"supported": false' in output.out and "HSQC" in output.out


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
