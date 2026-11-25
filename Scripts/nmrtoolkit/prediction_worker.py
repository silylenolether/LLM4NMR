"""Run one isolated ML interpreter and collect its JSON response."""
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory


def run_worker(engine, script, request, workdir, executable=None):
    root = Path(__file__).resolve().parents[2]
    default = root / "Scripts" / "shift_engines" / "local" / engine / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    python = Path(shutil.which(executable) or executable).expanduser().resolve() if executable else default
    if not python.is_file():
        raise FileNotFoundError(f"{engine} environment missing at {python}. "
                                f"See Docs/nmrtoolkit/SHIFT_PREDICTION.md or pass --{engine}-python.")
    directory = Path(workdir).resolve()
    directory.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(prefix="work-", dir=directory) as scratch:
        process = subprocess.run([str(python), "-I", "-X", "utf8", str(Path(script).resolve()), "--worker"],
                                 cwd=scratch, input=json.dumps(request), capture_output=True,
                                 text=True, encoding="utf-8", errors="replace",
                                 env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "TF_CPP_MIN_LOG_LEVEL": "2",
                                      "TMP": scratch, "TEMP": scratch, "TMPDIR": scratch,
                                      "TORCH_HOME": scratch, "MPLCONFIGDIR": scratch})
    if process.returncode:
        diagnostic = process.stderr.strip() or f"Worker exited with status {process.returncode}"
        (directory / "error.log").write_text(diagnostic + "\n", encoding="utf-8")
        summary = diagnostic.splitlines()[-1].rstrip(".")
        raise RuntimeError(f"{summary}. See {directory / 'error.log'}")
    return json.loads(process.stdout)
