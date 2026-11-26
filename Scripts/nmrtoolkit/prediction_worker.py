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
        parts = [f"Worker exited with status {process.returncode}"]
        if process.stderr.strip():
            parts.append(process.stderr.strip())
        if process.stdout.strip():
            parts.append("stdout:\n" + process.stdout.strip()[-2000:])
        (directory / "error.log").write_text("\n\n".join(parts) + "\n", encoding="utf-8")
        lines = [ln.strip() for ln in process.stderr.splitlines()
                 if ln.strip() and not ln.lstrip().startswith(("@", "Warning:", "UserWarning:", "FutureWarning:"))
                 and "Warning:" not in ln]
        summary = (lines[-1] if lines else parts[0]).rstrip(".")
        if f"status {process.returncode}" not in summary:
            summary = f"{summary} (exit {process.returncode})"
        raise RuntimeError(f"{summary}. See {directory / 'error.log'}")
    try:
        return json.loads(process.stdout)
    except json.JSONDecodeError as exc:
        log = "\n\n".join(p for p in [f"JSONDecodeError: {exc}", process.stderr.strip(),
                                      "stdout:\n" + process.stdout.strip()[-2000:]] if p)
        (directory / "error.log").write_text(log + "\n", encoding="utf-8")
        raise RuntimeError(f"Worker returned invalid JSON ({exc}). See {directory / 'error.log'}") from exc
