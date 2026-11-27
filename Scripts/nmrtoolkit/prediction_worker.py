"""Run one isolated ML interpreter and collect its JSON response."""
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic


def _text(output):
    # TimeoutExpired carries bytes even when the process was opened in text mode.
    return output.decode("utf-8", "replace") if isinstance(output, bytes) else (output or "")


def _interpreter(engine, executable):
    """The engine's default environment, an explicit path, or a bare command name looked up on PATH."""
    if not executable:
        root = Path(__file__).resolve().parents[2]
        return root / "Scripts" / "shift_engines" / "local" / engine / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    text = str(executable)
    bare = not isinstance(executable, Path) and os.path.basename(text) == text
    return Path((shutil.which(text) if bare else None) or text).expanduser().resolve()


def run_worker(engine, script, request, workdir, executable=None, timeout_s=None):
    """Run one engine worker; `timeout_s` is a wall-clock deadline after which the worker is killed."""
    python = _interpreter(engine, executable)
    if not python.is_file():
        raise FileNotFoundError(f"{engine} environment missing at {python}. "
                                "See Docs/nmrtoolkit/SHIFT_PREDICTION.md or pass --engine-python.")
    directory = Path(workdir).resolve()
    directory.mkdir(exist_ok=True, parents=True)
    start = monotonic()
    with TemporaryDirectory(prefix="work-", dir=directory) as scratch:
        # The request goes in as a file: on Windows, subprocess writes piped input before it starts timing,
        # so a large request to a worker that stalls before reading would block past the deadline.
        request_file = Path(scratch) / "request.json"
        request_file.write_text(json.dumps(request), encoding="utf-8")
        try:
            with request_file.open("rb") as stdin:
                process = subprocess.run([str(python), "-I", "-X", "utf8", str(Path(script).resolve()), "--worker"],
                                         cwd=scratch, stdin=stdin, capture_output=True,
                                         text=True, encoding="utf-8", errors="replace", timeout=timeout_s,
                                         env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "TF_CPP_MIN_LOG_LEVEL": "2",
                                              "TMP": scratch, "TEMP": scratch, "TMPDIR": scratch,
                                              "TORCH_HOME": scratch, "MPLCONFIGDIR": scratch})
        except subprocess.TimeoutExpired as exc:
            workload = f"{len(request.get('molecules', []))} structure(s) x {request.get('conformers')} conformer(s)"
            parts = [f"Timeout reported after {monotonic() - start:.0f} s: deadline {timeout_s:g} s for {workload}; "
                     "the worker process was killed.",
                     _text(exc.stderr).strip(), "stdout:\n" + _text(exc.stdout).strip()[-2000:]]
            (directory / "error.log").write_text("\n\n".join(p for p in parts if p.strip()) + "\n", encoding="utf-8")
            raise RuntimeError(f"{engine} worker exceeded its {timeout_s:g} s deadline for {workload}. "
                               f"See {directory / 'error.log'}") from None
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
