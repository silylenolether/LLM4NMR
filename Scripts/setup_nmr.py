"""Cross-platform setup for the project .venv (64-bit Python 3.12)."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
VENV = ROOT / ".venv"
CHECK_PY312 = "import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) and sys.maxsize > 2**32 else 1)"


def _venv_python(venv_dir):
    return venv_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _is_py312_64(executable):
    return subprocess.run([str(executable), "-c", CHECK_PY312], check=False).returncode == 0


def _ensure_venv(venv_dir, requested_python, uv):
    python = _venv_python(venv_dir)
    if not venv_dir.exists():
        if uv:
            target = requested_python or "3.12"
            subprocess.run([uv, "venv", "--seed", "--python", target, str(venv_dir)], check=True)
        else:
            base = requested_python or sys.executable
            if not _is_py312_64(base):
                raise SystemExit("Supply a 64-bit Python 3.12 via --python, or install uv on PATH.")
            subprocess.run([base, "-m", "venv", str(venv_dir)], check=True)
    if not python.is_file():
        raise SystemExit(f"Existing {venv_dir} has no Python executable for this OS. Move it aside and rerun.")
    if not _is_py312_64(python):
        raise SystemExit(f"Existing {venv_dir} is not 64-bit Python 3.12. Move it aside and rerun.")
    return python


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", help="Path to a 64-bit Python 3.12 executable (optional when uv is on PATH).")
    parser.add_argument("--reports", action="store_true", help="Also install optional RDKit reporting dependencies.")
    args = parser.parse_args(argv)

    uv = shutil.which("uv")
    python = _ensure_venv(VENV, args.python, uv)
    lockfile = ROOT / "requirements-lock.txt"
    target = f"{ROOT}[reports]" if args.reports else str(ROOT)

    env = dict(os.environ)
    if os.name == "nt":
        # Setuptools interprets braces in some Windows temp paths as format fields.
        env["TMPDIR"] = str(VENV)

    if uv:
        subprocess.run([uv, "pip", "install", "--python", str(python), "-r", str(lockfile)], check=True, env=env)
        subprocess.run([uv, "pip", "install", "--python", str(python), "-e", target], check=True, env=env)
        subprocess.run([uv, "pip", "check", "--python", str(python)], check=True, env=env)
    else:
        subprocess.run([str(python), "-m", "pip", "install", "-r", str(lockfile)], check=True, env=env)
        subprocess.run([str(python), "-m", "pip", "install", "-e", target], check=True, env=env)
        subprocess.run([str(python), "-m", "pip", "check"], check=True, env=env)

    rel = os.path.relpath(python, ROOT)
    print(f"Ready. Use {rel} -m nmrtoolkit --help from the project root.")


if __name__ == "__main__":
    main()
