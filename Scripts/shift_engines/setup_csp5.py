"""Set up the isolated, CPU-only CSP5 prediction environment for this checkout."""

import hashlib
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tarfile
from urllib.request import urlopen


LOCAL = Path(__file__).resolve().parent / "local"
ENV = LOCAL / "csp5"
CACHE = LOCAL / "cache" / "csp5"
UV_CACHE = LOCAL / "cache" / "uv"
VERSION = "0.3.2"
SOURCE_URL = (
    "https://files.pythonhosted.org/packages/0e/88/"
    "fe5da10813ce8e74fa5b3a97d68e39fd5b1de6b6ba10f4f4474d507e4105/csp5-0.3.2.tar.gz"
)
SOURCE_SHA256 = "fbe7eefb2915a634b7b21da91d65ddd73a1ae75d0a14b388d8d366d5c9538dd5"
REQUIREMENTS = [
    "torch==2.8.0", "numpy==2.2.6", "pandas==2.2.3", "pyarrow==19.0.1",
    "scipy==1.15.3", "scikit-learn==1.6.1", "tqdm==4.67.1", "rdkit==2025.3.6",
]


def install_pure_python_source(python):
    """Use upstream prediction modules/weights directly without compiling native matchers."""
    package = f"csp5-{VERSION}"
    destination = ENV / package
    marker = destination / ".verified-source-sha256"
    if not marker.is_file() or marker.read_text().strip() != SOURCE_SHA256:
        CACHE.mkdir(parents=True, exist_ok=True)
        archive = CACHE / (package + ".tar.gz")
        if archive.is_file():
            with archive.open("rb") as source:
                valid = hashlib.file_digest(source, "sha256").hexdigest() == SOURCE_SHA256
        else:
            valid = False
        if not valid:
            with urlopen(SOURCE_URL, timeout=90) as response, archive.open("wb") as out:
                shutil.copyfileobj(response, out)
            with archive.open("rb") as source:
                if hashlib.file_digest(source, "sha256").hexdigest() != SOURCE_SHA256:
                    raise RuntimeError("Official CSP5 source archive failed its SHA-256 check.")
        with tarfile.open(archive) as source:
            for member in source:
                parts = PurePosixPath(member.name).parts
                wanted = parts[:3] == (package, "src", "csp5") or (
                    len(parts) == 2 and parts[0] == package and parts[1].startswith("LICENSE")
                )
                if wanted and member.isfile():
                    source.extract(member, ENV, filter="data")
        marker.write_text(SOURCE_SHA256 + "\n")
    purelib = Path(subprocess.check_output(
        [str(python), "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"], text=True
    ).strip())
    pth = purelib / "csp5_prediction_source.pth"
    pth.write_text(os.path.relpath(destination / "src", pth.parent) + "\n", encoding="utf-8")


def main():
    if sys.version_info[:2] != (3, 12):
        raise SystemExit("Run this helper with Python 3.12 (the project's .venv interpreter works).")
    uv = shutil.which("uv")
    if not uv:
        raise SystemExit("This setup helper requires uv on PATH.")
    python = ENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    options = {"env": {**os.environ, "UV_CACHE_DIR": str(UV_CACHE)}, "check": True}
    if not python.is_file():
        subprocess.run([uv, "venv", "--python", sys.executable, str(ENV)], **options)
    subprocess.run([uv, "pip", "install", "--python", str(python), *REQUIREMENTS], **options)
    if os.name == "nt":
        install_pure_python_source(python)
    else:
        try:
            subprocess.run([uv, "pip", "install", "--python", str(python), f"csp5=={VERSION}"], **options)
        except subprocess.CalledProcessError:
            print("PyPI csp5 build failed (likely no C compiler); falling back to verified pure-Python source.")
            install_pure_python_source(python)
    subprocess.run([str(python), "-c", "from csp5 import __version__, predict_smiles; print(__version__)"], check=True)
    print(f"CSP5 prediction interpreter: {python}")


if __name__ == "__main__":
    main()
