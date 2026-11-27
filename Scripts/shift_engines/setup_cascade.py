"""Install CASCADE-2.0 carbon inference in an isolated, workspace-local environment.

Run with the project Python. Requires uv on PATH. The installation fetches packages
and pinned public model files. Prediction itself runs locally without network access.
"""

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import urllib.request


MODEL_DIRECTORY = "models/Predict_SMILES_FF_GPR/"
ROOT = Path(__file__).resolve().parents[2]
WORKER = ROOT / "Scripts" / "nmrtoolkit" / "predict_cascade.py"
COMMIT = next(ast.literal_eval(node.value) for node in ast.parse(WORKER.read_text(encoding="utf-8")).body
              if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "REVISION" for t in node.targets))
LOCAL = Path(__file__).resolve().parent / "local"
DEFAULT_ENV = LOCAL / "cascade"


def fetch_assets(install):
    prefix = f"https://raw.githubusercontent.com/asbhd/CASCADE-2.0/{COMMIT}/"
    url = f"https://api.github.com/repos/asbhd/CASCADE-2.0/git/trees/{COMMIT}?recursive=1"
    with urllib.request.urlopen(url, timeout=60) as response:
        tree = json.load(response)
    assets = {}
    for entry in tree["tree"]:
        path = entry["path"]
        if path == "LICENSE":
            assets[path] = entry["sha"]
        elif path.startswith(MODEL_DIRECTORY) and ".ipynb_checkpoints/" not in path:
            if path.endswith((".py", ".p", ".npy", ".h5")):
                assets[path] = entry["sha"]

    required = ["model.py", "best_model_val_mae.h5", "inducing_index_points_250.npy", "preprocessor_orig.p"]
    if tree.get("truncated") or "LICENSE" not in assets or any(MODEL_DIRECTORY + key not in assets for key in required):
        raise RuntimeError("The pinned source tree is incomplete")

    def install_one(entry):
        path, expected = entry
        file = install / path.removeprefix(MODEL_DIRECTORY)
        file.parent.mkdir(parents=True, exist_ok=True)

        def git_hash(data):
            return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()

        if file.exists() and git_hash(file.read_bytes()) == expected:
            return
        with urllib.request.urlopen(prefix + path, timeout=120) as response:
            raw = response.read()
        if git_hash(raw) != expected:
            raise RuntimeError(f"Data mismatch for {path}, run setup again")
        with tempfile.NamedTemporaryFile(dir=file.parent, delete=False) as temp:
            temp.write(raw)
        os.replace(temp.name, file)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(install_one, assets.items()))
    (install / "revision.txt").write_text(COMMIT + "\n", encoding="ascii")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-dir", type=Path, default=DEFAULT_ENV)
    args = parser.parse_args()
    local = args.env_dir.resolve()
    uv = shutil.which("uv")
    if not uv:
        raise SystemExit("Install uv or make it available on PATH, then rerun setup.")
    cache = LOCAL / "cache" / "cascade"
    settings = {**os.environ, "UV_CACHE_DIR": str(LOCAL / "cache" / "uv"),
                "UV_PYTHON_INSTALL_DIR": str(LOCAL / "runtimes" / "cascade" / "python"),
                "UV_PYTHON_BIN_DIR": str(cache / "bin"), "UV_NO_CONFIG": "1", "UV_NO_PROJECT": "1",
                "UV_PYTHON_INSTALL_REGISTRY": "0", "UV_LINK_MODE": "copy"}
    cache.mkdir(parents=True, exist_ok=True)
    python = local / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.exists():
        if local.exists():
            raise SystemExit(f"Directory {local} exists but has no environment interpreter.")
        installation = subprocess.run([uv, "python", "install", "--no-bin", "--no-registry", "3.10"],
                                      cwd=cache, env=settings, text=True, capture_output=True)
        # Sandboxed Windows can deny the optional minor-version junction after
        # the actual interpreter has been unpacked and validated by uv.
        if installation.returncode and "Failed to create Python minor version link directory" not in installation.stderr:
            raise SystemExit(installation.stderr)
        base = subprocess.check_output([uv, "python", "find", "--no-python-downloads",
                                        "--managed-python", "3.10"], cwd=cache, env=settings, text=True).strip()
        subprocess.run([uv, "venv", "--no-python-downloads", "--python", base, str(local)],
                       cwd=cache, env=settings, check=True)
    version = subprocess.check_output([str(python), "-c", "import sys; print(sys.version_info[:2])"], text=True)
    if version.strip() != "(3, 10)":
        raise SystemExit(f"CASCADE requires a separate Python 3.10 environment, found {version.strip()}.")
    dependencies = ["tensorflow==2.11.0", "tensorflow-probability==0.19.0", "numpy==1.26.4",
                    "rdkit==2023.9.5", "pandas==1.5.3", "scipy==1.15.3", "networkx==3.4.2",
                    "scikit-learn==1.6.1", "tqdm==4.67.1", "keras-tuner==1.4.7"]
    command = [uv, "pip", "install", "--python", str(python)]
    subprocess.run(command + dependencies, env=settings, check=True)
    # Only kgcnn's inference layers are used. Its training/visualization packages
    # include unrelated compiled dependencies on Windows.
    subprocess.run(command + ["--no-deps", "kgcnn==2.2.1"], env=settings, check=True)
    fetch_assets(local / "share" / "cascade2")
    print("Checking the model against the upstream benzene example...", flush=True)
    check = subprocess.run([str(python), str(WORKER), "--worker"], text=True, capture_output=True,
                           env={**settings, "CUDA_VISIBLE_DEVICES": "-1", "TF_CPP_MIN_LOG_LEVEL": "2"},
                           input=json.dumps({"molecules": ["c1ccccc1"], "conformers": 1, "solvent": "CDCl3"}))
    if check.returncode:
        raise SystemExit(check.stderr)
    result = json.loads(check.stdout)["results"][0]
    if "error" in result:
        raise SystemExit(result["error"])
    atoms = result["shifts"]
    if [a["atom_index"] for a in atoms] != list(range(6)) or any(abs(a["shift_ppm"] - 128.51) > 0.06 for a in atoms):
        raise SystemExit("The installed model did not reproduce the upstream benzene example.")
    print(f"CASCADE-2.0 carbon model is ready. Interpreter: {python}")


if __name__ == "__main__":
    main()
