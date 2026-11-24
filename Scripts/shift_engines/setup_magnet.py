"""Set up the upstream MagNET CPU predictor and AIMNet2 optimizer locally with uv."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[2]
ENV = Path(__file__).resolve().parent / "local" / "magnet"
MODELS = ENV / "share" / "magnet"
HF = "https://huggingface.co/ekwan16/MagNET/resolve/fe222d1894afb2d954fe8d2e67e70731a006c8d2/"
ZOO = "https://raw.githubusercontent.com/zubatyuk/aimnet-model-zoo/aeb1d48c04945376b0a55ccf06546ff98f4f6ac5/aimnet2/"
WEIGHTS = {
    "aimnet2_wb97m_0.jpt": "e62f73566f28e84f2c75c38d93b1dbecf3a868eeab8df05150bdcd0d650432dc",
    "MagNET-Zero/MagNET-Zero_1H.ckpt": "8a37e29d30e7851c6c871809a71aba6b99833c489d771a51d9badbdd8b00e0d1",
    "MagNET-Zero/MagNET-Zero_13C.ckpt": "6a91b6e05b42e5b01f96a9e0887de47211fdf925a8b5ce08413084c99f915b3e",
    "MagNET-PCM/MagNET-PCM-withPCM_1H.ckpt": "6fd2affada8c06cec2097d463619bdcceb2d447fb867b5692cdf4210d3600c2c",
    "MagNET-PCM/MagNET-PCM-withPCM_13C.ckpt": "691b3101bd4093f6c2a9dedb0cd8ba13631e979d5e94db7de22fad4c0b0f847c",
    "MagNET-PCM/MagNET-PCM-withoutPCM_1H.ckpt": "ba212c5b7fbd686db2ee2c43b234b35ea697cb4f0a28dea861d0292bde1615e5",
    "MagNET-PCM/MagNET-PCM-withoutPCM_13C.ckpt": "df9a7b035b4cbcf29a7783a3c771b48c9aa17bd110e916a67e73df7225b233f4",
}


def fetch(name):
    url = (ZOO if name.endswith(".jpt") else HF + "model_checkpoints/") + name
    dest = MODELS / ("model_checkpoints" if name.endswith(".ckpt") else "") / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file():
        with dest.open("rb") as cached:
            if hashlib.file_digest(cached, "sha256").hexdigest() == WEIGHTS[name]:
                return
    with NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
        partial = Path(tmp.name)
    try:
        with urlopen(url, timeout=90) as source, partial.open("wb") as out:
            shutil.copyfileobj(source, out)
        with partial.open("rb") as data:
            if hashlib.file_digest(data, "sha256").hexdigest() != WEIGHTS[name]:
                raise ValueError(f"SHA-256 mismatch for {name}")
        partial.replace(dest)
    finally:
        partial.unlink(missing_ok=True)


if __name__ == "__main__":
    if sys.version_info[:2] != (3, 12):
        sys.exit("Run with the project's Python 3.12 interpreter.")
    env = {**os.environ, "UV_CACHE_DIR": str(ROOT / "tmp" / "magnet-uv-cache"), "UV_LINK_MODE": "copy"}
    python = ENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.is_file():
        subprocess.run(["uv", "venv", "--python", sys.executable, str(ENV)], check=True, env=env)
    install = ["uv", "pip", "install", "--python", str(python)]
    if sys.platform.startswith("linux"):
        subprocess.run(install + ["--index-url", "https://download.pytorch.org/whl/cpu", "torch==2.5.0"], check=True, env=env)
    subprocess.run(install + ["magnet-nmr==0.2.1", "torch_cluster==1.6.3", "torch_scatter==2.1.2",
                   "--find-links", "https://data.pyg.org/whl/torch-2.5.0+cpu.html", "numpy==1.26.4",
                   "rdkit==2025.3.6", "ase>=3.23,<4", "aimnet2calc @ https://github.com/isayevlab/"
                   "AIMNet2/archive/dee75c42d30a14989acc212233c9b7c76fb0e764.zip"], check=True, env=env)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(fetch, WEIGHTS))
    print(f"MagNET interpreter: {python}")
