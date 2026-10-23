"""Portable NPZ spectra and explicit JSON metadata, without Python pickles."""
import hashlib
import json
from pathlib import Path
from importlib.metadata import version
import numpy as np
from .models import Spectrum1D, Spectrum2D


def json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def write_json(path, value):
    path = Path(path)
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, default=json_default, allow_nan=False)
        f.write("\n")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def versions():
    import sys
    return {"python": sys.version.split()[0], **{p: version(p) for p in
            ["numpy", "scipy", "nmrglue", "matplotlib", "PySide6-Essentials"]}}


def save_spectrum(path, spectrum):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    meta = {"schema": "nmrtoolkit-1", "metadata": spectrum.metadata}
    if isinstance(spectrum, Spectrum1D):
        meta.update(kind="1d", obs_mhz=spectrum.obs_mhz, nucleus=spectrum.nucleus)
        arrays = dict(ppm=spectrum.ppm, real=spectrum.real, imag=spectrum.imag)
    elif isinstance(spectrum, Spectrum2D):
        meta.update(kind="2d", obs_mhz_x=spectrum.obs_mhz_x, obs_mhz_y=spectrum.obs_mhz_y,
                    nucleus_x=spectrum.nucleus_x, nucleus_y=spectrum.nucleus_y,
                    map_names=list(spectrum.maps))
        arrays = dict(ppm_x=spectrum.ppm_x, ppm_y=spectrum.ppm_y)
        arrays.update({f"map_{i}": a for i, a in enumerate(spectrum.maps.values())})
    else:
        raise TypeError("Expected Spectrum1D or Spectrum2D")
    arrays["metadata_json"] = np.array(json.dumps(meta, default=json_default, allow_nan=False))
    with path.open("xb") as f:
        np.savez_compressed(f, **arrays)


def load_spectrum(path):
    with np.load(path, allow_pickle=False) as a:
        if "metadata_json" not in a:
            raise ValueError("Expected a toolkit NPZ with metadata_json; use the explicit array import API for other processed data")
        meta = json.loads(str(a["metadata_json"].item()))
        if meta.get("schema") != "nmrtoolkit-1":
            raise ValueError("Unsupported spectrum schema")
        if meta["kind"] == "1d":
            return Spectrum1D(a["ppm"], a["real"] + 1j*a["imag"], meta["obs_mhz"],
                              meta["nucleus"], meta["metadata"])
        if meta["kind"] == "2d":
            return Spectrum2D(a["ppm_x"], a["ppm_y"],
                              {n: a[f"map_{i}"] for i, n in enumerate(meta["map_names"])},
                              meta["obs_mhz_x"], meta["obs_mhz_y"], meta["nucleus_x"],
                              meta["nucleus_y"], meta["metadata"])
        raise ValueError("Unknown spectrum kind")
