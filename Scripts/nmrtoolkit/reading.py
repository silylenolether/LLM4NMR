"""JEOL inputs used by this project, with explicit acquisition-mode checks.

The nmrglue JEOL parser decodes metadata and binary values. We retain padding
until it has been checked, and decode listed NUS times independently because
these are big-endian doubles in the JDF header's declared time units.
"""
from dataclasses import dataclass
from pathlib import Path
import struct
import numpy as np
from nmrglue.fileio import jeol
from nmrglue.fileio.bruker import reorder_submatrix
from .storage import sha256


@dataclass
class JDFData:
    header: dict
    parameters: dict
    signal: np.ndarray
    summary: dict
    indices: np.ndarray | None = None
    original_grid: int | None = None


def _parse(path):
    path = Path(path)
    raw = path.read_bytes()
    if not raw.startswith(b"JEOL.NMR"):
        raise ValueError(f"Not a JEOL JDF file: {path.name}")
    try:
        dic = jeol.parse_jeol(raw)
    except (IndexError, KeyError, ValueError, TypeError, struct.error, OverflowError, UnicodeError) as exc:
        raise ValueError(f"Cannot decode JDF header in {path.name}: {exc}") from exc
    h = dic["header"]
    if not 1 <= h["data_dimension_number"] <= 8 or any(n < 1 for n in h["data_points"]):
        raise ValueError("JDF has invalid dimensions or stored point counts")
    for name, offset, length in [("parameter", h["param_start"], h["param_length"]),
                                 ("data", h["data_start"], h["data_length"])]:
        if offset < 0 or length <= 0 or offset + length > len(raw):
            raise ValueError(f"JDF {name} section is truncated or has invalid bounds")
    for offset, length in zip(h["list_start"], h["list_length"]):
        if length and (offset < 0 or offset+length > len(raw)):
            raise ValueError("JDF axis list is truncated or has invalid bounds")
    return raw, dic


def _mode(h, p):
    dims = int(h["data_dimension_number"])
    axes = h["data_axis_type"][:dims]
    units = h["units"][:dims]
    experiment = str(p.get("experiment", "")).lower()
    if "hsqc" in experiment:
        return "unsupported_hsqc", "Raw HSQC quadrature processing is not implemented"
    timed = all(u[2] == "second" for u in units)
    if dims == 1 and axes == ["complex"] and timed and h["data_format"] == "one_d":
        if p.get("x_domain") != "Proton":
            return "unsupported", "Only proton 1D FIDs have been validated"
        return "1d_fid", None
    if (dims == 2 and axes == ["real_complex", "real_complex"] and timed
            and "cosy" in experiment and h["data_format"] == "two_d"
            and p.get("x_domain") == p.get("y_domain") == "Proton"
            and h["data_axis_ranged"][1] == "listed"):
        return "cosy_nus", None
    return "unsupported", "Acquisition encoding has not been validated; inspect metadata before processing"


def _summary(path, dic):
    h, p = dic["header"], dic["parameters"]
    mode, reason = _mode(h, p)
    dims = int(h["data_dimension_number"])
    keys = ["experiment", "solvent", "scans", "total_scans", "temp_get", "x_angle",
            "relaxation_delay", "x_acq_duration", "y_acq_duration", "x_sweep", "y_sweep",
            "x_freq", "y_freq", "x_offset", "y_offset", "x_domain", "y_domain",
            "x_sweep_clipped", "recvr_gain", "clipped", "digital_filter", "filter_factor",
            "digital_filter_status", "filter_width", "y_orig_points", "nus_mode"]
    return dict(source_path=str(Path(path).resolve()), source_filename=Path(path).name,
                source_sha256=sha256(path), mode=mode, supported=reason is None,
                unsupported_reason=reason, title=h["title"], dimensions=dims,
                stored_points=h["data_points"][:dims], axis_types=h["data_axis_type"][:dims],
                axis_units=h["units"][:dims], data_format=h["data_format"],
                acquisition={k: p[k] for k in keys if k in p})


def inspect_jdf(path):
    """Return header/acquisition facts without attempting unsupported transforms."""
    _, dic = _parse(path)
    return _summary(path, dic)


def decode_schedule(raw, header, parameters, valid):
    """Decode physical F1 times; do not apply the text-list index-base parameter."""
    unit, power, name = header["units"][1]
    scales = {"none": 1.0, "milli": 1e-3, "micro": 1e-6, "nano": 1e-9}
    if name != "second" or power != 1 or unit not in scales:
        raise ValueError(f"Unsupported NUS time units: {header['units'][1]}")
    start, length = int(header["list_start"][1]), int(header["list_length"][1])
    if start < 0 or length % 8 or length < valid * 8 or start + length > len(raw):
        raise ValueError("NUS schedule is truncated or has invalid bounds")
    listed = np.frombuffer(raw, dtype=">f8", count=length // 8, offset=start)
    if not np.isfinite(listed).all():
        raise ValueError("NUS schedule contains nonfinite times")
    if np.any(listed[valid:] != 0):
        raise ValueError("NUS schedule padding must be zero")
    sw = float(parameters["y_sweep"])
    n = int(parameters["y_orig_points"])
    if not np.isfinite(sw) or sw <= 0 or n < 2 or n != parameters["y_orig_points"]:
        raise ValueError("Invalid indirect sweep or original grid size")
    fractional = listed[:valid] * scales[unit] * sw
    indices = np.rint(fractional).astype(int)
    if (np.max(np.abs(indices - fractional)) > 1e-6 or indices.min() < 0
            or indices.max() >= n or len(np.unique(indices)) != valid):
        raise ValueError("NUS times must map to unique, in-range integer grid indices")
    if 0 not in indices:
        raise ValueError("Validated COSY schedules require a measured zero increment")
    return indices, n


def read_jdf(path):
    """Read validated raw 1H FIDs or magnitude COSY NUS; reject other encodings."""
    raw, dic = _parse(path)
    h, p = dic["header"], dic["parameters"]
    summary = _summary(path, dic)
    if not summary["supported"]:
        raise ValueError(summary["unsupported_reason"])
    if h["data_type"] != "float64":
        raise ValueError("Only float64 JEOL acquisitions have been validated")
    nsections = jeol.nsections(dic)
    expected = int(np.prod(h["data_points"])) * nsections
    if expected * 8 != h["data_length"]:
        raise ValueError("JDF data length does not match the declared shape and quadrature")
    values = jeol.read_bin_data(dic, raw)
    if not np.isfinite(values).all():
        raise ValueError("Raw JDF contains nonfinite values")
    nx = int(h["data_points"][0])
    valid_x = int(h["data_offset_stop"][0]) + 1
    if h["data_offset_start"][0] != 0 or not 2 <= valid_x <= nx:
        raise ValueError("Unsupported direct-axis data bounds")
    if summary["mode"] == "1d_fid":
        if nsections != 2:
            raise ValueError("A complex proton FID requires exactly two data sections")
        re, im = values.reshape(2, nx)
        if np.any(re[valid_x:] != 0) or np.any(im[valid_x:] != 0):
            raise ValueError("Points after the valid 1D FID must be zero padding")
        summary.update(valid_points=valid_x, padded_points=nx-valid_x)
        return JDFData(h, p, re[:valid_x] - 1j * im[:valid_x], summary)
    if valid_x != nx:
        raise ValueError("Direct-axis padding in COSY has not been validated")
    ny = int(h["data_points"][1])
    valid = int(h["data_offset_stop"][1]) + 1
    edge = int(h["submatrix_edge"])
    if nsections != 2 or h["data_offset_start"][1] != 0 or not 1 <= valid <= ny:
        raise ValueError("Unsupported COSY quadrature or indirect data bounds")
    if edge < 1 or nx % edge or ny % edge:
        raise ValueError("JDF tile size does not divide the stored dimensions")
    sections = [reorder_submatrix(a, (ny, nx), (edge, edge)) for a in values.reshape(2, -1)]
    if any(np.any(a[valid:] != 0) for a in sections):
        raise ValueError("Rows after the valid COSY increments must be zero padding")
    indices, n = decode_schedule(raw, h, p, valid)
    summary.update(valid_increments=valid, original_grid=n, padded_rows=ny - valid,
                   sampling_percent=100 * valid / n)
    signal = (sections[0] - 1j * sections[1])[:valid]
    return JDFData(h, p, signal, summary, indices, n)
