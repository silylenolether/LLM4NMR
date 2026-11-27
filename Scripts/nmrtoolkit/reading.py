"""JEOL inputs used by this project, with explicit acquisition-mode checks.

The nmrglue JEOL parser decodes metadata and binary values. We retain padding
until it has been checked, and decode listed NUS times independently because
these are big-endian doubles in the JDF header's declared time units.
"""
from dataclasses import dataclass
import hashlib
from pathlib import Path
import struct
import re
import numpy as np
from nmrglue.fileio import jeol
from nmrglue.fileio.bruker import reorder_submatrix
from .jeol_metadata import digital_filter_metadata
from .storage import sha256


@dataclass
class JDFData:
    header: dict
    parameters: dict
    signal: np.ndarray
    summary: dict
    indices: np.ndarray | None = None
    original_grid: int | None = None


def parse_jdf(path):
    """Return (raw bytes, nmrglue dictionary) after checking the JDF section bounds."""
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
    if "hsqc" in experiment or "hmbc" in experiment:
        common = (dims == 2 and h["data_format"] == "two_d"
                  and h["data_type"] == "float64" and h["endian"] == "little_endian"
                  and tuple(units[0]) == ("none", 1, "second")
                  and tuple(units[1][1:]) == (1, "second")
                  and units[1][0] in {"none", "milli", "micro", "nano"}
                  and p.get("x_domain") == "Proton" and p.get("y_domain") == "Carbon13"
                  and h["submatrix_edge"] == 32)
        nus = (h["data_axis_ranged"][:2] == ["ranged", "listed"]
               and p.get("nus_mode") == "poissongap")
        uniform = (h["data_axis_ranged"][:2] == ["ranged", "ranged"]
                   and p.get("sampling") == "Linear" and "nus_mode" not in p)
        if (common and experiment == "hsqc.jxp" and axes == ["complex", "complex"]
                and h["reversed"][:2] == [False, False] and p.get("pn_type") == "y"
                and p.get("multiplicity_edit") == "TRUE"
                and p.get("multiplicity_edit_mode") == "up_down" and p.get("edit_multiplier") == 2
                and (nus or uniform)):
            return "hsqc_nus" if nus else "hsqc_uniform", None
        if (common and nus and experiment == "hmbc_pfg.jxp" and axes == ["real_complex", "real_complex"]
                and h["reversed"][:2] == [False, True]):
            return "hmbc_nus", None
        return "unsupported", ("HSQC/HMBC acquisition does not match the validated NUS encoding "
                               "or the audited uniform edited-HSQC encoding")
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


def _summary(path, dic, raw=None):
    h, p = dic["header"], dic["parameters"]
    mode, reason = _mode(h, p)
    dims = int(h["data_dimension_number"])
    keys = ["experiment", "solvent", "scans", "total_scans", "temp_get", "x_angle",
            "relaxation_delay", "x_acq_duration", "y_acq_duration", "x_sweep", "y_sweep",
            "x_freq", "y_freq", "x_offset", "y_offset", "x_domain", "y_domain",
            "x_sweep_clipped", "recvr_gain", "clipped", "digital_filter", "filter_factor",
            "digital_filter_status", "filter_width", "y_orig_points", "nus_mode",
            "pn_type", "multiplicity_edit", "multiplicity_edit_mode", "edit_multiplier",
            "j_constant", "irr_decoupling", "long_range_j", "low_pass_j_filter",
            "j_constant_min", "j_constant_max"]
    digest = hashlib.sha256(raw).hexdigest() if raw is not None else sha256(path)
    summary = dict(source_path=str(Path(path).resolve()), source_filename=Path(path).name,
                   source_sha256=digest, mode=mode, supported=reason is None,
                   unsupported_reason=reason, title=h["title"], dimensions=dims,
                   stored_points=h["data_points"][:dims], axis_types=h["data_axis_type"][:dims],
                   axis_units=h["units"][:dims], data_format=h["data_format"],
                   axis_ranged=h.get("data_axis_ranged", [])[:dims], reversed=h.get("reversed", [])[:dims],
                   data_type=h.get("data_type"), endian=h.get("endian"), submatrix_edge=h.get("submatrix_edge"),
                   acquisition={k: p[k] for k in keys if k in p})
    if raw is not None and (h.get("param_length") or 0) >= 16:
        try:
            summary["digital_filter"] = digital_filter_metadata(raw, h)
        except ValueError as exc:
            summary["digital_filter"] = {"error": str(exc)}
    return summary


def inspect_jdf(path):
    """Return acquisition facts, including the validated processing mode."""
    raw, dic = parse_jdf(path)
    return _summary(path, dic, raw)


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
        raise ValueError("Validated NUS schedules require a measured zero increment")
    return indices, n


def read_jdf(path):
    """Read a validated 1D, COSY, HSQC (two echoes) or HMBC raw acquisition."""
    raw, dic = parse_jdf(path)
    h, p = dic["header"], dic["parameters"]
    summary = _summary(path, dic, raw)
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
        real, im = values.reshape(2, nx)
        if np.any(real[valid_x:] != 0) or np.any(im[valid_x:] != 0):
            raise ValueError("Points after the valid 1D FID must be zero padding")
        summary.update(valid_points=valid_x, padded_points=nx-valid_x)
        return JDFData(h, p, real[:valid_x] - 1j * im[:valid_x], summary)
    mode = summary["mode"]
    hsqc = mode in {"hsqc_nus", "hsqc_uniform"}
    label = {"cosy_nus": "COSY", "hsqc_nus": "HSQC", "hsqc_uniform": "HSQC", "hmbc_nus": "HMBC"}[mode]
    if mode == "cosy_nus" and valid_x != nx:
        raise ValueError("Direct-axis padding in COSY has not been validated")
    ny = int(h["data_points"][1])
    valid = int(h["data_offset_stop"][1]) + 1
    edge = int(h["submatrix_edge"])
    expected_sections = 4 if hsqc else 2
    if nsections != expected_sections or h["data_offset_start"][1] != 0 or not 1 <= valid <= ny:
        raise ValueError(f"Unsupported {label} quadrature or indirect data bounds")
    if edge < 1 or nx % edge or ny % edge:
        raise ValueError("JDF tile size does not divide the stored dimensions")
    sections = [reorder_submatrix(a, (ny, nx), (edge, edge)) for a in values.reshape(nsections, -1)]
    if any(np.any(a[valid:] != 0) for a in sections):
        raise ValueError(f"Rows after the valid {label} increments must be zero padding")
    if any(np.any(a[:, valid_x:] != 0) for a in sections):
        raise ValueError(f"Points after the valid {label} direct FID must be zero padding")
    if mode == "hsqc_uniform":
        sw = float(p["y_sweep"])
        scale = {"none": 1., "milli": 1e-3, "micro": 1e-6, "nano": 1e-9}[h["units"][1][0]]
        if (p.get("y_points") != valid or valid < 2 or not np.isfinite(sw) or sw <= 0
                or not np.isfinite([h["data_axis_start"][1], h["data_axis_stop"][1]]).all()
                or h["data_axis_start"][1] != 0
                or abs(h["data_axis_stop"][1] * scale * sw - (valid - 1)) > 1e-5):
            raise ValueError("Uniform HSQC time-axis bounds must agree with y_points and y_sweep")
        indices, n = np.arange(valid), valid
    else:
        indices, n = decode_schedule(raw, h, p, valid)
    summary.update(valid_increments=valid, original_grid=n, padded_rows=ny - valid,
                   sampling_percent=100 * valid / n)
    if hsqc or mode == "hmbc_nus":
        summary.update(valid_points=valid_x, padded_points=nx-valid_x)
    if hsqc:
        signal = np.asarray([(sections[i] - 1j * sections[i+1])[:valid, :valid_x]
                             for i in (0, 2)])
        # Numeric pulse parameters omit the nested phase lists. Inspect the
        # embedded source as data, never execute it, and fail closed for signed
        # processing if it does not establish this channel convention.
        start, length = h.get("context_start", 0), h.get("context_length", 0)
        context = raw[start:start+length] if 0 <= start and 0 < length <= len(raw)-start else b""
        # Consume quoted strings before comments: "--" inside a string is not
        # a comment, and quoted examples must not satisfy a code fingerprint.
        code = re.sub(rb'"(?:\\.|[^"\\])*"|--[^\r\n]*', b"", context)
        compact = re.sub(rb"\s+", b"", code)
        evidence = {
            "complex_collection": b"collectCOMPLEX,OBSCOMPLEX,IRR;" in compact,
            "nested_carbon_phase": b"phase_2=({{0,180},{90,270}}).ystep(180%2);" in compact,
            "receiver_phase_cycle": b"phase_acq=({90,2(270),90,2(270,90,90,270),90,2(270),90}).ystep(180%2);" in compact,
            "opposite_decode_gradients": b"FGZ.AMP.{{grad_d_amp},{-grad_d_amp}}" in compact,
            "half_dwell_evolution": compact.count(b"t1ystep1/(2*y_sweep);") == 2,
        }
        summary["phase_sensitive_encoding"] = dict(verified=all(evidence.values()), checks=evidence,
            convention="P=section0-i*section1; N=i*(section2-i*section3); C=(P+N)/2; S=(P-N)/(2i)")
    else:
        signal = (sections[0] - 1j * sections[1])[:valid, :valid_x]
    return JDFData(h, p, signal, summary, indices, n)
