from pathlib import Path
import json
import numpy as np
import pytest
from nmrglue.fileio import jeol
from nmrtoolkit import reading
from nmrtoolkit.reading import decode_schedule, inspect_jdf, read_jdf


ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("raw", [b"not a spectrum", b"JEOL.NMR", b"JEOL.NMR" + bytes(30)])
def test_malformed_files_raise_clear_value_error(tmp_path, raw):
    path = tmp_path/"malformed.jdf"
    path.write_bytes(raw)
    with pytest.raises(ValueError, match="Not a JEOL|Cannot decode JDF"):
        inspect_jdf(path)


def test_truncated_real_data_raises_clear_value_error(tmp_path):
    source = ROOT/"RawSpectra/CL-000-092426-gammalactone_PROTON-2-1.jdf"
    if not source.exists():
        pytest.skip("Project raw spectrum absent")
    path = tmp_path/"truncated.jdf"
    raw = source.read_bytes()
    dic = jeol.parse_jeol(raw)
    path.write_bytes(raw[:dic["header"]["data_start"]+100])
    with pytest.raises(ValueError, match="truncated"):
        inspect_jdf(path)


def schedule_input(times, valid, grid=8):
    raw = np.asarray(times, dtype=">f8").tobytes()
    h = {"units": [["none", 1, "second"], ["milli", 1, "second"]],
         "list_start": [0, 0], "list_length": [0, len(raw)]}
    return raw, h, {"y_sweep": 1000., "y_orig_points": grid}, valid


def test_schedule_units_padding_and_physical_indices():
    indices, n = decode_schedule(*schedule_input([0, 1, 3, 6, 0, 0], 4))
    assert indices.tolist() == [0, 1, 3, 6]
    assert n == 8


@pytest.mark.parametrize("times,valid,error", [([0, 1, 1], 3, "unique"),
    ([0, 1.2, 3], 3, "integer"), ([0, 1, 8], 3, "in-range"),
    ([0, 1, 3, 4], 3, "padding")])
def test_bad_schedules_rejected(times, valid, error):
    with pytest.raises(ValueError, match=error):
        decode_schedule(*schedule_input(times, valid))


def test_project_1d_matches_public_nmrglue_decoder():
    path = ROOT/"RawSpectra/CL-000-092426-gammalactone_PROTON-2-1.jdf"
    if not path.exists():
        pytest.skip("Project raw spectrum absent")
    data = read_jdf(path)
    _, reference = jeol.read(path)
    assert data.summary["mode"] == "1d_fid"
    assert data.signal.shape == (37512,)
    assert np.array_equal(data.signal, reference)
    json.dumps(data.summary, allow_nan=False)


def test_padded_older_1d_matches_public_decoder():
    path = ROOT/"RawSpectra/CL-022-091026-1Col11to13_PROTON-2-1 (1).jdf"
    if not path.exists():
        pytest.skip("Project raw spectrum absent")
    data = read_jdf(path)
    _, reference = jeol.read(path)
    assert data.signal.shape == (32510,)
    assert data.summary["padded_points"] == 2
    assert np.array_equal(data.signal, reference)


def test_project_cosy_padding_matches_public_decoder():
    path = ROOT/"RawSpectra/CL-024-092526-IntendedCrude2_COSY_NUS-2-1.jdf"
    if not path.exists():
        pytest.skip("Project raw spectrum absent")
    data = read_jdf(path)
    _, reference = jeol.read(path)
    assert data.signal.shape == (161, 2560)
    assert data.summary["padded_rows"] == 31
    assert len(data.indices) == 161 and data.original_grid == 320
    assert np.array_equal(data.signal, reference)


def heteronuclear_input(monkeypatch, kind="hsqc"):
    """Small tiled planes with distinct values and padding on both dimensions."""
    nx, ny, valid_x, valid_y = 64, 64, 61, 3
    count = 4 if kind == "hsqc" else 2
    planes = np.zeros((count, ny, nx), dtype=float)
    planes[:, :valid_y, :valid_x] = np.arange(count*valid_y*valid_x).reshape(count, valid_y, valid_x)+1
    times = np.zeros(ny, dtype=">f8")
    times[:valid_y] = [0, 1, 6]
    h = {"title": "Synthetic heteronuclear NUS", "data_dimension_number": 2,
         "data_points": [nx, ny], "data_format": "two_d", "data_type": "float64",
         "endian": "little_endian", "submatrix_edge": 32,
         "data_axis_type": ["complex", "complex"] if kind == "hsqc" else ["real_complex", "real_complex"],
         "data_axis_ranged": ["ranged", "listed"], "reversed": [False, kind == "hmbc"],
         "units": [("none", 1, "second"), ("milli", 1, "second")],
         "data_offset_start": [0, 0], "data_offset_stop": [valid_x-1, valid_y-1],
         "list_start": [0, 0], "list_length": [0, times.nbytes], "data_length": planes.nbytes}
    p = {"experiment": "hsqc.jxp" if kind == "hsqc" else "hmbc_pfg.jxp",
         "x_domain": "Proton", "y_domain": "Carbon13", "nus_mode": "poissongap",
         "y_sweep": 1000., "y_orig_points": 8}
    if kind == "hsqc":
        p.update(pn_type="y", multiplicity_edit="TRUE", multiplicity_edit_mode="up_down", edit_multiplier=2.)
    dic = {"header": h, "parameters": p}
    monkeypatch.setattr(reading, "parse_jdf", lambda path: (times.tobytes(), dic))
    monkeypatch.setattr(reading, "sha256", lambda path: "synthetic")
    # Encode row-major tiles independently from the reader's untile operation.
    monkeypatch.setattr(jeol, "read_bin_data", lambda d, raw:
                        planes.reshape(count, ny//32, 32, nx//32, 32).transpose(0, 1, 3, 2, 4).reshape(-1))
    return dic, planes, times


@pytest.mark.parametrize("kind", ["hsqc", "hmbc"])
def test_heteronuclear_decodes_tiled_quadrature_and_padding(monkeypatch, kind):
    _, planes, _ = heteronuclear_input(monkeypatch, kind)
    data = read_jdf("synthetic.jdf")
    expected = planes[0, :3, :61] - 1j*planes[1, :3, :61]
    if kind == "hsqc":
        expected = np.stack([expected, planes[2, :3, :61] - 1j*planes[3, :3, :61]])
    assert np.array_equal(data.signal, expected)
    assert data.indices.tolist() == [0, 1, 6] and data.original_grid == 8
    assert data.summary["mode"] == kind+"_nus"
    assert data.summary["padded_points"] == 3 and data.summary["padded_rows"] == 61
    assert inspect_jdf("synthetic.jdf")["supported"]
    json.dumps(data.summary, allow_nan=False)


def test_uniform_hsqc_time_grid_and_nonfinite_endpoints(monkeypatch):
    dic, _, times = heteronuclear_input(monkeypatch)
    h, p = dic["header"], dic["parameters"]
    h.update(data_axis_ranged=["ranged", "ranged"],
             data_axis_start=[0., 0.], data_axis_stop=[0., 2.])  # milliseconds
    p.pop("nus_mode")
    p.update(sampling="Linear", y_points=3)
    data = read_jdf("synthetic")
    assert data.summary["mode"] == "hsqc_uniform"
    assert data.indices.tolist() == [0, 1, 2] and data.original_grid == 3
    for invalid in [np.nan, np.inf, 3.]:
        h["data_axis_stop"][1] = invalid
        with pytest.raises(ValueError, match="time-axis"):
            read_jdf("synthetic")


def test_signed_pulse_fingerprint_requires_nested_phase_and_gradient_evidence(monkeypatch):
    dic, _, times = heteronuclear_input(monkeypatch)
    context = b'''collect COMPLEX,OBS COMPLEX,IRR;
        phase_2 = ({{0,180},{90,270}}).ystep(180 % 2);
        phase_acq = ({90,2(270),90,2(270,90,90,270),90,2(270),90}).ystep(180 % 2);
        grad_d, (FGZ.AMP.{{grad_d_amp},{-grad_d_amp}});
        t1 ystep 1 / (2*y_sweep); t1 ystep 1 / (2*y_sweep);'''
    dic["header"].update(context_start=times.nbytes, context_length=len(context), param_start=0, param_length=0)
    monkeypatch.setattr(reading, "parse_jdf", lambda _: (times.tobytes()+context, dic))
    assert read_jdf("synthetic").summary["phase_sensitive_encoding"]["verified"]
    context = context.replace(b"90,270", b"90,180")
    assert not read_jdf("synthetic").summary["phase_sensitive_encoding"]["verified"]


@pytest.mark.parametrize("phase_line,verified", [
    (b'-- phase_2 = ({{0,180},{90,270}}).ystep(180 % 2);', False),
    (b'comment_1 = "-- visual separator"; phase_2 = ({{0,180},{90,270}}).ystep(180 % 2);', True),
    (b'comment_1 = "phase_2 = ({{0,180},{90,270}}).ystep(180 % 2);";', False),
])
def test_signed_pulse_fingerprint_ignores_comments_and_strings(monkeypatch, phase_line, verified):
    dic, _, times = heteronuclear_input(monkeypatch)
    context = b'''collect COMPLEX,OBS COMPLEX,IRR;
        PHASE_LINE
        phase_acq = ({90,2(270),90,2(270,90,90,270),90,2(270),90}).ystep(180 % 2);
        grad_d, (FGZ.AMP.{{grad_d_amp},{-grad_d_amp}});
        t1 ystep 1 / (2*y_sweep); t1 ystep 1 / (2*y_sweep);'''.replace(b"PHASE_LINE", phase_line)
    dic["header"].update(context_start=times.nbytes, context_length=len(context), param_start=0, param_length=0)
    monkeypatch.setattr(reading, "parse_jdf", lambda _: (times.tobytes()+context, dic))
    encoding = read_jdf("synthetic").summary["phase_sensitive_encoding"]
    assert encoding["verified"] is verified
    assert encoding["checks"]["nested_carbon_phase"] is verified


@pytest.mark.parametrize("kind,group,key,value", [
    ("hsqc", "parameters", "experiment", "hsqc_se.jxp"),
    ("hsqc", "parameters", "pn_type", "n"),
    ("hsqc", "parameters", "multiplicity_edit", "FALSE"),
    ("hsqc", "parameters", "multiplicity_edit_mode", "up_only"),
    ("hsqc", "parameters", "edit_multiplier", 1.),
    ("hsqc", "parameters", "y_domain", "Proton"),
    ("hsqc", "parameters", "nus_mode", "uniform"),
    ("hsqc", "header", "reversed", [False, True]),
    ("hsqc", "header", "data_axis_type", ["real_complex", "real_complex"]),
    ("hsqc", "header", "units", [["none", 1, "second"], ["none", 1, "ppm"]]),
    ("hsqc", "header", "data_axis_ranged", ["ranged", "ranged"]),
    ("hsqc", "header", "data_type", "float32"),
    ("hsqc", "header", "endian", "big_endian"),
    ("hsqc", "header", "submatrix_edge", 16),
    ("hmbc", "parameters", "experiment", "hmbc.jxp"),
    ("hmbc", "header", "reversed", [False, False]),
    ("hmbc", "header", "data_axis_type", ["complex", "complex"]),
])
def test_unvalidated_heteronuclear_variants_are_rejected(monkeypatch, kind, group, key, value):
    dic, _, _ = heteronuclear_input(monkeypatch, kind)
    dic[group][key] = value
    assert not inspect_jdf("synthetic.jdf")["supported"]
    with pytest.raises(ValueError, match="validated NUS encoding"):
        read_jdf("synthetic.jdf")


@pytest.mark.parametrize("kind", ["hsqc", "hmbc"])
@pytest.mark.parametrize("corruption,error", [
    ("direct_padding", "zero padding"), ("indirect_padding", "zero padding"),
    ("nonfinite", "nonfinite"), ("size", "data length"),
    ("direct_bounds", "direct-axis data bounds"), ("indirect_bounds", "indirect data bounds"),
    ("duplicate_time", "unique"), ("no_zero_time", "zero increment"),
])
def test_heteronuclear_corrupt_storage_is_rejected(monkeypatch, kind, corruption, error):
    dic, planes, times = heteronuclear_input(monkeypatch, kind)
    if corruption == "direct_padding":
        planes[-1, 0, -1] = 1
    elif corruption == "indirect_padding":
        planes[-1, -1, 0] = 1
    elif corruption == "nonfinite":
        planes[0, 0, 0] = np.nan
    elif corruption == "size":
        dic["header"]["data_length"] += 8
    elif corruption == "direct_bounds":
        dic["header"]["data_offset_start"][0] = 1
    elif corruption == "indirect_bounds":
        dic["header"]["data_offset_stop"][1] = 64
    elif corruption == "duplicate_time":
        times[1] = 0
    else:
        times[0] = 2
    with pytest.raises(ValueError, match=error):
        read_jdf("synthetic.jdf")


@pytest.mark.parametrize("filename,mode,shape,grid", [
    ("CL-022-090926-2CrudeB_HSQC-2-1.jdf", "hsqc_nus", (2, 170, 1509), 340),
    ("CL-022-090926-2CrudeC_HSQC-2-1.jdf", "hsqc_nus", (2, 171, 1764), 340),
    ("CL-022-091026-1Col11to13_HSQC-2-1.jdf", "hsqc_nus", (2, 160, 1763), 320),
    ("CL-022-091026-1Col21to23_HSQC-2-1.jdf", "hsqc_nus", (2, 161, 1763), 320),
    ("CL-028-10XX26-Col10PartialReal_HSQC-2-1.jdf", "hsqc_nus", (2, 127, 1204), 256),
    ("CL-030-100826-AliquotCrude1_HSQC-2-1.jdf", "hsqc_nus", (2, 191, 1195), 384),
    ("CL-030-100926-AliquotCrude2_HSQC-2-1.jdf", "hsqc_nus", (2, 192, 1199), 384),
    ("CL-030-100926-AliquotCrude2_HMBC_NUS-2-1.jdf", "hmbc_nus", (192, 1195), 384),
    ("CL-030-101326-CrudeAllMaterial_HMBC_NUS-2-1.jdf", "hmbc_nus", (241, 1148), 480),
])
def test_project_heteronuclear_acquisition_inventory(filename, mode, shape, grid):
    path = ROOT/"RawSpectra"/filename
    if not path.exists():
        pytest.skip("Project raw spectrum absent")
    data = read_jdf(path)
    assert data.summary["mode"] == mode and data.signal.shape == shape
    assert data.original_grid == grid
    assert len(data.indices) == shape[-2]
    assert data.summary["acquisition"]["clipped"] == ("TRUE" if "2Crude" in filename or "21to23" in filename else "FALSE")


@pytest.mark.parametrize("raw_name,fixture,kind", [
    ("CL-030-100926-AliquotCrude2_HSQC-2-1.jdf",
     "Analysis/CL-030/HSQC_HMBC_1010/hsqc_review/decoded_raw_planes.npz", "hsqc"),
    ("CL-030-101326-CrudeAllMaterial_HMBC_NUS-2-1.jdf",
     "Analysis/CL-030/RemainingCrude_1014/hmbc/raw_audited.npz", "hmbc"),
])
def test_heteronuclear_reader_matches_independently_audited_arrays(raw_name, fixture, kind):
    source, expected_path = ROOT/"RawSpectra"/raw_name, ROOT/fixture
    if not source.exists() or not expected_path.exists():
        pytest.skip("Project raw spectrum or independent audit fixture absent")
    data = read_jdf(source)
    with np.load(expected_path, allow_pickle=False) as expected:
        assert np.array_equal(data.indices, expected["schedule_indices"])
        if kind == "hsqc":
            planes = expected["sections"]
            signal = np.stack([planes[0]-1j*planes[1], planes[2]-1j*planes[3]])
        else:
            signal = expected["fid"]
        assert np.array_equal(data.signal, signal)


def _param_blob(fields=(("orders", "2 28 73"), ("factors", "4  2"))):
    import struct
    out = bytearray(struct.pack("<4I", 64, 0, len(fields) - 1, 64 * len(fields)))
    for name, value in fields:
        rec = bytearray(64)
        rec[16:32] = value.encode().ljust(16, b" ")
        rec[32:36] = struct.pack("<I", 0)
        rec[36:64] = name.encode().ljust(28, b" ")
        out.extend(rec)
    return bytes(out)


def test_summary_attaches_digital_filter_across_1d_and_2d_modes(monkeypatch):
    blob = _param_blob()
    nx = 16
    raw_1d = np.zeros((2, nx), dtype=float)
    dic_1d = {
        "header": {
            "title": "Synthetic 1D",
            "data_dimension_number": 1,
            "data_points": [nx],
            "data_format": "one_d",
            "data_type": "float64",
            "endian": "little_endian",
            "data_axis_type": ["complex"],
            "units": [("none", 1, "second")],
            "data_offset_start": [0],
            "data_offset_stop": [nx - 1],
            "data_length": raw_1d.nbytes,
            "param_start": 0,
            "param_length": len(blob),
        },
        "parameters": {"x_domain": "Proton"},
    }
    monkeypatch.setattr(reading, "parse_jdf", lambda _: (blob, dic_1d))
    monkeypatch.setattr(reading, "sha256", lambda _: "synthetic_1d")
    monkeypatch.setattr(jeol, "read_bin_data", lambda d, r: raw_1d.reshape(-1))
    assert inspect_jdf("synthetic_1d.jdf")["digital_filter"]["delay_points"] == 19.6875
    assert read_jdf("synthetic_1d.jdf").summary["digital_filter"]["delay_points"] == 19.6875

    # Missing orders/factors records an error dict without aborting inspect_jdf or read_jdf.
    bad_blob = _param_blob(fields=(("orders", "2 28 73"),))
    dic_1d["header"]["param_length"] = len(bad_blob)
    monkeypatch.setattr(reading, "parse_jdf", lambda _: (bad_blob, dic_1d))
    assert "error" in inspect_jdf("synthetic_1d.jdf")["digital_filter"]
    assert "error" in read_jdf("synthetic_1d.jdf").summary["digital_filter"]

    # 2D heteronuclear modes also attach digital_filter via _summary.
    for kind in ("hsqc", "hmbc"):
        dic_2d, _, times = heteronuclear_input(monkeypatch, kind)
        raw_2d = times.tobytes() + blob
        dic_2d["header"].update(param_start=times.nbytes, param_length=len(blob))
        monkeypatch.setattr(reading, "parse_jdf", lambda _: (raw_2d, dic_2d))
        assert inspect_jdf("synthetic_2d.jdf")["digital_filter"]["delay_points"] == 19.6875
        assert read_jdf("synthetic_2d.jdf").summary["digital_filter"]["delay_points"] == 19.6875


def test_project_1d_exposes_digital_filter_metadata():
    path = ROOT / "RawSpectra/CL-000-092426-gammalactone_PROTON-2-1.jdf"
    if not path.exists():
        pytest.skip("Project raw spectrum absent")
    for summary in (inspect_jdf(path), read_jdf(path).summary):
        assert summary["digital_filter"]["delay_points"] == 19.6875


def test_summary_hashes_in_memory_raw_bytes_without_rereading_disk(monkeypatch):
    import hashlib
    blob = _param_blob()
    nx = 16
    raw_1d = np.zeros((2, nx), dtype=float)
    dic_1d = {
        "header": {
            "title": "Single-read hash",
            "data_dimension_number": 1,
            "data_points": [nx],
            "data_format": "one_d",
            "data_type": "float64",
            "endian": "little_endian",
            "data_axis_type": ["complex"],
            "units": [("none", 1, "second")],
            "data_offset_start": [0],
            "data_offset_stop": [nx - 1],
            "data_length": raw_1d.nbytes,
            "param_start": 0,
            "param_length": len(blob),
        },
        "parameters": {"x_domain": "Proton"},
    }
    expected_digest = hashlib.sha256(blob).hexdigest()
    monkeypatch.setattr(reading, "parse_jdf", lambda _: (blob, dic_1d))
    monkeypatch.setattr(reading, "sha256", lambda _: pytest.fail("sha256(path) must not be called when raw is provided"))
    monkeypatch.setattr(jeol, "read_bin_data", lambda d, r: raw_1d.reshape(-1))
    assert inspect_jdf("missing_on_disk.jdf")["source_sha256"] == expected_digest
    assert read_jdf("missing_on_disk.jdf").summary["source_sha256"] == expected_digest
    assert reading._summary("missing_on_disk.jdf", dic_1d, raw=blob)["source_sha256"] == expected_digest

    # Fallback to sha256(path) only when raw is omitted.
    monkeypatch.setattr(reading, "sha256", lambda _: "disk_fallback_digest")
    assert reading._summary("missing_on_disk.jdf", dic_1d)["source_sha256"] == "disk_fallback_digest"
