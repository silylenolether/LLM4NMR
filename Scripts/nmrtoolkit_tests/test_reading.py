from pathlib import Path
import json
import numpy as np
import pytest
from nmrglue.fileio import jeol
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


def test_project_cosy_padding_and_hsqc_rejection():
    path = ROOT/"RawSpectra/CL-024-092526-IntendedCrude2_COSY_NUS-2-1.jdf"
    hsqc = ROOT/"RawSpectra/CL-022-090926-2CrudeB_HSQC-2-1.jdf"
    if not path.exists() or not hsqc.exists():
        pytest.skip("Project raw spectrum absent")
    data = read_jdf(path)
    _, reference = jeol.read(path)
    assert data.signal.shape == (161, 2560)
    assert data.summary["padded_rows"] == 31
    assert len(data.indices) == 161 and data.original_grid == 320
    assert np.array_equal(data.signal, reference)
    assert inspect_jdf(hsqc)["mode"] == "unsupported_hsqc"
    with pytest.raises(ValueError, match="HSQC"):
        read_jdf(hsqc)
