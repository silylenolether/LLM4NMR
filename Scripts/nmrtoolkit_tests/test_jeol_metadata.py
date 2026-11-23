"""Portable checks of raw parameter parsing and the FIR delay calculation."""
import struct
import pytest

from nmrtoolkit.jeol_metadata import (raw_string_parameters,
                                    fir_group_delay_points,
                                    digital_filter_metadata)


def records(endian="<", fields=(("orders", "2 28 73"), ("factors", "4  2"))):
    out = bytearray(struct.pack(endian + "4I", 64, 0, len(fields) - 1, 64 * len(fields)))
    for name, value in fields:
        record = bytearray(64)
        record[16:32] = value.encode().ljust(16, b" ")
        record[32:36] = struct.pack(endian + "I", 0)
        record[36:64] = name.encode().ljust(28, b" ")
        out.extend(record)
    return bytes(out), {"param_start": 0, "param_length": len(out),
                        "endian": "little_endian" if endian == "<" else "big_endian"}


@pytest.mark.parametrize("endian", ["<", ">"])
def test_preserve_filter_list_spaces_and_last_inclusive_record(endian):
    raw, header = records(endian)
    assert raw_string_parameters(raw, header) == {"orders": "2 28 73", "factors": "4  2"}
    assert digital_filter_metadata(raw, header)["delay_points"] == 19.6875


def test_filter_delay_known_cascade_and_single_stage():
    # Independent hand calculation: 27/(2*4*2) + 72/(2*2).
    assert fir_group_delay_points("2 28 73", "4 2") == 27 / 16 + 18
    assert fir_group_delay_points("1 11", "5") == 1


@pytest.mark.parametrize("orders,factors", [
    ("22873", "42"), ("2 28 73", "4"), ("3 28 73", "4 2"),
    ("2 28 73", "4 0"), ("2 28.0 73", "4 2"), ("", "4 2"),
])
def test_ambiguous_or_invalid_filter_lists_fail(orders, factors):
    with pytest.raises(ValueError):
        fir_group_delay_points(orders, factors)


def test_missing_duplicate_nonstring_and_truncated_parameters_fail():
    raw, header = records(fields=(("orders", "2 28 73"),))
    with pytest.raises(ValueError, match="requires"):
        digital_filter_metadata(raw, header)
    raw, header = records(fields=(("orders", "2 28 73"), ("orders", "2 28 73")))
    with pytest.raises(ValueError, match="Duplicate"):
        raw_string_parameters(raw, header)
    raw, header = records()
    altered = bytearray(raw)
    struct.pack_into("<I", altered, 16 + 32, 1)
    with pytest.raises(ValueError, match="string"):
        raw_string_parameters(altered, header)
    with pytest.raises(ValueError, match="truncated"):
        raw_string_parameters(raw[:-1], header)
    altered = bytearray(raw)
    struct.pack_into("<I", altered, 8, 3)
    with pytest.raises(ValueError, match="record"):
        raw_string_parameters(altered, header)
