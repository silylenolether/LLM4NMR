"""Small JEOL metadata helpers needed for phase-sensitive processing.

nmrglue 0.12 removes interior spaces in JDF strings. That collapses the FIR
lists ``2 28 73`` and ``4 2`` into ambiguous numbers. Read these fields from
their bounded parameter records instead. See Docs/nmrtoolkit/HSQC_THEORY.md for sources.
"""
import re
import struct
import numpy as np


def raw_string_parameters(raw, header, names=("orders", "factors")):
    """Read selected JDF string fields, preserving separators inside values.

    ``raw`` and ``header`` come from reading.parse_jdf. Parameter indices are
    inclusive; the final record can contain a requested value.
    """
    start, length = int(header["param_start"]), int(header["param_length"])
    if start < 0 or length < 16 or start + length > len(raw):
        raise ValueError("JDF parameter section is truncated or has invalid bounds")
    endian = {"little_endian": "<", "big_endian": ">"}.get(header["endian"])
    if endian is None:
        raise ValueError("Unsupported JDF parameter byte order")
    size, low, high, total = struct.unpack_from(endian + "4I", raw, start)
    count = high - low + 1
    if size != 64 or count < 1 or total != count * size or 16 + total > length:
        raise ValueError("Invalid JDF parameter record size, indices or total length")
    wanted = set(names)
    result = {}
    for i in range(count):
        at = start + 16 + i * size
        name = raw[at + 36:at + 64].decode("ascii").strip("\x00 ").lower()
        if name not in wanted:
            continue
        if name in result:
            raise ValueError(f"Duplicate JDF parameter: {name}")
        if struct.unpack_from(endian + "I", raw, at + 32)[0] != 0:
            raise ValueError(f"JDF {name} must be a string parameter")
        result[name] = raw[at + 16:at + 32].decode("ascii").strip("\x00 ")
    return result


def _integer_list(value, label):
    if not isinstance(value, str) or not re.fullmatch(r"\s*\d+(?:\s+\d+)*\s*", value):
        raise ValueError(f"JEOL {label} must be a whitespace-separated positive integer list")
    values = [int(item) for item in value.split()]
    if any(item < 1 for item in values):
        raise ValueError(f"JEOL {label} entries must be positive")
    return values


def fir_group_delay_points(orders, factors):
    """Return the FIR cascade delay in final output dwell periods.

    JEOL's orders string starts with the stage count, then the stage lengths.
    A length L symmetric FIR delays (L-1)/2 input samples. Dividing each stage
    by its own and all later decimation factors puts every delay on the final
    dwell grid. This follows ssNake's getJEOLdFilter; it excludes acquisition,
    pulse and analog-filter phase terms.
    """
    order = _integer_list(orders, "orders")
    factor = _integer_list(factors, "factors")
    if len(order) != len(factor) + 1 or order[0] != len(factor):
        raise ValueError("JEOL FIR stage count, orders and factors disagree")
    product, delay = 1, 0.0
    for length, decimation in zip(reversed(order[1:]), reversed(factor)):
        product *= decimation
        delay += (length - 1) / (2 * product)
    return delay


def digital_filter_metadata(raw, header):
    """Return preserved FIR strings and their delay; fail if either is absent."""
    fields = raw_string_parameters(raw, header)
    if set(fields) != {"orders", "factors"}:
        raise ValueError("JEOL FIR delay requires raw orders and factors metadata")
    return {**fields, "delay_points": fir_group_delay_points(**fields),
            "basis": "Symmetric FIR stage delays divided by downstream decimation factors; excludes acquisition and pulse phase"}


def fir_correction(parameters, record):
    """Validate active JEOL FIR metadata and return skip and carrier-pivoted p1."""
    if (not isinstance(parameters, dict)
            or parameters.get("digital_filter") != "TRUE"
            or parameters.get("digital_filter_status") != "Np"):
        raise ValueError("Automatic FIR compensation requires active digital_filter=TRUE and audited status Np")
    if not isinstance(record, dict) or "error" in record:
        detail = f": {record['error']}" if isinstance(record, dict) and "error" in record else ""
        raise ValueError(f"Automatic FIR compensation requires valid raw FIR delay metadata{detail}")
    delay = record.get("delay_points")
    if (isinstance(delay, (bool, np.bool_))
            or not isinstance(delay, (int, float, np.number))
            or not np.isfinite(delay)
            or delay < 0):
        raise ValueError("Automatic FIR compensation requires finite nonnegative FIR delay_points")
    delay = float(delay)
    skip = int(np.ceil(delay))
    return {
        "delay_points": delay,
        "skip": skip,
        "p1_deg": float(360.0 * (delay - skip)),
    }
