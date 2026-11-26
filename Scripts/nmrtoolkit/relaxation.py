"""Read the JEOL small-2D proton saturation-recovery acquisitions used here."""
import numpy as np
from nmrglue.fileio.bruker import reorder_submatrix
from nmrglue.fileio.jeol import read_bin_data

from .reading import parse_jdf


def read_saturation_recovery(path):
    """Return complex FIDs, the stored tau list in seconds and acquisition parameters.

    Rows retain their acquired order and relative amplitudes. Only the direct
    dimension is a Fourier dimension. This reader is specific to sat_recovery.jxp.
    """
    raw, record = parse_jdf(path)
    h, p = record["header"], record["parameters"]
    if (p.get("experiment") != "sat_recovery.jxp" or p.get("x_domain") != "Proton"
            or h["data_dimension_number"] != 2 or h["data_format"] != "small_two_d"
            or h["endian"] != "little_endian" or h["data_type"] != "float64"
            or h["data_axis_type"][:2] != ["complex", "real"] or h["submatrix_edge"] != 4
            or h["data_axis_titles"][1] != "tau_interval" or h["units"][1] != ("none", 1, "second")):
        raise ValueError("Expected a JEOL small-2D proton saturation-recovery time series")
    nx, ny = h["data_points"][:2]
    valid_x, valid_y = p["x_points"], p["y_points"]
    if (not 1 <= valid_x <= nx or not 1 <= valid_y <= ny or nx % 4 or ny % 4
            or h["data_offset_start"][:2] != [0, 0]
            or h["data_offset_stop"][:2] != [valid_x-1, valid_y-1]
            or h["data_length"] != 2*nx*ny*8 or h["list_length"][1] != ny*8):
        raise ValueError("Inconsistent saturation-recovery data dimensions or delay list")
    tau = np.frombuffer(raw, ">f8", valid_y, h["list_start"][1]).astype(float)
    if not np.isfinite(tau).all() or np.any(tau < 0):
        raise ValueError("Invalid recovery delays")
    sections = [reorder_submatrix(a, (ny, nx), (4, 4))
                for a in read_bin_data(record, raw).reshape(2, -1)]
    fid = sections[0] - 1j*sections[1]
    if not np.isfinite(fid).all() or np.any(fid[:, valid_x:]) or np.any(fid[valid_y:]):
        raise ValueError("Nonfinite saturation-recovery FID or nonzero padding")
    return fid[:valid_y, :valid_x], tau, p
