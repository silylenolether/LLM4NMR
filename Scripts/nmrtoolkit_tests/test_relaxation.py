from pathlib import Path

import numpy as np
import pytest

from nmrtoolkit.relaxation import read_saturation_recovery


RAW = Path(__file__).resolve().parents[2] / "RawSpectra"


@pytest.mark.parametrize(("sample", "peak"), [
    ("TwoStandardSameTube", 22.9446941),
    ("42CrudeSameTube", 100.9344675),
    ("46-45mM-A2SameTube", 146.4113872),
])
def test_recovery_tile_order_matches_direct_decode(sample, peak):
    path = RAW / f"CL-000-112326-{sample}_sat_recovery-1-1.jdf"
    if not path.exists():
        pytest.skip("Archived recovery FID absent")
    fid, delays, p = read_saturation_recovery(path)
    assert fid.shape == (8, 25909)
    np.testing.assert_allclose(delays, [.1, .24298, .59038, 1.4345, 3.48553, 8.46907, 20.57799, 50])
    assert np.max(np.abs(fid)) == pytest.approx(peak, rel=1e-7)
    assert p["scans"] == 4 and p["x_domain"] == "Proton"
    # Read a point from each stored quadrature using the documented 4x4 tile layout.
    from nmrtoolkit.reading import parse_jdf
    raw, record = parse_jdf(path)
    h = record["header"]
    nx, ny = h["data_points"][:2]
    planes = np.frombuffer(raw, "<f8", count=2*nx*ny, offset=h["data_start"]).reshape(2,-1)
    for row, point in [(0, 20), (3, 128), (4, 21), (7, 1305)]:
        tile = (row//4)*(nx//4) + point//4
        index = 16*tile + 4*(row%4) + point%4
        assert fid[row,point] == planes[0,index] - 1j*planes[1,index]


def test_single_pulse_is_not_a_recovery_array():
    path = RAW / "CL-042-110826-CrudeQuantAllMaterial_PROTON-2-1.jdf"
    if not path.exists():
        pytest.skip("Archived single-pulse FID absent")
    with pytest.raises(ValueError, match="saturation-recovery"):
        read_saturation_recovery(path)
