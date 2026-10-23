import numpy as np
import pytest
from nmrtoolkit.models import Spectrum1D, Spectrum2D
from nmrtoolkit.storage import save_spectrum, load_spectrum, write_json


def test_axis_and_array_stay_paired_and_readonly():
    s = Spectrum1D([3, 2, 1], [30+1j, 20+2j, 10+3j], 500)
    assert s.real.tolist() == [10, 20, 30]
    assert s.imag.tolist() == [3, 2, 1]
    with pytest.raises(ValueError):
        s.signal[0] = 0


def test_roundtrip_and_no_overwrite(tmp_path):
    s = Spectrum1D([1, 2, 3], [1, 2j, 3+4j], 500, metadata={"source_sha256": "test"})
    path = tmp_path / "spectrum.npz"
    save_spectrum(path, s)
    r = load_spectrum(path)
    np.testing.assert_array_equal(s.signal, r.signal)
    assert r.metadata == s.metadata
    with pytest.raises(FileExistsError):
        save_spectrum(path, s)


def test_2d_axis_orientation_roundtrip(tmp_path):
    s = Spectrum2D([3, 2, 1], [100, 90], {"signed": [[1, 2, 3], [-1, -2, -3]]}, 500, 125, "1H", "13C")
    path = tmp_path / "hsqc.npz"
    save_spectrum(path, s)
    r = load_spectrum(path)
    np.testing.assert_array_equal(r.maps["signed"], [[-3, -2, -1], [3, 2, 1]])
    assert r.nucleus_y == "13C"


@pytest.mark.parametrize("axis,signal", [([1,1], [1,2]), ([1,2], [1]), ([1,np.nan],[1,2]), ([1,2],[1,np.inf])])
def test_invalid_data_rejected(axis, signal):
    with pytest.raises(ValueError):
        Spectrum1D(axis, signal, 500)


def test_json_refuses_overwrite(tmp_path):
    path = tmp_path / "settings.json"
    write_json(path, {"ok": True})
    with pytest.raises(FileExistsError):
        write_json(path, {"ok": False})
