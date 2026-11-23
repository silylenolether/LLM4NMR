import json

import numpy as np
import pytest

from nmrtoolkit.correlations import region_maxima, strip_profile, measure_correlations
from nmrtoolkit.models import Spectrum1D, Spectrum2D


def example(descending=False):
    proton = np.array([1., 2., 3., 4., 5.])
    carbon = np.array([10., 20., 30., 40., 50.])
    combined = np.zeros((5, 5))
    combined[2, 2], combined[1, 1] = 9., -12.
    echo0 = np.zeros((5, 5))
    echo0[2, 2] = 15.
    echo1 = np.zeros((5, 5))
    echo1[3, 3] = 8.
    maps = {"sensitive": combined, "echo0_sensitive": echo0, "echo1_sensitive": echo1}
    if descending:
        proton, carbon = proton[::-1], carbon[::-1]
        maps = {name: values[::-1, ::-1] for name, values in maps.items()}
    return Spectrum2D(proton, carbon, maps, 500., 125., "1H", "13C")


@pytest.mark.parametrize("descending", [False, True])
def test_box_maxima_keep_axes_sign_and_echo_disagreement(descending):
    spectrum = example(descending)
    found = region_maxima(spectrum, [4.1, 1.9], [41., 19.])
    combined = found["sensitive"]
    assert (combined["proton_ppm"], combined["carbon_ppm"], combined["intensity"]) == (3., 30., 9.)
    assert not combined["on_boundary"]
    assert combined["proton_region"] == [1.9, 4.1]
    assert combined["selected_proton_region"] == [2., 4.]
    assert combined["selected_carbon_region"] == [20., 40.]
    assert combined["sample_shape"] == [3, 3]
    assert found["echo0_sensitive"]["proton_ppm"] == 3.
    assert found["echo1_sensitive"]["proton_ppm"] == 4.
    assert found["echo1_sensitive"]["on_boundary"]
    negative = region_maxima(spectrum, [1.9, 4.1], [19., 41.],
                             map_names=["sensitive"], absolute=True)["sensitive"]
    assert (negative["proton_ppm"], negative["carbon_ppm"], negative["intensity"]) == (2., 20., -12.)
    assert negative["selection"] == "absolute_maximum"


@pytest.mark.parametrize("descending", [False, True])
def test_strip_directions_reductions_and_sample_support(descending):
    spectrum = example(descending)
    carbon = strip_profile(spectrum, [3.1, 1.9], along="carbon", reduction="max")
    assert carbon["axis_ppm"] == [10., 20., 30., 40., 50.]
    assert carbon["values"] == [0., 0., 9., 0., 0.]
    assert carbon["selected_region"] == [2., 3.]
    assert carbon["selected_points"] == 2 and carbon["selection_axis"] == "proton"
    proton = strip_profile(spectrum, [19., 31.], along="proton", reduction="sum")
    assert proton["axis_ppm"] == [1., 2., 3., 4., 5.]
    assert proton["values"] == [0., -12., 9., 0., 0.]
    assert proton["selected_points"] == 2 and proton["selection_axis"] == "carbon"
    single = strip_profile(spectrum, [1.9, 2.1])
    assert single["values"][1] == -12.  # Signed max of a one-column strip.


def test_named_measurements_are_json_ready_and_do_not_change_sources():
    spectrum = example()
    arrays = [spectrum.ppm_x, spectrum.ppm_y, *spectrum.maps.values()]
    original = [a.copy() for a in arrays]
    settings = {"regions": [dict(label="candidate box", proton_region=[1.9, 4.1],
                                 carbon_region=[19., 41.])],
                "profiles": [dict(label="carbon search", region=[1.9, 3.1]),
                             dict(label="echo proton search", region=[19., 41.],
                                  along="proton", map_name="echo1_sensitive")]}
    original_settings = json.loads(json.dumps(settings))
    result = measure_correlations(spectrum, settings)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert result["regions"][0]["label"] == "candidate box"
    assert result["profiles"][1]["values"] == [0., 0., 0., 8., 0.]
    result["profiles"][0]["values"][0] = 999.
    result["regions"][0]["maps"]["sensitive"]["proton_region"][0] = -999.
    assert settings == original_settings
    for expected, actual in zip(original, arrays):
        np.testing.assert_array_equal(actual, expected)
        assert not actual.flags.writeable


def test_edited_maps_default_to_signed_extrema_and_preserve_explicit_choices():
    spectrum = example()
    spectrum.metadata["map_kinds"] = {"sensitive": "signed absorption"}
    found = region_maxima(spectrum, [1.9, 4.1], [19., 41.])
    assert found["sensitive"]["intensity"] == -12.
    assert found["echo0_sensitive"]["selection"] == "maximum"
    assert region_maxima(spectrum, [1.9, 4.1], [19., 41.], absolute=False)["sensitive"]["intensity"] == 9.
    for along, region in [("carbon", [1.9, 3.1]), ("proton", [19., 31.])]:
        profile = strip_profile(spectrum, region, along=along)
        assert profile["reduction"] == "absmax"
        assert profile["values"] == [0., -12., 9., 0., 0.]
        assert profile["selected_points"] == 2
        assert strip_profile(spectrum, region, along=along, reduction="max")["values"][1] == 0.


@pytest.mark.parametrize("region, message", [
    ([0., 3.], "within"), ([2., 6.], "within"), ([2., 2.], "positive width"),
    ([np.nan, 3.], "finite"), ([2., np.inf], "finite"), ([2.], "finite"),
    ([2.1, 2.9], "no sampled"),
])
def test_invalid_or_unsampled_regions_fail(region, message):
    with pytest.raises(ValueError, match=message):
        strip_profile(example(), region)
    with pytest.raises(ValueError, match=message):
        region_maxima(example(), region, [19., 41.])


@pytest.mark.parametrize("kwargs", [
    {"map_names": []}, {"map_names": "sensitive"}, {"map_names": ["unknown"]},
    {"map_names": ["sensitive", "sensitive"]}, {"absolute": "yes"},
])
def test_bad_map_selection_is_explicit(kwargs):
    with pytest.raises(ValueError):
        region_maxima(example(), [1., 5.], [10., 50.], **kwargs)


@pytest.mark.parametrize("settings", [
    {"unexpected": True}, {"regions": {}}, {"profiles": [{"label": "missing"}]},
    {"profiles": [{"label": "", "region": [1., 2.]}]},
    {"profiles": [{"label": "a", "region": [1., 2.], "along": "both"}]},
    {"profiles": [{"label": "a", "region": [1., 2.], "reduction": "mean"}]},
    {"profiles": [{"label": "a", "region": [1., 2.], "guess": True}]},
    {"profiles": [{"label": "a", "region": [1., 2.]}] * 2},
])
def test_bad_measurement_recipe_is_rejected(settings):
    with pytest.raises(ValueError):
        measure_correlations(example(), settings)


def test_wrong_spectrum_or_nuclei_fail():
    with pytest.raises(TypeError, match="Spectrum2D"):
        measure_correlations(Spectrum1D([1., 2.], [1., 2.], 500.), {})
    cosy = Spectrum2D([1., 2.], [1., 2.], {"sensitive": np.ones((2, 2))}, 500., 500.)
    with pytest.raises(ValueError, match="carbon F1"):
        strip_profile(cosy, [1., 2.])
