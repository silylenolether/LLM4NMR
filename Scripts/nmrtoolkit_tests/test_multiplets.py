"""First-order mixed patterns checked against independent spin populations."""
from itertools import product

import numpy as np
import pytest

from nmrtoolkit._multiplets import COUPLINGS, line_pattern
from nmrtoolkit.measurements import fit_lineshape
from nmrtoolkit.models import Spectrum1D
from nmrtoolkit.processing import fit_complex_anchor


SPINS = {"td": [7.5, 7.5, 2.25], "dt": [7.5, 2.25, 2.25],
         "tt": [7.5, 7.5, 2.25, 2.25]}


def spin_transitions(couplings):
    return np.array([sum(m * j for m, j in zip(state, couplings))
                     for state in product((-.5, .5), repeat=len(couplings))])


def combine_lines(offsets, weights):
    positions, indices = np.unique(offsets, return_inverse=True)
    return positions, np.bincount(indices, weights=weights)


@pytest.mark.parametrize("kind", SPINS)
def test_mixed_patterns_match_independent_spin_populations(kind):
    transitions = spin_transitions(SPINS[kind])
    expected, counts = np.unique(transitions, return_counts=True)
    offsets, weights = line_pattern(kind, [7.5, 2.25])
    assert COUPLINGS[kind] == 2
    assert np.all(np.diff(offsets) >= 0)
    assert np.all(weights > 0) and weights.sum() == pytest.approx(1)
    positions, populations = combine_lines(offsets, weights)
    np.testing.assert_allclose(positions, expected)
    np.testing.assert_allclose(populations, counts / len(transitions))


def test_td_dt_coupling_order_follows_letters():
    td = line_pattern("td", [7.5, 2.25])
    swapped_dt = line_pattern("dt", [2.25, 7.5])
    for first, second in zip(td, swapped_dt):
        np.testing.assert_array_equal(first, second)
    assert not np.array_equal(td[0], line_pattern("dt", [7.5, 2.25])[0])


def test_equal_tt_couplings_collapse_to_binomial_quintet():
    positions, populations = combine_lines(*line_pattern("tt", [5., 5.]))
    np.testing.assert_array_equal(positions, [-10., -5., 0., 5., 10.])
    np.testing.assert_array_equal(populations, np.array([1, 4, 6, 4, 1]) / 16)


@pytest.mark.parametrize("kind", SPINS)
@pytest.mark.parametrize("couplings", [[], [7.5], [7.5, 2.25, 1.], [7.5, 0.]])
def test_mixed_fits_require_two_positive_couplings(kind, couplings):
    x = np.linspace(1.9, 2.1, 1001)
    with pytest.raises(ValueError, match="2 positive j_hz"):
        fit_lineshape(Spectrum1D(x, np.ones_like(x), 500), {
            "region": [1.92, 2.08], "components": [{"label": kind, "center_ppm": 2.,
            "multiplicity": kind, "j_hz": couplings}]})
    with pytest.raises(ValueError, match="2 positive j_hz"):
        fit_complex_anchor(x, np.ones_like(x, dtype=complex), 500,
                           {"center": 2., "width": .08, "kind": kind, "j_hz": couplings})


@pytest.mark.parametrize("kind", SPINS)
def test_real_fit_recovers_mixed_pattern_area_width_and_couplings(kind):
    x = np.linspace(1.85, 2.15, 3001)
    center, area, width, obs = 2.013, 1.7, 1.2, 500.
    gamma = width / (2 * obs)
    transitions = spin_transitions(SPINS[kind]) / obs
    y = .2 + .4 * (x - 2)
    y += sum(area / len(transitions) * gamma / (np.pi * ((x - center - d)**2 + gamma**2))
             for d in transitions)
    fit = fit_lineshape(Spectrum1D(x, y, obs), {"region": [1.92, 2.1],
        "components": [{"label": kind, "shape": "lorentzian", "center_ppm": 2.012, "multiplicity": kind,
                        "j_hz": [7.1, 2.], "j_bounds_hz": [[6., 9.], [1., 4.]],
                        "fwhm_hz": 1., "area": 1.5}]})
    component = fit["components"][0]
    assert fit["converged"] and not fit["warnings"]
    assert fit["rms"] < 1e-7
    assert component["center_ppm"] == pytest.approx(center, abs=1e-7)
    assert component["area"] == pytest.approx(area, rel=1e-5)
    assert component["fwhm_hz"] == pytest.approx(width, rel=1e-4)
    assert component["j_hz"] == pytest.approx([7.5, 2.25], abs=1e-4)


@pytest.mark.parametrize("kind", SPINS)
def test_complex_anchor_recovers_mixed_pattern_phase_and_area(kind):
    x = np.linspace(1.85, 2.15, 3001)
    center, area, width, obs, phase = 2.013, 1.7, 1.2, 500., .4
    gamma = width / (2 * obs)
    transitions = spin_transitions(SPINS[kind]) / obs
    z = sum(area / len(transitions) / (np.pi * (gamma + 1j * (x - center - d)))
            for d in transitions) * np.exp(1j * phase) + .2 + .1j
    fit, _ = fit_complex_anchor(x, z, obs, {"center": 2.012, "width": .08,
        "kind": kind, "j_hz": [7.1, 2.], "gamma_ppm": .001})
    assert fit["normalized_rms"] < 1e-7
    assert fit["center"] == pytest.approx(center, abs=1e-7)
    assert fit["area"] == pytest.approx(area, rel=1e-5)
    assert fit["linewidth_hz"] == pytest.approx(width, rel=1e-4)
    assert fit["phase_rad"] == pytest.approx(phase, abs=1e-5)
    assert fit["j_hz"] == pytest.approx([7.5, 2.25], abs=1e-4)
