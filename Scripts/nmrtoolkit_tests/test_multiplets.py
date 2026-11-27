"""First-order spin-1/2 and spin-1 multiplet patterns checked against spin states."""
from itertools import product

import numpy as np
import pytest

from nmrtoolkit._multiplets import COUPLINGS, MULTIPLICITIES, PATTERNS, line_pattern
from nmrtoolkit.measurements import fit_lineshape
from nmrtoolkit.models import Spectrum1D
from nmrtoolkit.processing import fit_complex_anchor

HALF = (-0.5, 0.5)
ONE = (-1.0, 0.0, 1.0)

# (input couplings, per-nucleus (spin_states, J) pairs, expected raw line count)
PATTERN_SPECS = {
    "s": ([], [], 1),
    "d": ([7.5], [(HALF, 7.5)], 2),
    "t": ([7.5], [(HALF, 7.5)] * 2, 3),
    "q": ([7.5], [(HALF, 7.5)] * 3, 4),
    "quintet": ([7.5], [(HALF, 7.5)] * 4, 5),
    "sextet": ([7.5], [(HALF, 7.5)] * 5, 6),
    "septet": ([7.5], [(HALF, 7.5)] * 6, 7),
    "d3": ([2.25], [(ONE, 2.25)], 3),
    "q5": ([2.25], [(ONE, 2.25)] * 2, 5),
    "dd": ([7.5, 3.25], [(HALF, 7.5), (HALF, 3.25)], 4),
    "dt": ([7.5, 3.25], [(HALF, 7.5), (HALF, 3.25), (HALF, 3.25)], 6),
    "td": ([7.5, 3.25], [(HALF, 7.5), (HALF, 7.5), (HALF, 3.25)], 6),
    "tt": ([7.5, 3.25], [(HALF, 7.5)] * 2 + [(HALF, 3.25)] * 2, 9),
    "ddd": ([7.5, 3.25, 1.25], [(HALF, 7.5), (HALF, 3.25), (HALF, 1.25)], 8),
    "dq": ([7.5, 3.25], [(HALF, 7.5)] + [(HALF, 3.25)] * 3, 8),
    "qd": ([7.5, 3.25], [(HALF, 7.5)] * 3 + [(HALF, 3.25)], 8),
}

SPINS = {"td": [7.5, 7.5, 2.25], "dt": [7.5, 2.25, 2.25],
         "tt": [7.5, 7.5, 2.25, 2.25]}


def spin_transitions(couplings):
    return np.array([sum(m * j for m, j in zip(state, couplings))
                     for state in product(HALF, repeat=len(couplings))])


def general_spin_transitions(spin_specs):
    states_per_spin = [states for states, _ in spin_specs]
    js = [j for _, j in spin_specs]
    return np.array([sum(m * j for m, j in zip(state, js))
                     for state in product(*states_per_spin)], dtype=float)


def combine_lines(offsets, weights):
    positions, indices = np.unique(offsets, return_inverse=True)
    return positions, np.bincount(indices, weights=weights)


def test_multiplicities_order_and_coupling_counts():
    expected_order = (
        "s", "d", "t", "q", "quintet", "sextet", "septet",
        "d3", "q5", "dd", "dt", "td", "tt", "ddd", "dq", "qd",
    )
    assert MULTIPLICITIES == expected_order
    assert tuple(PATTERNS) == expected_order
    assert tuple(PATTERN_SPECS) == expected_order
    assert COUPLINGS == {
        "s": 0,
        "d": 1, "t": 1, "q": 1, "quintet": 1, "sextet": 1, "septet": 1,
        "d3": 1, "q5": 1,
        "dd": 2, "dt": 2, "td": 2, "tt": 2, "dq": 2, "qd": 2,
        "ddd": 3,
    }


@pytest.mark.parametrize("kind", MULTIPLICITIES)
def test_all_patterns_match_independent_spin_enumeration(kind):
    couplings, spin_specs, expected_lines = PATTERN_SPECS[kind]
    transitions = general_spin_transitions(spin_specs)
    expected, counts = np.unique(transitions, return_counts=True)
    offsets, weights = line_pattern(kind, couplings)
    assert len(offsets) == len(weights) == expected_lines
    assert np.all(np.diff(offsets) >= 0)
    assert np.all(weights > 0) and weights.sum() == pytest.approx(1.0, abs=1e-15)
    positions, populations = combine_lines(offsets, weights)
    np.testing.assert_allclose(positions, expected, rtol=0, atol=1e-15)
    np.testing.assert_allclose(populations, counts / len(transitions), rtol=0, atol=1e-15)


def test_dd_sorted_ascending_regardless_of_coupling_order():
    asc = line_pattern("dd", [2.25, 7.5])
    desc = line_pattern("dd", [7.5, 2.25])
    assert np.all(np.diff(asc[0]) > 0)
    np.testing.assert_array_equal(asc[0], [-4.875, -2.625, 2.625, 4.875])
    np.testing.assert_array_equal(asc[0], desc[0])
    np.testing.assert_array_equal(asc[1], desc[1])
    np.testing.assert_array_equal(asc[1], np.full(4, 0.25))


@pytest.mark.parametrize(("first_kind", "second_kind"), [("td", "dt"), ("qd", "dq")])
def test_mixed_pattern_coupling_order_follows_letters(first_kind, second_kind):
    first = line_pattern(first_kind, [7.5, 2.25])
    swapped_second = line_pattern(second_kind, [2.25, 7.5])
    for arr_a, arr_b in zip(first, swapped_second):
        np.testing.assert_array_equal(arr_a, arr_b)
    assert not np.array_equal(first[0], line_pattern(second_kind, [7.5, 2.25])[0])


def test_coincident_lines_retained_separately_and_sum_correctly():
    # J1 == J2 on dd -> 4 retained lines collapsing to 1:2:1 triplet
    dd_off, dd_w = line_pattern("dd", [5.0, 5.0])
    assert len(dd_off) == 4 and dd_w.sum() == pytest.approx(1.0, abs=1e-15)
    np.testing.assert_array_equal(dd_off, [-5.0, 0.0, 0.0, 5.0])
    pos, pop = combine_lines(dd_off, dd_w)
    np.testing.assert_array_equal(pos, [-5.0, 0.0, 5.0])
    np.testing.assert_array_equal(pop, [0.25, 0.5, 0.25])

    # J1 == J2 on tt -> 9 retained lines collapsing to 1:4:6:4:1 quintet
    tt_off, tt_w = line_pattern("tt", [5.0, 5.0])
    assert len(tt_off) == 9 and tt_w.sum() == pytest.approx(1.0, abs=1e-15)
    pos, pop = combine_lines(tt_off, tt_w)
    np.testing.assert_array_equal(pos, [-10.0, -5.0, 0.0, 5.0, 10.0])
    np.testing.assert_array_equal(pop, np.array([1, 4, 6, 4, 1]) / 16)

    # J1 == 2 * J2 on dt -> 6 retained lines with coincident pair at 0 Hz
    dt_off, dt_w = line_pattern("dt", [10.0, 5.0])
    assert len(dt_off) == 6 and dt_w.sum() == pytest.approx(1.0, abs=1e-15)
    np.testing.assert_array_equal(dt_off, [-10.0, -5.0, 0.0, 0.0, 5.0, 10.0])
    pos, pop = combine_lines(dt_off, dt_w)
    np.testing.assert_array_equal(pos, [-10.0, -5.0, 0.0, 5.0, 10.0])
    np.testing.assert_array_equal(pop, [0.125, 0.25, 0.25, 0.25, 0.125])

    # J1 == 2 * J2 on td -> 6 retained lines, check J2 == 2 * J1 coincidence too
    td_off, td_w = line_pattern("td", [5.0, 10.0])
    assert len(td_off) == 6 and td_w.sum() == pytest.approx(1.0, abs=1e-15)
    np.testing.assert_array_equal(td_off, [-10.0, -5.0, 0.0, 0.0, 5.0, 10.0])


def test_line_pattern_rejects_unknown_kind_and_wrong_coupling_count():
    with pytest.raises(ValueError, match="Unsupported multiplicity"):
        line_pattern("octet", [7.0])
    with pytest.raises(ValueError, match="requires 1 coupling"):
        line_pattern("q5", [1.7, 1.7])
    with pytest.raises(ValueError, match="requires 3 coupling"):
        line_pattern("ddd", [7.0, 3.0])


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
