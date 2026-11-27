"""First-order line offsets and normalized intensities shared by both fitters."""
from math import comb

import numpy as np


def _binomial(n):
    offsets = np.arange(n + 1, dtype=float) - 0.5 * n
    weights = np.array([comb(n, k) for k in range(n + 1)], dtype=float) / (1 << n)
    return offsets, weights


_PRIMITIVES = {
    "d": _binomial(1),
    "t": _binomial(2),
    "q": _binomial(3),
    "quintet": _binomial(4),
    "sextet": _binomial(5),
    "septet": _binomial(6),
    "d3": (np.array([-1.0, 0.0, 1.0]), np.full(3, 1.0 / 3.0)),
    "q5": (np.array([-2.0, -1.0, 0.0, 1.0, 2.0]), np.array([1.0, 2.0, 3.0, 2.0, 1.0]) / 9.0),
}

# Explicit factor registry. d3 is one spin-1 deuteron (1:1:1); q5 is two
# equivalent deuterons with a single J_HD (1:2:3:2:1, residual CHD2OD/DMSO-d5).
PATTERNS = {
    "s": (),
    "d": ("d",),
    "t": ("t",),
    "q": ("q",),
    "quintet": ("quintet",),
    "sextet": ("sextet",),
    "septet": ("septet",),
    "d3": ("d3",),
    "q5": ("q5",),
    "dd": ("d", "d"),
    "dt": ("d", "t"),
    "td": ("t", "d"),
    "tt": ("t", "t"),
    "ddd": ("d", "d", "d"),
    "dq": ("d", "q"),
    "qd": ("q", "d"),
}

MULTIPLICITIES = tuple(PATTERNS)
COUPLINGS = {kind: len(factors) for kind, factors in PATTERNS.items()}


def line_pattern(kind, couplings):
    """Return ascending offsets in coupling units and normalized line weights.

    Coupling order follows the letters in mixed patterns (e.g. dt, td, dq, qd).
    Coincident lines remain separate, with weights summing to 1.0.
    """
    if kind not in PATTERNS:
        raise ValueError(f"Unsupported multiplicity {kind!r}")
    factors = PATTERNS[kind]
    if len(couplings) != len(factors):
        raise ValueError(f"{kind!r} requires {len(factors)} coupling(s), got {len(couplings)}")
    offsets = np.array([0.0])
    weights = np.array([1.0])
    for factor, j_hz in zip(factors, couplings):
        sub_offsets, sub_weights = _PRIMITIVES[factor]
        offsets = (offsets[:, None] + sub_offsets * float(j_hz)).ravel()
        weights = (weights[:, None] * sub_weights).ravel()
    order = np.argsort(offsets, kind="stable")
    weights = weights[order]
    return offsets[order], weights / weights.sum()
