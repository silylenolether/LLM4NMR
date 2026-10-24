"""First-order line offsets and normalized intensities shared by both fitters."""
import numpy as np

# Number of coupling constants each pattern takes. q5 is coupling to two
# deuterons (1:2:3:2:1, residual MeOD/DMSO); quintet is four equivalent protons.
COUPLINGS = {"s": 0, "d": 1, "t": 1, "q": 1, "q5": 1, "quintet": 1, "dd": 2}


def line_pattern(kind, couplings):
    """Return offsets in the coupling units; callers validate supported patterns."""
    if kind == "s":
        return np.array([0.0]), np.array([1.0])
    if kind == "dd":
        a, b = couplings
        return np.array([-a-b, -a+b, a-b, a+b]) / 2, np.full(4, .25)
    patterns = {"d": ([-.5, .5], [1, 1]), "t": ([-1, 0, 1], [1, 2, 1]),
                "q": ([-1.5, -.5, .5, 1.5], [1, 3, 3, 1]),
                "q5": ([-2, -1, 0, 1, 2], [1, 2, 3, 2, 1]),
                "quintet": ([-2, -1, 0, 1, 2], [1, 4, 6, 4, 1])}
    offsets, weights = patterns[kind]
    weights = np.asarray(weights, dtype=float)
    return np.asarray(offsets) * couplings[0], weights / weights.sum()
