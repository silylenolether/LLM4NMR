"""Spectrum containers. Axes are stored ascending; plots display descending ppm."""
from dataclasses import dataclass, field
from typing import Any
import numpy as np


def _axis(values, name):
    a = np.array(values, dtype=float, copy=True)
    if a.ndim != 1 or a.size < 2 or not np.isfinite(a).all():
        raise ValueError(f"{name} must contain at least two finite coordinates")
    d = np.diff(a)
    if not (np.all(d > 0) or np.all(d < 0)):
        raise ValueError(f"{name} must be strictly monotonic")
    reverse = bool(d[0] < 0)
    return a[::-1].copy() if reverse else a, reverse


@dataclass
class Spectrum1D:
    ppm: np.ndarray
    signal: np.ndarray
    obs_mhz: float
    nucleus: str = "1H"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        self.ppm, reverse = _axis(self.ppm, "ppm")
        self.signal = np.array(self.signal, dtype=complex, copy=True)
        if self.signal.shape != self.ppm.shape or not np.isfinite(self.signal).all():
            raise ValueError("Signal must be finite and match the ppm axis")
        if not np.isfinite(self.obs_mhz) or self.obs_mhz <= 0:
            raise ValueError("Observation frequency must be positive MHz")
        if reverse:
            self.signal = self.signal[::-1].copy()
        self.ppm.flags.writeable = self.signal.flags.writeable = False

    @property
    def real(self):
        return self.signal.real

    @property
    def imag(self):
        return self.signal.imag


@dataclass
class Spectrum2D:
    ppm_x: np.ndarray
    ppm_y: np.ndarray
    maps: dict[str, np.ndarray]
    obs_mhz_x: float
    obs_mhz_y: float
    nucleus_x: str = "1H"
    nucleus_y: str = "1H"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        self.ppm_x, rx = _axis(self.ppm_x, "F2 ppm")
        self.ppm_y, ry = _axis(self.ppm_y, "F1 ppm")
        if not self.maps:
            raise ValueError("At least one 2D map is required")
        clean = {}
        for name, values in self.maps.items():
            a = np.array(values, dtype=float, copy=True)
            if a.shape != (len(self.ppm_y), len(self.ppm_x)) or not np.isfinite(a).all():
                raise ValueError(f"Map {name!r} must be finite with rows=F1, columns=F2")
            if rx:
                a = a[:, ::-1]
            if ry:
                a = a[::-1, :]
            a = np.ascontiguousarray(a)
            a.flags.writeable = False
            clean[name] = a
        self.maps = clean
        for frequency in [self.obs_mhz_x, self.obs_mhz_y]:
            if not np.isfinite(frequency) or frequency <= 0:
                raise ValueError("Observation frequencies must be positive MHz")
        self.ppm_x.flags.writeable = self.ppm_y.flags.writeable = False
