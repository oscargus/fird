"""Units at the boundary between specifications and normalized filter models."""

from enum import Enum
from math import isfinite
from numbers import Real


class _Unset(Enum):
    TOKEN = "unset"

    def __repr__(self) -> str:
        return "_UNSET"


_UNSET = _Unset.TOKEN
_PlotRate = float | None | _Unset


def _nyquist(fs: float | None) -> float:
    if fs is None:
        return 1.0
    if isinstance(fs, bool) or not isinstance(fs, Real) or not isfinite(fs) or fs <= 0:
        raise ValueError("fs must be positive and finite")
    return fs / 2


class _FrequencySpec:
    _fs: float | None = None

    @property
    def fs(self) -> float | None:
        """Return the specification's local sample rate, or None for Nyquist units."""
        return self._fs

    @property
    def _clock_fs(self) -> float | None:
        return self.fs
