"""Units at the boundary between specifications and normalized filter models."""

from enum import Enum
from math import isfinite
from numbers import Real

import numpy as np
import numpy.typing as npt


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


def _sample_indices(
    grid: np.ndarray, samples: np.ndarray | None, *, allow_missing: bool = False
) -> np.ndarray:
    if samples is None:
        raise ValueError("sampled targets require unambiguous design samples")
    if np.array_equal(grid, samples):
        return np.arange(grid.size)
    indices = {}
    for i, frequency in enumerate(samples):
        indices[frequency] = -1 if frequency in indices else i
    result = np.array([indices.get(f, -1) for f in grid], dtype=int)
    if not allow_missing and np.any(result < 0):
        raise ValueError("sampled targets require unambiguous design samples")
    return result


def _sampled_weights(
    grid: np.ndarray,
    samples: np.ndarray | None,
    weights: np.ndarray,
    delays: np.ndarray | None = None,
    delay_samples: np.ndarray | None = None,
) -> npt.ArrayLike:
    if np.all(weights == weights.flat[0]):
        return weights.flat[0]
    rows = _sample_indices(grid, samples)
    if delays is None:
        return weights[rows]
    return weights[np.ix_(rows, _sample_indices(delays, delay_samples))]


class _FrequencySpec:
    _fs: float | None = None

    def _error_weights(
        self, grid: np.ndarray, delays: np.ndarray | None
    ) -> npt.ArrayLike:
        weights = np.asarray(getattr(self, "weights", 1.0))
        return _sampled_weights(
            grid,
            getattr(self, "frequencies", None),
            weights,
            delays,
            getattr(self, "delays", None),
        )

    @property
    def fs(self) -> float | None:
        """Return the specification's local sample rate, or None for Nyquist units."""
        return self._fs

    @property
    def _clock_fs(self) -> float | None:
        return self.fs
