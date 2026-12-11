"""Shared CIC compensation band specifications."""

from numbers import Integral
from typing import Literal

import numpy as np

from fird._frequency import _nyquist
from fird._specification import _real_array


def _positive_integer(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


class _CICBands:
    def __init__(
        self,
        decimation: int,
        stages: int,
        differential_delay: int,
        *,
        passband: tuple[float, float] | None,
        stopband: tuple[float, float] | None,
        stopband_response: Literal["compensator", "cascade"],
        pass_value: float | None,
        stop_value: float,
        fs: float | None = None,
    ) -> None:
        for value, name in (
            (decimation, "decimation"),
            (stages, "stages"),
            (differential_delay, "differential_delay"),
        ):
            _positive_integer(value, name)
        if stopband_response not in ("compensator", "cascade"):
            raise ValueError("stopband_response must be 'compensator' or 'cascade'")
        self.decimation = decimation
        self.stages = stages
        self.delay = differential_delay
        self.bands = []
        for band, desired, cascade, value in (
            (passband, 1, True, pass_value),
            (stopband, 0, stopband_response == "cascade", stop_value),
        ):
            if band is None:
                continue
            edges = _real_array(band, "band") / _nyquist(fs)
            if edges.shape != (2,) or not 0 <= edges[0] < edges[1] <= 1:
                raise ValueError("bands must be positive-width intervals within [0, 1]")
            if self.bands and edges[0] < self.bands[-1][0][1]:
                raise ValueError("bands must be ordered and nonoverlapping")
            if value is None or not np.isfinite(value) or value < 0:
                raise ValueError(
                    "each specified band needs a finite nonnegative weight or bound"
                )
            self.bands.append((tuple(edges), desired, cascade, value))
        if not self.bands:
            raise ValueError("specify a passband or stopband")

    def response(self, f: np.ndarray | float) -> np.ndarray | float:
        return (
            np.sinc(self.delay * f / 2) / np.sinc(f / (2 * self.decimation))
        ) ** self.stages

    def samples(self, points: int, *, objective: bool) -> tuple[np.ndarray, ...]:
        _positive_integer(points, "points")
        if points < 2:
            raise ValueError("points must be at least two")
        rows = []
        for (lower, upper), desired, cascade, value in self.bands:
            if objective and value == 0:
                continue
            f = np.linspace(lower, upper, points)
            rows.append(
                (
                    f,
                    np.full(points, desired),
                    np.full(points, value),
                    self.response(f) if cascade else np.ones(points),
                )
            )
        if not rows:
            raise ValueError(
                "at least one active objective band needs a positive weight"
            )
        return tuple(np.concatenate(column) for column in zip(*rows, strict=True))
