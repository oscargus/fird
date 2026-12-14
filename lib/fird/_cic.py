"""Shared CIC compensation band specifications."""

from functools import partial
from numbers import Integral
from typing import Literal

import numpy as np

from fird._frequency import _nyquist
from fird._specification import _real_array, _SampledAmplitudeTarget


def _positive_integer(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _cic_bands(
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
    objective: bool = False,
) -> list[tuple[tuple[float, float], int, float]]:
    for value, name in (
        (decimation, "decimation"),
        (stages, "stages"),
        (differential_delay, "differential_delay"),
    ):
        _positive_integer(value, name)
    if stopband_response not in ("compensator", "cascade"):
        raise ValueError("stopband_response must be 'compensator' or 'cascade'")
    bands = []
    for band, desired, value in (
        (passband, 1, pass_value),
        (stopband, 0, stop_value),
    ):
        if band is None:
            continue
        edges = _real_array(band, "band") / _nyquist(fs)
        if edges.shape != (2,) or not 0 <= edges[0] < edges[1] <= 1:
            raise ValueError("bands must be positive-width intervals within [0, 1]")
        if bands and edges[0] < bands[-1][0][1]:
            raise ValueError("bands must be ordered and nonoverlapping")
        if value is None or not np.isfinite(value) or value < 0:
            raise ValueError(
                "each specified band needs a finite nonnegative weight or bound"
            )
        bands.append(((edges[0], edges[1]), desired, value))
    if not bands:
        raise ValueError("specify a passband or stopband")

    if objective and not any(value for _, _, value in bands):
        raise ValueError("at least one active objective band needs a positive weight")
    return bands


def _check_cic_points(points: int) -> None:
    _positive_integer(points, "points")
    if points < 2:
        raise ValueError("points must be at least two")


def _cic_response(
    decimation: int,
    stages: int,
    differential_delay: int,
    f: np.ndarray | float,
) -> np.ndarray | float:
    return (
        np.sinc(differential_delay * f / 2) / np.sinc(f / (2 * decimation))
    ) ** stages


def _configure_sampled_cic(
    spec: _SampledAmplitudeTarget,
    decimation: int,
    stages: int,
    differential_delay: int,
    stopband_response: Literal["compensator", "cascade"],
) -> None:
    spec._cic_response = partial(_cic_response, decimation, stages, differential_delay)
    spec._cascade_stopband = stopband_response == "cascade"
    spec._response_multiplier = np.where(
        (spec._desired_value_points == 1) | spec._cascade_stopband,
        spec._cic_response(spec._frequencies),
        1,
    )
