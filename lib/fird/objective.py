from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from fird.constraint import Constraint


class Objective(ABC):
    def __init__(self): ...

    # @abstractmethod
    # def get_frequencies(self):
    #    ...

    # @abstractmethod
    # def get_desired_values(self):
    #    ...

    # @abstractmethod
    # def get_weights(self):
    #    ...

    # @abstractmethod
    # def get_desired_value(self, frequency: float):
    #    ...

    # @abstractmethod
    # def to_constraint(self, error: float) -> "Constraint":
    #    ...


class PiecewiseLinearObjective(Objective):
    def __init__(
        self,
        bounds: Sequence[float],
        desired_values: Sequence[float],
        weights: Sequence[float],
        points: Sequence[int] | int | None = None,
    ):
        if len(bounds) % 2:
            raise ValueError(f"bounds must be of even length, not {len(bounds)}")
        self._bounds = bounds
        self._number_of_bands = len(bounds) // 2
        if len(bounds) != len(desired_values):
            raise ValueError(
                f"Length of bounds ({len(bounds)}) must be the same as length of desired_values ({len(desired_values)})"
            )
        self._desired_values = desired_values
        if len(weights) != self._number_of_bands:
            raise ValueError(
                f"Length of weights ({len(weights)}) must be the same as number of bands ({self._number_of_bands})"
            )
        self._weights = weights
        if points is None:
            points = 100
        if isinstance(points, int):
            self._points = [points] * self._number_of_bands
        else:
            if len(points) != self._number_of_bands:
                raise ValueError(
                    f"Length of points ({len(points)}) must be the same as number of bands ({self._number_of_bands})"
                )
            else:
                self._points = points

        self._bound_pairs = [
            tuple(self._bounds[2 * i : 2 * (i + 1)])
            for i in range(self._number_of_bands)
        ]
        self._desired_values_pairs = [
            tuple(self._desired_values[2 * i : 2 * (i + 1)])
            for i in range(self._number_of_bands)
        ]
        self._generate_values()

    def _generate_values(self):
        freqs = np.empty(0)
        des = np.empty(0)
        wts = np.empty(0)
        for (lbound, ubound), (ldesired, udesired), weight, points in zip(
            self._bound_pairs,
            self._desired_values_pairs,
            self._weights,
            self._points,
            strict=True,
        ):
            freqs = np.hstack(
                (freqs, np.linspace(lbound, ubound, points, endpoint=True))
            )
            des = np.hstack(
                (des, np.linspace(ldesired, udesired, points, endpoint=True))
            )
            wts = np.hstack((wts, weight * np.ones(points)))
        self._frequencies = freqs
        self._desired_value_points = des
        self._weight_points = wts
