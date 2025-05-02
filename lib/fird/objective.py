from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import pulp

if TYPE_CHECKING:
    from fird.constraint import Constraint, LinearConstraint


class Objective(ABC):
    def __init__(self): ...

    @abstractmethod
    def add_to_problem(
        self,
        problem: pulp.LpProblem,
        coefficients: dict[int, pulp.LpVariable],
        *,
        odd_order: bool = True,
        fractional_bits: int | None = None,
    ): ...

    @abstractmethod
    def to_constraint(self, min_error: float) -> "Constraint":
        raise TypeError(f"Cannot convert {self.__name__} to Constraint")


class LinearObjective(Objective):
    def __init__(
        self,
        frequencies: npt.ArrayLike,
        desired_values: npt.ArrayLike,
        weight_points: npt.ArrayLike,
    ):
        self._frequencies = frequencies
        self._desired_value_points = desired_values
        self._weight_points = weight_points

    def add_to_problem(
        self,
        problem: pulp.LpProblem,
        coefficients: list[pulp.LpVariable],
        *,
        odd_order: bool = True,
        fractional_bits: int | None = None,
    ):
        pass

    def to_constraint(self, min_error: float) -> "LinearConstraint":
        from fird.constraint import LinearConstraint

        return LinearConstraint(
            self._frequencies,
            self._desired_value_points,
            self._weight_points * min_error,
        )


class PiecewiseLinearObjective(LinearObjective):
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
        super().__init__(*self._generate_values())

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
        return freqs, des, wts


class FunctionLinearObjective(LinearObjective):
    def __init__(
        self,
        bounds: Sequence[float],
        function: Callable[[float], tuple[float, float]],
        points: Sequence[int] | int | None = None,
    ):
        if len(bounds) % 2:
            raise ValueError(f"bounds must be of even length, not {len(bounds)}")
        self._bounds = bounds
        self._number_of_bands = len(bounds) // 2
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
        self._function = function
        self._bound_pairs = [
            tuple(self._bounds[2 * i : 2 * (i + 1)])
            for i in range(self._number_of_bands)
        ]
        super().__init__(*self._generate_values())

    def _generate_values(self):
        freqs = np.empty(0)
        des = np.empty(0)
        wts = np.empty(0)
        for (lbound, ubound), points in zip(
            self._bound_pairs, self._points, strict=True
        ):
            freqs_tmp = np.linspace(lbound, ubound, points, endpoint=True)
            des_tmp = np.empty(points)
            wts_tmp = np.empty(points)
            for i, freq in enumerate(freqs):
                ds, wt = self._function(freq)
                des_tmp[i] = ds
                wts_tmp[i] = wt

            freqs = np.hstack((freqs, freqs_tmp))
            des = np.hstack((des, des_tmp))
            wts = np.hstack((wts, wts_tmp))
        return freqs, des, wts
