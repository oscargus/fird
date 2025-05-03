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

    def to_constraint(self, min_error: float) -> "Constraint":
        """
        Convert objective to the corresponding constraint.

        A weight of 1 corresponds to *min_error*.

        Parameters
        ----------
        min_error : float
            The approximation error that the constraint should have for a weight of 1.

        Returns
        -------
        Constraint

        Raises
        ------
        TypeError
            Not all objectives can be converted to constraints.
        """
        raise TypeError(f"Cannot convert {self.__name__} to Constraint")


class LinearObjective(Objective):
    r"""
    Base class for any linear objective.

    A linear objective is based on constraints of the form

    .. math::

        \begin{array}\mathrm{minimize} &  \delta \\
        \mathrm{subject\ to} & W(\omega)\left|H_R(\omega) - D(\omega)\right|  \leq \delta
        \end{array}

    where :math:`H_R(\omega)` is the zero-phase magnitude response.

    The values are represented as arrays with *frequencies* :math:`= \omega`,
    *desired_values* :math:`= D(\omega)`, and *weights* :math:`= W(\omega)`.

    Parameters
    ----------
    frequencies : 1D array-like
        Array of frequencies to form constraints for.
    desired_values : 1D array-like
        Array of desired values at *frequencies*.
    weights : 1D array-like
        Array of weights at *frequencies*.

    See Also
    --------
    PiecewiseLinearObjective
    FunctionLinearObjective
    """

    def __init__(
        self,
        frequencies: npt.ArrayLike,
        desired_values: npt.ArrayLike,
        weights: npt.ArrayLike,
    ):
        self._frequencies = np.asarray(frequencies)
        self._desired_value_points = np.asarray(desired_values)
        self._weight_points = np.asarray(weights)

    def add_to_problem(
        self,
        problem: pulp.LpProblem,
        coefficients: list[pulp.LpVariable],
        *,
        odd_order: bool = True,
        fractional_bits: int | None = None,
    ):
        delta = pulp.LpVariable("delta", lowBound=0)
        problem += delta
        if odd_order:
            for freq, desired, weight in zip(
                self._frequencies,
                self._desired_value_points,
                self._weight_points,
                strict=True,
            ):
                Hr = pulp.lpSum(
                    2 * v * np.cos((i + 0.5) * freq * np.pi)
                    for i, v in coefficients.items()
                ) / 2 ** (fractional_bits or 0)
                problem += weight * (Hr - desired) <= delta
                problem += weight * (desired - Hr) <= delta
        else:
            for freq, desired, weight in zip(
                self._frequencies,
                self._desired_value_points,
                self._weight_points,
                strict=True,
            ):
                Hr = pulp.lpSum(
                    (2 if i else 1) * v * np.cos(i * freq * np.pi)
                    for i, v in coefficients.items()
                ) / 2 ** (fractional_bits or 0)
                problem += weight * (Hr - desired) <= delta
                problem += weight * (desired - Hr) <= delta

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
            for i, freq in enumerate(freqs_tmp):
                ds, wt = self._function(freq)
                des_tmp[i] = ds
                wts_tmp[i] = wt

            freqs = np.hstack((freqs, freqs_tmp))
            des = np.hstack((des, des_tmp))
            wts = np.hstack((wts, wts_tmp))
        return freqs, des, wts
