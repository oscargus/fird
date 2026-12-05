from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import pyomo.environ as pyo

from fird.util import _plot_mag, magnitude_response

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from fird.constraint import Constraint, LinearConstraint


class Objective(ABC):
    _need_L1: bool = False
    _need_Linf: bool = False

    @abstractmethod
    def __init__(self) -> None: ...

    @abstractmethod
    def add_to_problem(
        self,
        problem: pyo.ConcreteModel,
        coefficients: pyo.Var,
        *,
        odd_order: bool = True,
        fractional_bits: int | None = None,
        even_symmetry: bool = True,
        cascade_filter: npt.ArrayLike | None = None,
        period: int = 1,
        gain: float = 1,
        Linf_coefficients: pyo.Var | None = None,
        L1_coefficients: pyo.Var | None = None,
    ) -> None:
        """
        Add objective to an FIR filter optimization problem.

        Parameters
        ----------
        problem : :class:`~pyomo.core.base.PyomoModel.ConcreteModel`
            Model to add the objective to, with a ``constraints`` ConstraintList.
        coefficients : :class:`~pyomo.core.base.var.Var`
            Coefficient variables.
        odd_order : bool, default: True
            If the filter order is odd or even.
        fractional_bits : int, optional
            Number of fractional bits for fixed-point coefficients.
            If not provided, continuous (floating-point) coefficients are used.
        even_symmetry : bool, default: True
            If the filter to be designed is of odd or even symmetry.
        cascade_filter : 1D array, optional
            The optional filter in cascade with the designed.
        period : int, default: 1
            The period of the designed filter in relation to the specification.
        gain : float, default: 1
            Coefficient gain used to normalize frequency responses. Coefficient
            bounds and L1 limits apply to the actual, unnormalized coefficients.
        Linf_coefficients : :class:`~pyomo.core.base.var.Var`, optional
            Binary variables saying if a coefficient is non-zero or not.
        L1_coefficients : :class:`~pyomo.core.base.var.Var`, optional
            Variables with absolute value of the coefficients.
        """
        ...

    def to_constraint(self, bound: float) -> "Constraint":
        """
        Convert objective to the corresponding constraint.

        Parameters
        ----------
        bound : float
            The bound that the constraint should have. See specific objective documentation for details.

        Returns
        -------
        Constraint

        Raises
        ------
        TypeError
            Not all objectives can be converted to constraints.
        """
        raise TypeError(f"Cannot convert {type(self).__name__} to Constraint")


class LinearObjective(Objective):
    r"""
    Base class for any linear objective.

    A linear objective is based on constraints of the form

    .. math::

        \begin{array}{ll}
        \mathrm{minimize} &  \delta \\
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

    __slots__ = ("_desired_value_points", "_frequencies", "_weight_points")

    def __init__(
        self,
        frequencies: npt.ArrayLike,
        desired_values: npt.ArrayLike,
        weights: npt.ArrayLike,
    ) -> None:
        self._frequencies = np.asarray(frequencies)
        self._desired_value_points = np.asarray(desired_values)
        self._weight_points = np.asarray(weights)

    def add_to_problem(
        self,
        problem: pyo.ConcreteModel,
        coefficients: pyo.Var,
        *,
        odd_order: bool = True,
        fractional_bits: int | None = None,
        even_symmetry: bool = True,
        cascade_filter: npt.ArrayLike | None = None,
        period: int = 1,
        gain: float = 1,
        Linf_coefficients: pyo.Var | None = None,
        L1_coefficients: pyo.Var | None = None,
    ) -> None:
        problem.delta = pyo.Var(domain=pyo.NonNegativeReals)
        delta = problem.delta
        problem.objective = pyo.Objective(expr=delta)
        if odd_order:
            if cascade_filter is not None:
                mag_response = magnitude_response(cascade_filter, self._frequencies)
                for freq, desired, weight, mag in zip(
                    self._frequencies,
                    self._desired_value_points,
                    self._weight_points,
                    mag_response,
                    strict=True,
                ):
                    Hr = pyo.quicksum(
                        2 * v * np.cos((i + 0.5) * freq * period * np.pi)
                        for i, v in coefficients.items()
                    ) / (gain * 2 ** (fractional_bits or 0))
                    problem.constraints.add(weight * (Hr * mag - desired) <= delta)
                    problem.constraints.add(weight * (desired - Hr * mag) <= delta)
            else:
                for freq, desired, weight in zip(
                    self._frequencies,
                    self._desired_value_points,
                    self._weight_points,
                    strict=True,
                ):
                    Hr = pyo.quicksum(
                        2 * v * np.cos((i + 0.5) * freq * period * np.pi)
                        for i, v in coefficients.items()
                    ) / (gain * 2 ** (fractional_bits or 0))
                    problem.constraints.add(weight * (Hr - desired) <= delta)
                    problem.constraints.add(weight * (desired - Hr) <= delta)
        else:
            if cascade_filter is not None:
                mag_response = magnitude_response(cascade_filter, self._frequencies)
                for freq, desired, weight, mag in zip(
                    self._frequencies,
                    self._desired_value_points,
                    self._weight_points,
                    mag_response,
                    strict=True,
                ):
                    Hr = pyo.quicksum(
                        (2 if i else 1) * v * np.cos(i * period * freq * np.pi)
                        for i, v in coefficients.items()
                    ) / (gain * 2 ** (fractional_bits or 0))
                    problem.constraints.add(weight * (Hr * mag - desired) <= delta)
                    problem.constraints.add(weight * (desired - Hr * mag) <= delta)

            else:
                for freq, desired, weight in zip(
                    self._frequencies,
                    self._desired_value_points,
                    self._weight_points,
                    strict=True,
                ):
                    Hr = pyo.quicksum(
                        (2 if i else 1) * v * np.cos(i * period * freq * np.pi)
                        for i, v in coefficients.items()
                    ) / (gain * 2 ** (fractional_bits or 0))
                    problem.constraints.add(weight * (Hr - desired) <= delta)
                    problem.constraints.add(weight * (desired - Hr) <= delta)

    def to_constraint(self, bound: float) -> "LinearConstraint":
        """
        Convert objective to the corresponding constraint.

        Parameters
        ----------
        bound : float
            The bound that the constraint should have.
            This is the maximum allowed weighted approximation error,
            where *bound* corresponds to error obtained with weight 1.

        Returns
        -------
        Constraint

        Raises
        ------
        TypeError
            Not all objectives can be converted to constraints.
        """
        from fird.constraint import LinearConstraint

        return LinearConstraint(
            self._frequencies,
            self._desired_value_points,
            self._weight_points * bound,
        )

    def plot(
        self,
        ax: "Axes",
        frequency_scale: float = np.pi,
        zero_phase: bool = False,
        desired_line: str | None = "g",
        plot_db: bool = False,
        plot_range: bool = False,
        **kwargs,  # noqa: ANN003
    ) -> None:
        r"""
        Plot desired values and objective frequency ranges in Matplotlib Axes.

        Parameters
        ----------
        ax : :class:`~matplotlib.axes.Axes`
            The Axes to plot in.
        frequency_scale : float, default: pi
            Multiply the frequency values (normalized 0 to 1) when plotting.
        zero_phase : bool, default: False
            If plotting the zero-phase magnitude response, i.e., the magnitude can take on negative values, set this to True.
        desired_line : str or None, default: 'g'
            Matplotlib line definition string for the desired values. Set to None to not plot desired line.
        plot_db : bool, default: False
            If True, plot :math:`20\log_{10}` of the desired values.
        plot_range : bool, default: False
            Mark where the objective is active.
        **kwargs : dict
            Additional keyword arguments passed to Matplotlib :func:`~matplotlib.axes.Axes.plot`.
        """
        if desired_line is not None:
            ax.plot(
                self._frequencies,
                _plot_mag(self._desired_value_points, zero_phase, plot_db),
                desired_line,
                **kwargs,
            )


class PiecewiseLinearObjective(LinearObjective):
    def __init__(
        self,
        bounds: Sequence[float],
        desired_values: Sequence[float],
        weights: Sequence[float] | None = None,
        points: Sequence[int] | int | None = None,
    ) -> None:
        if len(bounds) % 2:
            raise ValueError(f"bounds must be of even length, not {len(bounds)}")
        self._bounds = bounds
        self._number_of_bands = len(bounds) // 2
        if len(bounds) != len(desired_values):
            raise ValueError(
                f"Length of bounds ({len(bounds)}) must be the same as length of desired_values ({len(desired_values)})"
            )
        self._desired_values = desired_values
        if weights is None:
            self._weights = [1] * self._number_of_bands
        else:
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

    def _generate_values(
        self,
    ) -> tuple[npt.NDArray[float], npt.NDArray[float], npt.NDArray[float]]:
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

    def plot(
        self,
        ax: "Axes",
        frequency_scale: float = np.pi,
        zero_phase: bool = False,
        desired_line: str | None = "g",
        plot_db: bool = False,
        plot_range: bool = False,
        **kwargs,  # noqa: ANN003
    ) -> None:
        # doc-string inherited
        for bounds, desired in zip(
            self._bound_pairs,
            self._desired_values_pairs,
            strict=True,
        ):
            b = np.asarray(bounds) * frequency_scale
            if desired_line is not None:
                d = np.asarray(desired)
                ax.plot(b, _plot_mag(d, zero_phase, plot_db), desired_line)
            if plot_range:
                ax.axvspan(*b, color="k", alpha=0.1)


class FunctionLinearObjective(LinearObjective):
    def __init__(
        self,
        bounds: Sequence[float],
        function: Callable[[float], tuple[float, float]] | Callable[[float], float],
        points: Sequence[int] | int | None = None,
    ) -> None:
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
            self._points = points
        self._function = function
        self._bound_pairs = [
            tuple(self._bounds[2 * i : 2 * (i + 1)])
            for i in range(self._number_of_bands)
        ]
        super().__init__(*self._generate_values())

    def _generate_values(
        self,
    ) -> tuple[npt.NDArray[float], npt.NDArray[float], npt.NDArray[float]]:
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
                val = self._function(freq)
                if isinstance(val, tuple):
                    ds, wt = val
                    des_tmp[i] = ds
                    wts_tmp[i] = wt
                else:
                    des_tmp[i] = val
                    wts_tmp[i] = 1

            freqs = np.hstack((freqs, freqs_tmp))
            des = np.hstack((des, des_tmp))
            wts = np.hstack((wts, wts_tmp))
        return freqs, des, wts

    def plot(
        self,
        ax: "Axes",
        frequency_scale: float = np.pi,
        zero_phase: bool = False,
        desired_line: str | None = "g",
        plot_db: bool = False,
        plot_range: bool = False,
        **kwargs,  # noqa: ANN003
    ) -> None:
        # doc-string inherited
        for (lbound, ubound), points in zip(
            self._bound_pairs, self._points, strict=True
        ):
            if desired_line is not None:
                freqs_tmp = np.linspace(lbound, ubound, points, endpoint=True)
                des_tmp = np.empty(points)
                for i, freq in enumerate(freqs_tmp):
                    val = self._function(freq)
                    if isinstance(val, tuple):
                        ds, _ = val
                        des_tmp[i] = ds
                    else:
                        des_tmp[i] = val
                f = freqs_tmp * frequency_scale
                ax.plot(
                    f, _plot_mag(des_tmp, zero_phase, plot_db), desired_line, **kwargs
                )
            if plot_range:
                ax.axvspan(
                    lbound * frequency_scale,
                    ubound * frequency_scale,
                    color="k",
                    alpha=0.1,
                )


class RaisedCosineLinearObjective(FunctionLinearObjective):
    def __init__(self, rolloff: float, sps: int = 2, points: int = 1000) -> None:
        self._rolloff = rolloff
        self._sps = sps
        self._points = points
        super().__init__([0, 1], self._rc_func, points)

    def _rc_func(self, freq: float) -> float:
        if freq <= (1 - self._rolloff) / self._sps:
            return (1, 1)
        elif freq <= (1 + self._rolloff) / self._sps:
            val = (
                1
                + np.cos(
                    np.pi
                    * self._sps
                    / (self._rolloff * 2)
                    * (freq - ((1 - self._rolloff) / self._sps))
                )
            ) / 2
            return (val, 1)
        else:
            return (0, 1)


class RootRaisedCosineLinearObjective(FunctionLinearObjective):
    def __init__(self, rolloff: float, sps: int = 2, points: int = 1000) -> None:
        self._rolloff = rolloff
        self._sps = sps
        self._points = points
        super().__init__([0, 1], self._rrc_func, points)

    def _rrc_func(self, freq: float) -> float:
        if freq <= (1 - self._rolloff) / self._sps:
            return (1, 1)
        elif freq <= (1 + self._rolloff) / self._sps:
            val = (
                1
                + np.cos(
                    np.pi
                    * self._sps
                    / (self._rolloff * 2)
                    * (freq - ((1 - self._rolloff) / self._sps))
                )
            ) / 2
            return (np.sqrt(val), 1)
        else:
            return (0, 1)


class MaxNonzeroCoefficientsObjective(Objective):
    _need_Linf = True

    def __init__(
        self,
    ) -> None:
        pass

    def add_to_problem(
        self,
        problem: pyo.ConcreteModel,
        coefficients: pyo.Var,
        *,
        odd_order: bool = True,
        fractional_bits: int | None = None,
        even_symmetry: bool = True,
        cascade_filter: npt.ArrayLike | None = None,
        period: int = 1,
        gain: float = 1,
        Linf_coefficients: pyo.Var | None = None,
        L1_coefficients: pyo.Var | None = None,
    ) -> None:
        if Linf_coefficients is None:
            raise ValueError(
                "Linf_coefficients must be provided for MaxNonzeroCoefficientsConstraint"
            )
        problem.objective = pyo.Objective(expr=pyo.quicksum(Linf_coefficients.values()))

    def to_constraint(self, bound: int) -> "Constraint":
        """
        Convert objective to the corresponding constraint.

        Parameters
        ----------
        bound : int
            The bound that the constraint should have.
            The number of non-zero coefficients allowed in the filter design,
            taking symmetry into consideration.

        Returns
        -------
        Constraint

        Raises
        ------
        TypeError
            Not all objectives can be converted to constraints.
        """
        from fird.constraint import MaxNonzeroCoefficientsConstraint

        return MaxNonzeroCoefficientsConstraint(bound)


class L1CoefficientsObjective(Objective):
    _need_L1 = True

    def __init__(self) -> None:
        pass

    def add_to_problem(
        self,
        problem: pyo.ConcreteModel,
        coefficients: pyo.Var,
        *,
        odd_order: bool = True,
        fractional_bits: int | None = None,
        even_symmetry: bool = True,
        cascade_filter: npt.ArrayLike | None = None,
        period: int = 1,
        gain: float = 1,
        Linf_coefficients: pyo.Var | None = None,
        L1_coefficients: pyo.Var | None = None,
    ) -> None:
        if L1_coefficients is None:
            raise ValueError(
                "L1_coefficients must be provided for L1CoefficientsConstraint"
            )
        problem.objective = pyo.Objective(expr=pyo.quicksum(L1_coefficients.values()))
