from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import pyomo.environ as pyo

from fird.util import _plot_mag, magnitude_response

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from fird.objective import LinearObjective, Objective


class Constraint(ABC):
    """
    Abstract base class for FIR filter design constraint.
    """

    _need_Linf: bool = False
    _need_L1: bool = False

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
        Add constraint to an FIR filter optimization problem.

        Parameters
        ----------
        problem : :class:`~pyomo.core.base.PyomoModel.ConcreteModel`
            Model to add constraints to, with a ``constraints`` ConstraintList.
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

    def to_objective(
        self,
    ) -> "Objective":
        """
        Convert constraint to objective.

        Returns
        -------
        Objective

        Raises
        ------
        TypeError
           Not all constraints can be converted to objectives.
        """
        raise TypeError(f"Cannot convert {type(self).__name__} to Objective")


class LinearConstraint(Constraint):
    r"""
    Base class for any linear constraint.

    A linear constraint is on the form

    .. math::

        \left|H_R(\omega) - D(\omega)\right|  \leq \delta(\omega)

    where :math:`H_R(\omega)` is the zero-phase magnitude response.
    This can be rewritten as

    .. math::

         -\delta(\omega) \leq H_R(\omega) - D(\omega) \leq \delta(\omega)

    The values are represented as arrays with *frequencies* :math:`= \omega`,
    *desired_values* :math:`= D(\omega)`, and *deviations* :math:`= \delta(\omega)`.

    Parameters
    ----------
    frequencies : npt.ArrayLike
        Array of frequencies to form constraints for.
    desired_values : npt.ArrayLike
        Array of desired values at *frequencies*.
    deviations : npt.ArrayLike
        Array of allowed deviations (ripples) at *frequencies*.

    See Also
    --------
    PiecewiseLinearConstraint
    FunctionLinearConstraint
    """

    __slots__ = ("_desired_value_points", "_deviation_points", "_frequencies")

    def __init__(
        self,
        frequencies: npt.ArrayLike,
        desired_values: npt.ArrayLike,
        deviations: npt.ArrayLike,
    ) -> None:
        self._frequencies = np.asarray(frequencies)
        self._desired_value_points = np.asarray(desired_values)
        self._deviation_points = np.asarray(deviations)

    def add_to_problem(
        self,
        problem: pyo.ConcreteModel,
        coefficients: pyo.Var,
        *,
        odd_order: bool = True,
        fractional_bits: int | None = None,
        even_symmetry: bool = True,
        cascade_filter: npt.ArrayLike | None = None,
        period: int = True,
        gain: float = 1,
        Linf_coefficients: pyo.Var | None = None,
        L1_coefficients: pyo.Var | None = None,
    ) -> None:
        # doc-string inherited
        if odd_order:
            if cascade_filter is not None:
                mag_response = magnitude_response(cascade_filter, self._frequencies)
                for freq, des, dev, mag in zip(
                    self._frequencies,
                    self._desired_value_points,
                    self._deviation_points,
                    mag_response,
                    strict=True,
                ):
                    Hr = pyo.quicksum(
                        2 * v * np.cos((i + 0.5) * freq * period * np.pi)
                        for i, v in coefficients.items()
                    ) / (gain * 2 ** (fractional_bits or 0))
                    problem.constraints.add(Hr * mag - des <= dev)
                    problem.constraints.add(des - Hr * mag <= dev)
            else:
                for freq, des, dev in zip(
                    self._frequencies,
                    self._desired_value_points,
                    self._deviation_points,
                    strict=True,
                ):
                    Hr = pyo.quicksum(
                        2 * v * np.cos((i + 0.5) * freq * period * np.pi)
                        for i, v in coefficients.items()
                    ) / (gain * 2 ** (fractional_bits or 0))
                    problem.constraints.add(Hr - des <= dev)
                    problem.constraints.add(des - Hr <= dev)
        else:
            if cascade_filter is not None:
                mag_response = magnitude_response(cascade_filter, self._frequencies)
                for freq, des, dev, mag in zip(
                    self._frequencies,
                    self._desired_value_points,
                    self._deviation_points,
                    mag_response,
                    strict=True,
                ):
                    Hr = pyo.quicksum(
                        (2 if i else 1) * v * np.cos(i * freq * period * np.pi)
                        for i, v in coefficients.items()
                    ) / (gain * 2 ** (fractional_bits or 0))
                    problem.constraints.add(Hr * mag - des <= dev)
                    problem.constraints.add(des - Hr * mag <= dev)
            else:
                for freq, des, dev in zip(
                    self._frequencies,
                    self._desired_value_points,
                    self._deviation_points,
                    strict=True,
                ):
                    Hr = pyo.quicksum(
                        (2 if i else 1) * v * np.cos(i * freq * period * np.pi)
                        for i, v in coefficients.items()
                    ) / (gain * 2 ** (fractional_bits or 0))
                    problem.constraints.add(Hr - des <= dev)
                    problem.constraints.add(des - Hr <= dev)

    def to_objective(self) -> "LinearObjective":
        # doc-string inherited
        from fird.objective import LinearObjective

        return LinearObjective(
            self._frequencies,
            self._desired_value_points,
            self._deviation_points / np.min(self._deviation_points),
        )

    def plot(
        self,
        ax: "Axes",
        frequency_scale: float = np.pi,
        zero_phase: bool = False,
        desired_line: str | None = "g",
        deviation_line: str | None = "r",
        plot_db: bool = False,
    ) -> None:
        r"""
        Plot constraint in Matplotlib Axes.

        Parameters
        ----------
        ax : :class:`~matplotlib.axes.Axes`
            The Axes to plot in.
        frequency_scale : float, default: pi
            Multiply the frequency values (normalized 0 to 1) when plotting.
        zero_phase : bool, default: False
            If plotting the zero-phase magnitude response, i.e., the magnitude
            can take on negative values, set this to True.
        desired_line : str, default: 'g'
            Matplotlib line definition string for the desired values. Set to None to not plot desired line.
        deviation_line : str, default: 'r'
            Matplotlib line definition string for the deviation values. Set to None to not plot deviation line.
        plot_db : bool, optional
            If True, plot :math:`20\log_{10}` of the constraint magnitudes.
        """
        if desired_line is not None:
            ax.plot(
                self._frequencies * frequency_scale,
                _plot_mag(self._desired_value_points, zero_phase, plot_db),
                desired_line,
            )
        if deviation_line is not None:
            ax.plot(
                self._frequencies * frequency_scale,
                _plot_mag(
                    self._desired_value_points + self._deviation_points,
                    zero_phase,
                    plot_db,
                ),
                deviation_line,
            )
            ax.plot(
                self._frequencies * frequency_scale,
                _plot_mag(
                    self._desired_value_points + self._deviation_points,
                    zero_phase,
                    plot_db,
                ),
                deviation_line,
            )


class PiecewiseLinearConstraint(LinearConstraint):
    __slots__ = ("_bound_pairs", "_desired_values_pairs", "_deviations", "_points")

    def __init__(
        self,
        bounds: Sequence[float],
        desired_values: Sequence[float],
        deviations: Sequence[float],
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
        if len(deviations) != self._number_of_bands:
            raise ValueError(
                f"Length of deviations ({len(deviations)}) must be the same as number of bands ({self._number_of_bands})"
            )
        self._deviations = deviations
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
        dev = np.empty(0)
        for (lbound, ubound), (ldesired, udesired), deviation, points in zip(
            self._bound_pairs,
            self._desired_values_pairs,
            self._deviations,
            self._points,
            strict=True,
        ):
            freqs = np.hstack(
                (freqs, np.linspace(lbound, ubound, points, endpoint=True))
            )
            des = np.hstack(
                (des, np.linspace(ldesired, udesired, points, endpoint=True))
            )
            dev = np.hstack((dev, deviation * np.ones(points)))
        return freqs, des, dev

    def plot(
        self,
        ax: "Axes",
        frequency_scale: float = np.pi,
        zero_phase: bool = False,
        desired_line: str | None = "g",
        deviation_line: str | None = "r",
        plot_db: bool = False,
    ) -> None:
        # doc-string inherited
        for bounds, desired, deviation in zip(
            self._bound_pairs,
            self._desired_values_pairs,
            self._deviations,
            strict=True,
        ):
            b = np.asarray(bounds) * frequency_scale
            d = np.asarray(desired)
            if desired_line is not None:
                ax.plot(b, _plot_mag(d, zero_phase, plot_db), desired_line)
            if deviation_line is not None:
                ax.plot(
                    b,
                    _plot_mag(d + deviation, zero_phase, plot_db),
                    deviation_line,
                )
                ax.plot(
                    b,
                    _plot_mag(d - deviation, zero_phase, plot_db),
                    deviation_line,
                )


class FunctionLinearConstraint(LinearConstraint):
    __slots__ = ("_bound_pairs", "_function", "_points")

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
        dev = np.empty(0)
        for (lbound, ubound), points in zip(
            self._bound_pairs, self._points, strict=True
        ):
            freqs_tmp = np.linspace(lbound, ubound, points, endpoint=True)
            des_tmp = np.empty(points)
            dev_tmp = np.empty(points)
            for i, freq in enumerate(freqs_tmp):
                val = self._function(freq)
                if isinstance(val, tuple):
                    ds, wt = val
                    des_tmp[i] = ds
                    dev_tmp[i] = wt
                else:
                    des_tmp[i] = val
                    dev_tmp[i] = 1

            freqs = np.hstack((freqs, freqs_tmp))
            des = np.hstack((des, des_tmp))
            dev = np.hstack((dev, dev_tmp))
        return freqs, des, dev

    def plot(
        self,
        ax: "Axes",
        frequency_scale: float = np.pi,
        zero_phase: bool = False,
        desired_line: str | None = "g",
        deviation_line: str | None = "r",
        plot_db: bool = False,
    ) -> None:
        # doc-string inherited
        for (lbound, ubound), points in zip(
            self._bound_pairs, self._points, strict=True
        ):
            freqs_tmp = np.linspace(lbound, ubound, points, endpoint=True)
            des_tmp = np.empty(points)
            dev_tmp = np.empty(points)
            for i, freq in enumerate(freqs_tmp):
                val = self._function(freq)
                if isinstance(val, tuple):
                    ds, wt = val
                    des_tmp[i] = ds
                    dev_tmp[i] = wt
                else:
                    des_tmp[i] = val
                    dev_tmp[i] = 1
            f = freqs_tmp * frequency_scale
            if desired_line is not None:
                ax.plot(f, _plot_mag(des_tmp, zero_phase, plot_db), desired_line)
            if deviation_line is not None:
                ax.plot(
                    f,
                    _plot_mag(des_tmp + dev_tmp, zero_phase, plot_db),
                    deviation_line,
                )
                ax.plot(
                    f,
                    _plot_mag(des_tmp - dev_tmp, zero_phase, plot_db),
                    deviation_line,
                )


class CoefficientBoundConstraint(Constraint):
    """
    Constraint that bounds coefficient values.

    If an array is provided, it must be of same length
    as the filter that will be designed. Use ``float(inf)`` or
    ``float(nan)`` in an array for values that should not be bounded.

    Parameters
    ----------
    upper : 1D-array, int, or float, optional
        Upper bound for coefficient values.
    lower : 1D-array, int, or float, optional
        Lower bound for coefficient values.
    """

    __slots__ = ("_lower", "_upper")

    def __init__(
        self,
        upper: npt.ArrayLike | int | float | None = None,
        lower: npt.ArrayLike | int | float | None = None,
    ) -> None:
        self._upper = upper
        self._lower = lower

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
        # doc-string inherited
        if isinstance(self._upper, float | int):
            self._upper = np.asarray([self._upper] * len(coefficients))
        if isinstance(self._lower, float | int):
            self._lower = np.asarray([self._lower] * len(coefficients))
        if fractional_bits is None:
            if self._lower is not None:
                for coefficient, lower in zip(
                    coefficients.values(), self._lower, strict=True
                ):
                    if np.isfinite(lower):
                        problem.constraints.add(coefficient >= lower)
            if self._upper is not None:
                for coefficient, upper in zip(
                    coefficients.values(), self._upper, strict=True
                ):
                    if np.isfinite(upper):
                        problem.constraints.add(coefficient <= upper)
        else:
            frac_scale = 2**fractional_bits
            if self._lower is not None:
                for coefficient, lower in zip(
                    coefficients.values(), self._lower, strict=True
                ):
                    if np.isfinite(lower):
                        problem.constraints.add(
                            coefficient >= np.ceil(lower * frac_scale)
                        )
            if self._upper is not None:
                for coefficient, upper in zip(
                    coefficients.values(), self._upper, strict=True
                ):
                    if np.isfinite(upper):
                        problem.constraints.add(
                            coefficient <= np.floor(upper * frac_scale)
                        )
        # Add tighter bounds to Linf coefficients if present
        if Linf_coefficients is not None:
            if self._lower is not None:
                for coefficient, Linf_cofficient, lower in zip(
                    coefficients.values(),
                    Linf_coefficients.values(),
                    self._lower,
                    strict=True,
                ):
                    if np.isfinite(lower):
                        if lower > 0:
                            problem.constraints.add(Linf_cofficient == 1)
                        else:
                            if fractional_bits is None:
                                problem.constraints.add(
                                    coefficient >= lower * Linf_cofficient
                                )
                            else:
                                problem.constraints.add(
                                    coefficient
                                    >= np.ceil(lower * frac_scale) * Linf_cofficient
                                )
            if self._upper is not None:
                for coefficient, Linf_cofficient, upper in zip(
                    coefficients.values(),
                    Linf_coefficients.values(),
                    self._upper,
                    strict=True,
                ):
                    if np.isfinite(upper):
                        if upper < 0:
                            problem.constraints.add(Linf_cofficient == 1)
                        else:
                            if fractional_bits is None:
                                problem.constraints.add(
                                    coefficient <= upper * Linf_cofficient
                                )
                            else:
                                problem.constraints.add(
                                    coefficient
                                    <= np.floor(upper * frac_scale) * Linf_cofficient
                                )


class MaxNonzeroCoefficientsConstraint(Constraint):
    __slots__ = ("_max_nonzero",)
    _need_Linf = True

    def __init__(
        self,
        max_nonzero_coefficients: int,
    ) -> None:
        self._max_nonzero = max_nonzero_coefficients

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
        problem.constraints.add(
            pyo.quicksum(Linf_coefficients.values()) <= self._max_nonzero
        )

    def to_objective(self) -> "Objective":
        from fird.objective import MaxNonzeroCoefficientsObjective

        return MaxNonzeroCoefficientsObjective()


class L1CoefficientsConstraint(Constraint):
    __slots__ = ("_l1bound",)

    _need_L1 = True

    def __init__(self, l1bound: float) -> None:
        self._l1bound = l1bound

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
        problem.constraints.add(pyo.quicksum(L1_coefficients.values()) <= self._l1bound)

    def to_objective(self) -> "Objective":
        from fird.objective import L1CoefficientsObjective

        return L1CoefficientsObjective()


class NyquistConstraint(CoefficientBoundConstraint):
    """
    Nyquist (Mth-band) filter constraint.

    In a Nyquist filter, the middle tap is of magnitude 1/*m*
    and every *m*-th coefficient is 0.

    The middle tap is scaled by the designer's gain. Set ``gain=m`` in
    :class:`~fird.designer.FIRDesigner` for an interpolation filter with
    a unit middle tap and unity-normalized frequency specifications.

    .. note::

        For fixed-point designs, the middle tap is rounded to the nearest fixed-point value.
        The actual value may therefore deviate slightly from gain/*m* when it
        is not exactly representable.

    Parameters
    ----------
    m : int
        The Nyquist factor.

    """

    def __init__(self, m: int) -> None:
        self._m = m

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
        for i, var in coefficients.items():
            if i and (i % self._m) == 0:
                problem.constraints.add(var == 0)
            if i == 0:
                if fractional_bits is None:
                    problem.constraints.add(var == gain / self._m)
                else:
                    problem.constraints.add(
                        var == round(gain * 2**fractional_bits / self._m)
                    )
