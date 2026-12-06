from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import pyomo.environ as pyo

from fird._complexity import _complexity_weights, _fir_complexity, _fir_order
from fird._spt import _spt_terms
from fird.util import _fir_basis, _plot_mag, magnitude_response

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
        :class:`~fird.constraint.Constraint`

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
        \mathrm{subject\ to} & W\left(f\right)\left|H_R\left(f\right) - D\left(f\right)\right|  \leq \delta
        \end{array}

    where :math:`H_R\left(f\right)` is the gain-normalized zero-phase magnitude response.
    For antisymmetric filters, the real amplitude is defined by removing both
    the linear phase and the factor :math:`-j` from the frequency response.

    Frequencies are normalized to Nyquist; angular frequency is :math:`\omega=\pi f`.

    The values are represented as arrays with *frequencies* :math:`= f`,
    *desired_values* :math:`= D\left(f\right)`, and *weights* :math:`= W\left(f\right)`.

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
    fird.objective.PiecewiseLinearObjective
    fird.objective.FunctionLinearObjective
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
        indices = list(coefficients)
        scale = gain * 2 ** (fractional_bits or 0)
        mag_response = (
            np.ones_like(self._frequencies)
            if cascade_filter is None
            else magnitude_response(cascade_filter, self._frequencies)
        )
        for freq, desired, weight, mag in zip(
            self._frequencies,
            self._desired_value_points,
            self._weight_points,
            mag_response,
            strict=True,
        ):
            basis = _fir_basis(
                indices,
                freq,
                odd_order=odd_order,
                even_symmetry=even_symmetry,
                period=period,
            )
            response = (
                pyo.quicksum(
                    coefficient * value
                    for coefficient, value in zip(
                        coefficients.values(), basis, strict=True
                    )
                )
                * mag
                / scale
            )
            problem.constraints.add(weight * (response - desired) <= delta)
            problem.constraints.add(weight * (desired - response) <= delta)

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
        :class:`~fird.constraint.Constraint`

        Raises
        ------
        TypeError
            Not all objectives can be converted to constraints.
        """
        from fird.constraint import LinearConstraint  # noqa: PLC0415 -- conversion avoids an import cycle

        if not np.all(np.isfinite(self._weight_points)) or np.any(
            self._weight_points <= 0
        ):
            raise ValueError(
                "Conversion to a constraint requires finite, positive weights"
            )
        if not np.isfinite(bound) or bound < 0:
            raise ValueError("bound must be finite and nonnegative")
        return LinearConstraint(
            self._frequencies,
            self._desired_value_points,
            bound / self._weight_points,
        )

    def plot(
        self,
        ax: "Axes",
        *,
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
        frequency_scale : float, default: :math:`\pi`
            Multiply the frequency values (normalized 0 to 1) when plotting.
        zero_phase : bool, default: False
            If plotting the zero-phase magnitude response, i.e., the magnitude can take on negative values, set this to True.
        desired_line : str or None, default: 'g'
            Matplotlib line definition string for the desired values. Set to None to not plot desired line.
        plot_db : bool, default: False
            If True, plot :math:`20\log_{10}\left|D\left(f\right)\right|` for desired amplitude :math:`D\left(f\right)`.
        plot_range : bool, default: False
            Mark where the objective is active.
        **kwargs : dict
            Additional keyword arguments passed to Matplotlib :func:`~matplotlib.axes.Axes.plot`.
        """
        if desired_line is not None:
            ax.plot(
                self._frequencies * frequency_scale,
                _plot_mag(self._desired_value_points, zero_phase, plot_db),
                desired_line,
                **kwargs,
            )


def _exponential_moments(
    rates: npt.NDArray[np.float64], lower: float, upper: float
) -> npt.NDArray[np.complex128]:
    """Integrate t**n * exp(j*rate*f), n=0,1,2, where f=midpoint+halfwidth*t."""
    halfwidth = (upper - lower) / 2
    midpoint = (upper + lower) / 2
    z = rates * halfwidth
    moments = np.empty((3, len(rates)), dtype=complex)
    small = np.abs(z) < 0.1
    # Taylor evaluation of the analytic integrals avoids cancellation at zero
    # and on narrow bands. These are moments, not frequency-grid samples.
    for degree in range(3):
        value = np.zeros(np.count_nonzero(small), dtype=complex)
        term = np.ones_like(value)
        for power in range(17):
            if (degree + power) % 2 == 0:
                value += term * (2 / (degree + power + 1))
            term *= 1j * z[small] / (power + 1)
        moments[degree, small] = value
    large_z = z[~small]
    sine = np.sin(large_z)
    cosine = np.cos(large_z)
    moments[0, ~small] = 2 * sine / large_z
    moments[1, ~small] = 2j * (sine - large_z * cosine) / large_z**2
    moments[2, ~small] = (
        2 * ((large_z**2 - 2) * sine + 2 * large_z * cosine) / large_z**3
    )
    return moments * (halfwidth * np.exp(1j * rates * midpoint))


class QuadraticObjective(Objective):
    r"""
    Minimize analytically integrated weighted squared response error.

    For normalized frequency :math:`f` (Nyquist is 1), minimize

    .. math::

        J = \sum_b \int_{l_b}^{u_b} W_b\left(f\right)
            \left(\frac{H_R\left(f\right)}{g} - D_b\left(f\right)\right)^2\,\mathrm{d}f,

    where :math:`g` is ``gain``. Only the supplied bands contribute.
    Desired values and weights may each
    be constant per band or linearly interpolated between band endpoints.
    Products of the FIR sine/cosine basis are integrated analytically to form
    a quadratic polynomial in the coefficient variables; no grid is sampled.
    The constant term is included, so the objective value is the integral.

    Parameters
    ----------
    bounds : sequence of float
        Ordered pairs of band endpoints in :math:`\left[0,1\right]`, e.g. ``[0, 0.3, 0.5, 1]``.
        Bands must have positive widths and may touch but must not overlap.
    desired_values : sequence of float
        One value per band for constant targets, or one value per endpoint
        for linear interpolation within each band.
    weights : sequence of float, optional
        Nonnegative weights, defaulting to one. Accepts one value per band
        or one value per endpoint. Weights multiply the squared error once.

    See Also
    --------
    fird.objective.PiecewiseLinearObjective
    fird.objective.LinearObjective

    Notes
    -----
    Gain, period, both symmetries, and fixed-point coefficient grids are
    supported. Antisymmetric amplitude uses the same :math:`-j` convention as
    :class:`~fird.objective.LinearObjective`. A cascade is supported only when its magnitude is
    constant (a single nonzero tap, with optional delay); general cascade
    magnitudes do not have the trigonometric-polynomial form used here.

    Continuous designs use HiGHS by default. Designs with integer coefficients
    or binary sparsity indicators select SCIP automatically. Both solvers are
    installed with fird. An explicit solver overrides this selection.
    Use the "highs" interface for continuous QPs, rather than the older
    "appsi_highs" interface.
    Band-limited quadratic forms can be ill-conditioned at high filter orders;
    solver tolerances and numerical regularization may require adjustment.
    """

    __slots__ = ("_bound_pairs", "_desired_values_pairs", "_weights")

    def __init__(
        self,
        bounds: Sequence[float],
        desired_values: Sequence[float],
        weights: Sequence[float] | None = None,
    ) -> None:
        endpoints = np.asarray(bounds, dtype=float)
        if endpoints.ndim != 1 or not endpoints.size or endpoints.size % 2:
            raise ValueError("bounds must be a nonempty, even-length sequence")
        if not np.all(np.isfinite(endpoints)) or np.any(
            (endpoints < 0) | (endpoints > 1)
        ):
            raise ValueError("bounds must be finite and in [0, 1]")
        pairs = endpoints.reshape(-1, 2)
        if np.any(pairs[:, 0] >= pairs[:, 1]) or np.any(pairs[1:, 0] < pairs[:-1, 1]):
            raise ValueError(
                "bands must be ordered, nonoverlapping, and have positive widths"
            )
        self._bound_pairs = pairs.copy()
        self._desired_values_pairs = self._endpoint_values(
            desired_values, "desired_values"
        )
        self._weights = self._endpoint_values(
            np.ones(len(pairs)) if weights is None else weights, "weights"
        )
        if np.any(self._weights < 0):
            raise ValueError("weights must be nonnegative")

    def _endpoint_values(
        self, values: Sequence[float], name: str
    ) -> npt.NDArray[np.float64]:
        array = np.asarray(values, dtype=float)
        bands = len(self._bound_pairs)
        if array.ndim != 1 or array.size not in (bands, 2 * bands):
            raise ValueError(f"{name} must have one value per band or per endpoint")
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{name} must be finite")
        if array.size == bands:
            return np.repeat(array[:, None], 2, axis=1)
        return array.reshape(bands, 2).copy()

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
        cascade_gain = 1.0
        if cascade_filter is not None:
            cascade = np.asarray(cascade_filter, dtype=float)
            if (
                cascade.ndim != 1
                or not cascade.size
                or not np.all(np.isfinite(cascade))
            ):
                raise ValueError("cascade_filter must be a finite, nonempty 1D array")
            if np.count_nonzero(cascade) > 1:
                raise NotImplementedError(
                    "Analytic QuadraticObjective requires a constant cascade magnitude"
                )
            cascade_gain = float(np.sum(np.abs(cascade)))
        if not np.isfinite(gain) or gain <= 0:
            raise ValueError("gain must be finite and positive")
        indices = np.asarray(list(coefficients), dtype=int)
        if not indices.size or np.any(indices < 0):
            raise ValueError("coefficients must have nonnegative integer indices")
        harmonics = 2 * indices + int(odd_order)
        rates = np.arange(2 * np.max(harmonics) + 1) * (period * np.pi / 2)
        amplitude = np.full(len(indices), 2.0)
        if not odd_order and even_symmetry:
            amplitude[indices == 0] = 1
        amplitude *= cascade_gain / (gain * 2 ** (fractional_bits or 0))
        differences = np.abs(harmonics[:, None] - harmonics[None, :])
        sums = harmonics[:, None] + harmonics[None, :]
        quadratic = np.zeros((len(indices), len(indices)))
        linear = np.zeros(len(indices))
        constant = 0.0
        for (lower, upper), desired, weights in zip(
            self._bound_pairs, self._desired_values_pairs, self._weights, strict=True
        ):
            if not np.any(weights):
                continue
            moments = _exponential_moments(rates, lower, upper)
            d0, d1 = np.mean(desired), (desired[1] - desired[0]) / 2
            w0, w1 = np.mean(weights), (weights[1] - weights[0]) / 2
            weighted_cosine = (w0 * moments[0] + w1 * moments[1]).real
            gram = (
                weighted_cosine[differences]
                + (1 if even_symmetry else -1) * weighted_cosine[sums]
            ) / 2
            quadratic += amplitude[:, None] * amplitude[None, :] * gram
            desired_moments = (
                w0 * d0 * moments[0, harmonics]
                + (w0 * d1 + w1 * d0) * moments[1, harmonics]
                + w1 * d1 * moments[2, harmonics]
            )
            linear += amplitude * (
                desired_moments.real if even_symmetry else desired_moments.imag
            )
            constant += (upper - lower) * (
                w0 * d0**2 + (w0 * d1**2 + 2 * w1 * d0 * d1) / 3
            )
        variables = list(coefficients.values())
        problem.objective = pyo.Objective(
            expr=pyo.quicksum(
                float(quadratic[i, j])
                * (1 if i == j else 2)
                * variables[i]
                * variables[j]
                for i in range(len(variables))
                for j in range(i, len(variables))
                if quadratic[i, j] != 0
            )
            - 2
            * pyo.quicksum(
                float(value) * var for value, var in zip(linear, variables, strict=True)
            )
            + float(constant)
        )

    def plot(
        self,
        ax: "Axes",
        *,
        frequency_scale: float = np.pi,
        zero_phase: bool = False,
        desired_line: str | None = "g",
        plot_db: bool = False,
        plot_range: bool = False,
        **kwargs,  # noqa: ANN003
    ) -> None:
        r"""
        Plot the desired band endpoints and optionally shade the active bands.

        Parameters
        ----------
        ax : :class:`~matplotlib.axes.Axes`
            Axes in which to plot.
        frequency_scale : float, default: :math:`\pi`
            Multiplier for frequencies normalized to Nyquist.
        zero_phase : bool, default: False
            Retain signed desired amplitudes instead of taking absolute values.
        desired_line : str or None, default: 'g'
            Matplotlib line format for the target; None omits the line.
        plot_db : bool, default: False
            Plot desired amplitudes as :math:`20\log_{10}\left|D\left(f\right)\right|`.
        plot_range : bool, default: False
            Shade bands with nonzero objective weights.
        **kwargs : dict
            Additional keyword arguments passed to :meth:`~matplotlib.axes.Axes.plot`.
        """
        for bounds, desired, weights in zip(
            self._bound_pairs, self._desired_values_pairs, self._weights, strict=True
        ):
            scaled_bounds = bounds * frequency_scale
            if desired_line is not None:
                ax.plot(
                    scaled_bounds,
                    _plot_mag(desired, zero_phase, plot_db),
                    desired_line,
                    **kwargs,
                )
            if plot_range and np.any(weights):
                ax.axvspan(*scaled_bounds, color="k", alpha=0.1)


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
        *,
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
                ax.plot(b, _plot_mag(d, zero_phase, plot_db), desired_line, **kwargs)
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
        *,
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


class FilterOrderObjective(Objective):
    r"""
    Minimize FIR order with binary nonzero indicators and a linear objective.

    The ``filter_order`` supplied to :class:`~fird.designer.FIRDesigner` is
    an upper bound. Independent coefficients are indexed from the center out.
    With binary indicators :math:`z_i` and upper-bound parity
    :math:`s\in\left\{0,1\right\}`, solve

    .. math::

        \min N,\qquad N\geq\left(2i+s\right)z_i\quad\forall i.

    This minimizes the largest index of an active symmetry pair, expressed as
    filter order. Nonzero filters retain the supplied length parity and
    symmetry; the all-zero filter has order zero. The model is mixed-integer
    linear for real coefficients and integer linear for fixed-point
    coefficients, provided the other constraints are linear.

    :class:`~fird.bound.Bound` tightens the indicator links; unbounded sides
    use the designer's ``bigM``. The reported objective is the order after
    removing equal numbers of outer zero taps. The impulse response returned
    by :meth:`~fird.designer.FIRDesigner.get_impulse_response` retains the
    supplied maximum length and its original delay.
    """

    _need_Linf = True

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
        if Linf_coefficients is None:
            raise ValueError(
                "Linf_coefficients must be provided for FilterOrderObjective"
            )
        problem.objective = pyo.Objective(
            expr=_fir_order(problem, coefficients, Linf_coefficients, odd_order)
        )


class MaxNonzeroCoefficientsObjective(Objective):
    r"""
    Minimize the number of nonzero independent coefficients.

    The objective is :math:`\left\lVert c\right\rVert_0=\sum_i\mathbf{1}_{c_i\ne0}`.

    Independent FIR coefficients count once per symmetry group. Binary
    indicators identify nonzero coefficients; bounds tighten their links.
    """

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
        :class:`~fird.constraint.Constraint`

        Raises
        ------
        TypeError
            Not all objectives can be converted to constraints.
        """
        from fird.constraint import MaxNonzeroCoefficientsConstraint  # noqa: PLC0415 -- conversion avoids an import cycle

        return MaxNonzeroCoefficientsConstraint(bound)


class L1CoefficientsObjective(Objective):
    r"""
    Minimize the sum of absolute independent coefficients in physical units.

    Minimize :math:`\left\lVert c\right\rVert_1=\sum_i\left|c_i\right|`.

    Symmetry-related copies are counted once, including for fixed-point designs.
    """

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
        problem.objective = pyo.Objective(
            expr=pyo.quicksum(L1_coefficients.values()) / 2 ** (fractional_bits or 0)
        )


class ComplexityObjective(Objective):
    r"""
    Minimize weighted adders and word registers in a folded direct-form FIR.

    For each independent coefficient let :math:`T_i` be its CSD term count,
    :math:`z_i` its nonzero indicator, :math:`K=\sum_i z_i`, and
    :math:`a=\mathbf{1}_{K>0}`. Let :math:`P` count active symmetry pairs.
    Multiplier adders number :math:`\sum_i\left(T_i-z_i\right)`; structural
    adders number :math:`P+K-a`, including symmetry pre-adders/subtractors and
    accumulation. Thus :math:`A=\sum_iT_i+P-a`. Shifts and signs are free;
    coefficients do not share partial products. The zero filter costs zero.

    Registers number :math:`R=qN`, where :math:`q` is ``period`` and :math:`N`
    is the effective order from :class:`~fird.objective.FilterOrderObjective`.
    The weighted cost is :math:`w_AA+w_RR`. These are word counts, independent
    of word width; pipeline registers and cascade hardware are excluded.

    Parameters
    ----------
    adder_weight, register_weight : float, default: 1
        Finite nonnegative costs; at least one must be positive. Zero register
        weight omits order variables and their constraints. Zero adder weight
        omits CSD variables and permits continuous coefficients.

    Notes
    -----
    Positive adder weight requires fixed-point precision and finite
    :class:`~fird.bound.Bound` endpoints on unfixed independent coefficients.
    :class:`~fird.constraint.ComplexityConstraint` limits the same cost.
    """

    _need_Linf = True

    def __init__(self, *, adder_weight: float = 1, register_weight: float = 1) -> None:
        self.adder_weight, self.register_weight = _complexity_weights(
            adder_weight, register_weight
        )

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
        problem.objective = pyo.Objective(
            expr=_fir_complexity(
                problem,
                coefficients,
                Linf_coefficients,
                odd_order=odd_order,
                fractional_bits=fractional_bits,
                period=period,
                adder_weight=self.adder_weight,
                register_weight=self.register_weight,
            )
        )

    def to_constraint(self, bound: float) -> "Constraint":
        """
        Return a weighted hardware-cost limit with the same weights.

        Parameters
        ----------
        bound : float
            Finite nonnegative upper bound on the weighted hardware cost.
        """
        from fird.constraint import ComplexityConstraint  # noqa: PLC0415 -- conversion avoids an import cycle

        return ComplexityConstraint(
            bound, adder_weight=self.adder_weight, register_weight=self.register_weight
        )


class SPTTermObjective(Objective):
    r"""
    Minimize nonzero signed-power-of-two digits of independent FIR coefficients.

    Requires fixed-point coefficients and finite bounds on each unfixed tap.
    For coefficient :math:`c_i` with :math:`F` fractional bits, use

    .. math::

        c_i=2^{-F}\sum_{b=0}^{B_i-1}2^b\left(p_{i,b}-n_{i,b}\right),\qquad
        p_{i,b},n_{i,b}\in\left\{0,1\right\}.

    With :math:`a_{i,b}=p_{i,b}+n_{i,b}`, the CSD constraints are
    :math:`a_{i,b}\leq1` and :math:`a_{i,b}+a_{i,b+1}\leq1`.
    The objective minimizes :math:`\sum_{i,b}a_{i,b}`.
    Bounds determine the digit widths, including a possible carry digit.
    Counts use actual coefficients including gain; symmetry copies count once.
    """

    def __init__(self) -> None:
        pass

    def add_to_problem(
        self,
        problem: pyo.ConcreteModel,
        coefficients: pyo.Var,
        *,
        fractional_bits: int | None = None,
        **kwargs: object,
    ) -> None:
        terms = _spt_terms(
            problem, [(i, var, fractional_bits) for i, var in coefficients.items()]
        )
        problem.objective = pyo.Objective(expr=pyo.quicksum(terms))

    def to_constraint(self, bound: int) -> "Constraint":
        from fird.constraint import SPTTermConstraint  # noqa: PLC0415 -- conversion avoids an import cycle

        return SPTTermConstraint(bound)
