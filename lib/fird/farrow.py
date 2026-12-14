r"""
Joint optimization of polynomial Farrow subfilters.

Frequencies are normalized to Nyquist. Delays and tap offsets are in samples.
The polynomial basis is :math:`\mu^p`; subfilter :math:`p` multiplies that power of :math:`\mu`.
"""

import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Sequence
from copy import copy, deepcopy
from numbers import Integral
from typing import TYPE_CHECKING, Literal, TypeVar

import numpy as np
import numpy.typing as npt
import pyomo.environ as pyo
from pyomo.core.expr.numeric_expr import NumericValue
from pyomo.opt import OptSolver, SolverResults

from fird._complexity import (
    _adder_cost,
    _complex_nonzero_count,
    _complexity_bound,
    _complexity_weights,
    _CountMode,
    _direct_costs,
    _hardware_cost_breakdown,
    _link_nonzero,
    _native_interval,
    _TapInterval,
    _validate_count_mode,
)
from fird._convexity import _is_convex
from fird._error import (
    ErrorView,
    _common_fs,
    _default_error_specs,
    _error_data,
    _ErrorData,
    _plot_error,
)
from fird._frequency import _UNSET, _FrequencySpec, _nyquist, _PlotRate
from fird._plot import (
    ResponseMode,
    _plot_axes,
    _plot_frequency_grid,
    _plot_nyquist,
    _plot_response,
    _plot_taps,
)
from fird._response import (
    _complex_errors,
    _diagonal_quadratic,
    _factored_objective,
    _response_method,
    _sampled_error_bounds,
)
from fird._solution import _solution_value
from fird._solver_log import (
    LogDestination,
    _model_progress,
    _solver_logging,
    _solver_name,
)
from fird._solver_scaling import _solver_scaling
from fird._solver_select import _default_solver
from fird._solver_start import _initial_taps, _start_solver
from fird._specification import _frequency_grid, _real_array, _sample_indices
from fird._spt import (
    SPTEntry,
    _seed_spt,
    _spt_component,
    _spt_limits,
    _spt_term_counts,
    _spt_terms,
    _term_limit,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.lines import Line2D

    from fird.bound import FarrowBound, FarrowComplexBound


def _integer(value: int, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _vector(values: npt.ArrayLike, name: str) -> npt.NDArray[np.float64]:
    result = _real_array(values, name)
    if result.ndim != 1 or not result.size or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be a nonempty finite 1D array")
    return result.copy()


def _uniform_bounds(bounds: npt.ArrayLike, *, delay: bool) -> tuple[float, float]:
    name = "delay" if delay else "frequency"
    endpoints = np.atleast_1d(np.asarray(bounds))
    if (
        endpoints.shape not in ((1,), (2,))
        or endpoints.dtype.kind not in "iuf"
        or not np.all(np.isfinite(endpoints))
    ):
        raise ValueError(f"{name}_bounds must contain one or two finite real values")
    if endpoints.size == 2:
        lower, upper = endpoints
    elif delay:
        upper = float(endpoints[0])
        lower = -upper
    else:
        lower, upper = sorted((0.0, endpoints[0]))
    if lower > upper:
        raise ValueError(f"{name}_bounds must specify an increasing interval")
    if not delay and (lower < -1 or upper > 1):
        raise ValueError("frequency_bounds must be within [-1, 1]")
    return float(lower), float(upper)


class FarrowConstraint(_FrequencySpec, ABC):
    """Base for constraints on a Farrow design, separate from FIR constraints."""

    _supports_complex_coefficients = False

    @abstractmethod
    def add_to_problem(self, designer: "FarrowDesigner") -> None:
        """
        Add constraints to the designer's Pyomo model.

        Parameters
        ----------
        designer : :class:`~fird.farrow.FarrowDesigner`
            Designer whose Pyomo model supplies the coefficients and constraints.
        """


class FarrowObjective(_FrequencySpec, ABC):
    """Base for Farrow objectives."""

    _supports_complex_coefficients = False

    @abstractmethod
    def add_to_problem(self, designer: "FarrowDesigner") -> None:
        """
        Add an objective and any auxiliary constraints to the model.

        Parameters
        ----------
        designer : :class:`~fird.farrow.FarrowDesigner`
            Designer whose Pyomo model supplies the coefficients and constraints.
        """

    def value(self, designer: "FarrowDesigner") -> float:
        """
        Return the reported objective in the documented physical units.

        Parameters
        ----------
        designer : :class:`~fird.farrow.FarrowDesigner`
            Designer whose Pyomo model supplies the coefficients and constraints.
        """
        return float(_solution_value(designer.problem.objective))


class _ResponseSpecification:
    _supports_complex_coefficients = True

    def __init__(
        self,
        frequencies: npt.ArrayLike,
        delays: npt.ArrayLike,
        desired_values: npt.ArrayLike | Callable | None = None,
        weights: npt.ArrayLike = 1,
        *,
        fs: float | None = None,
    ) -> None:
        self._fs = fs
        self.frequencies = _vector(frequencies, "frequencies") / _nyquist(fs)
        if np.any(np.abs(self.frequencies) > 1):
            raise ValueError("frequencies must be between -1 and 1 (Nyquist)")
        self.delays = _vector(delays, "delays")
        self.desired_values = desired_values
        self.weights = self._values(weights, "weights", dtype=float)
        if np.any(self.weights <= 0):
            raise ValueError("weights must be strictly positive")
        if desired_values is not None and not callable(desired_values):
            self.desired_values = self._values(
                desired_values, "desired_values", dtype=complex
            )

    def _values(self, values: npt.ArrayLike, name: str, *, dtype: type) -> np.ndarray:
        array = (
            _real_array(values, name)
            if dtype is float
            else np.asarray(values, dtype=dtype)
        )
        try:
            result = np.broadcast_to(
                array,
                (self.frequencies.size, self.delays.size),
            ).copy()
        except ValueError as exc:
            raise ValueError(
                f"{name} must broadcast to (number of frequencies, number of delays)"
            ) from exc
        if not np.all(np.isfinite(result)):
            raise ValueError(f"{name} must be finite")
        return result

    def target_response(
        self,
        frequencies: npt.ArrayLike,
        delays: npt.ArrayLike,
        *,
        base_delay: float | None = None,
    ) -> np.ndarray:
        """
        Evaluate the complex target on a Cartesian frequency-delay grid.

        Parameters
        ----------
        frequencies : 1D :obj:`~numpy.typing.ArrayLike`
            Frequencies normalized to Nyquist.
        delays : 1D :obj:`~numpy.typing.ArrayLike`
            Fractional delays in samples.
        base_delay : :class:`float`, optional
            Designer base delay, required for the implicit delay target.

        Returns
        -------
        :class:`numpy.ndarray`
            Complex targets with one frequency per row and one delay per column.
        """
        f = _frequency_grid(frequencies)
        mu = _vector(delays, "delays")
        desired = self.desired_values
        if desired is None:
            if base_delay is None or not np.isfinite(base_delay):
                raise ValueError("the default target requires a finite base_delay")
            return np.exp(-1j * np.pi * f[:, None] * (base_delay + mu))
        if callable(desired):
            values = np.asarray(
                desired(f[:, None] * _nyquist(self.fs), mu[None, :]), dtype=complex
            )
            if not np.all(np.isfinite(values)):
                raise ValueError("desired_values must be finite")
            return np.broadcast_to(values, (f.size, mu.size)).copy()
        return desired[
            np.ix_(
                _sample_indices(f, self.frequencies), _sample_indices(mu, self.delays)
            )
        ]

    def _errors(self, designer: "FarrowDesigner") -> list[tuple]:
        desired = self.target_response(
            self.frequencies, self.delays, base_delay=designer.base_delay
        )
        # Record the same samples that enter the model, without re-evaluating
        # user callables or retaining mutable arrays from the caller.
        for index, spec in enumerate(designer._error_specs):
            if spec is self:
                designer._error_specs[index] = self._reporting_copy(desired)
        basis = designer._basis(self.frequencies, self.delays)
        components = list(designer._normalized_coefficient_components())
        return _complex_errors(basis, components, np.asarray(desired), self.weights)

    def _reporting_copy(self, desired: np.ndarray) -> "_ResponseSpecification":
        snapshot = copy(self)
        snapshot.frequencies = self.frequencies.copy()
        frequencies = self.frequencies * _nyquist(self.fs)
        delays = snapshot.delays = self.delays.copy()
        snapshot.weights = self.weights.copy()
        if callable(self.desired_values):
            function = self.desired_values

            def target(f: np.ndarray, mu: np.ndarray) -> npt.ArrayLike:
                rows = _sample_indices(f[:, 0], frequencies, allow_missing=True)
                columns = _sample_indices(mu[0], delays, allow_missing=True)
                known_f, known_mu = rows >= 0, columns >= 0
                if known_f.all() and known_mu.all():
                    return desired[np.ix_(rows, columns)]
                # On a mixed grid, only the new points take their values from
                # the current callable. Keep the samples used by the solve.
                values = np.asarray(function(f, mu), dtype=complex)
                result = np.broadcast_to(values, (rows.size, columns.size)).copy()
                result[np.ix_(known_f, known_mu)] = desired[
                    np.ix_(rows[known_f], columns[known_mu])
                ]
                return result

            snapshot.desired_values = target
        elif self.desired_values is not None:
            snapshot.desired_values = desired.copy()
        return snapshot


def _method(method: Literal["quadratic", "linear"], projection_count: int) -> None:
    _response_method(method, projection_count)


def _error_bounds(
    designer: "FarrowDesigner",
    errors: list[tuple],
    bounds: Sequence,
    method: Literal["quadratic", "linear"],
    projection_count: int,
    *,
    squared_bound: bool = False,
) -> None:
    _sampled_error_bounds(
        designer.problem,
        errors,
        bounds,
        method,
        projection_count,
        squared_bound=squared_bound,
    )


class FarrowMinimaxObjective(_ResponseSpecification, FarrowObjective):
    r"""
    Minimize the peak weighted complex error on a frequency-delay grid.

    Parameters
    ----------
    frequencies, delays : 1D :obj:`~numpy.typing.ArrayLike`
        Cartesian grid in the units of ``fs`` and in samples, respectively.
    desired_values : :obj:`~numpy.typing.ArrayLike` or :class:`~collections.abc.Callable`, optional
        Complex target broadcasting to ``(len(frequencies), len(delays))``.
        A callable receives frequency column and delay row arrays. The default
        is :math:`\exp\left[-j\pi f\left(\tau_0+\mu\right)\right]`, where :math:`\tau_0` is
        ``base_delay``. Use ``values[:, None]`` for a
        frequency-dependent vector; a 1D array varies along delay.
    weights : :obj:`~numpy.typing.ArrayLike`, default: 1
        Positive amplitude-error weights broadcasting to the grid shape.
    method : {"quadratic", "linear"}, default: "quadratic"
        Quadratic constraints give exact sampled complex-error minimax via
        :math:`W^2\left[\left(\operatorname{Re}E\right)^2+\left(\operatorname{Im}E\right)^2\right]\leq t`,
        where :math:`E=\frac{H}{g}-D` and :math:`g` is the coefficient gain.
        The reported objective is :math:`\sqrt{t}`.
        Linear constraints use a conservative inscribed polygon approximation.
    projection_count : :class:`int`, default: 16
        Number of polygon sides for the linear method. More sides reduce the
        conservatism (worst radial factor :math:`\frac{1}{\cos\left(\frac{\pi}{K}\right)}`, with :math:`K` equal to ``projection_count``).
    fs : :class:`float`, optional
        Local sample rate. Frequency inputs are in Hz when supplied and normalized
        to local Nyquist otherwise. See :doc:`/frequency-units`.

    Notes
    -----
    Bounds apply at the supplied grid only. Validate between grid points.
    All polynomial branches are optimized jointly; no Lagrange restriction is
    imposed. A Farrow design need not have exact linear phase at each delay.
    """

    def __init__(
        self,
        frequencies: npt.ArrayLike,
        delays: npt.ArrayLike,
        desired_values: npt.ArrayLike | Callable | None = None,
        weights: npt.ArrayLike = 1,
        *,
        method: Literal["quadratic", "linear"] = "quadratic",
        projection_count: int = 16,
        fs: float | None = None,
    ) -> None:
        super().__init__(frequencies, delays, desired_values, weights, fs=fs)
        _method(method, projection_count)
        self.method = method
        self.projection_count = projection_count

    def add_to_problem(self, designer: "FarrowDesigner") -> None:
        """
        Build a linear epigraph objective and response constraints.

        Parameters
        ----------
        designer : :class:`~fird.farrow.FarrowDesigner`
            Designer whose Pyomo model supplies the coefficients and constraints.
        """
        model = designer.problem
        model.error = pyo.Var(domain=pyo.NonNegativeReals)
        errors = self._errors(designer)
        _error_bounds(
            designer,
            errors,
            [model.error] * len(errors),
            self.method,
            self.projection_count,
            squared_bound=self.method == "quadratic",
        )
        model.objective = pyo.Objective(expr=model.error)

    def value(self, designer: "FarrowDesigner") -> float:
        """
        Return weighted peak amplitude error (not squared error).

        Parameters
        ----------
        designer : :class:`~fird.farrow.FarrowDesigner`
            Designer whose Pyomo model supplies the coefficients and constraints.
        """
        value = super().value(designer)
        return float(np.sqrt(max(0, value))) if self.method == "quadratic" else value

    def to_constraint(self, bound: float) -> "FarrowMinimaxConstraint":
        """
        Bound the same weighted amplitude error by *bound*.

        Parameters
        ----------
        bound : :class:`float`
            Nonnegative upper limit in the units reported by this objective.
        """
        return FarrowMinimaxConstraint(
            self.frequencies * _nyquist(self.fs),
            self.delays,
            bound,
            self.desired_values,
            self.weights,
            method=self.method,
            projection_count=self.projection_count,
            fs=self.fs,
        )


class FarrowMinimaxConstraint(_ResponseSpecification, FarrowConstraint):
    r"""
    Bound weighted complex error on a frequency-delay grid.

    Arguments follow :class:`~fird.farrow.FarrowMinimaxObjective`, with an additional ``error_bounds``
    array of nonnegative amplitude bounds broadcasting to the grid shape.
    Quadratic constraints are convex because the bound is a fixed constant.
    The linear method guarantees the bounds using an inscribed polygon.

    Parameters
    ----------
    frequencies, delays : 1D :obj:`~numpy.typing.ArrayLike`
        Cartesian grid, with frequencies in the units of ``fs`` and delays in samples.
    error_bounds : :obj:`~numpy.typing.ArrayLike`
        Nonnegative weighted amplitude bounds broadcasting to the grid shape.
    desired_values : :obj:`~numpy.typing.ArrayLike` or :class:`~collections.abc.Callable`, optional
        Complex target broadcasting to the grid shape. A callable receives
        frequency-column and delay-row arrays. Defaults to the fractional-delay
        response :math:`\exp\left[-j\pi f\left(\tau_0+\mu\right)\right]`, where :math:`\tau_0` is ``base_delay``.
    weights : :obj:`~numpy.typing.ArrayLike`, default: 1
        Positive amplitude-error weights broadcasting to the grid shape.
    method : {"quadratic", "linear"}, default: "quadratic"
        Exact circular bounds or a conservative inscribed polygon approximation.
    projection_count : :class:`int`, default: 16
        Number of polygon sides for the linear method, at least four.
    fs : :class:`float`, optional
        Local sample rate. Frequency inputs are in Hz when supplied and normalized
        to local Nyquist otherwise. See :doc:`/frequency-units`.
    """

    def __init__(
        self,
        frequencies: npt.ArrayLike,
        delays: npt.ArrayLike,
        error_bounds: npt.ArrayLike,
        desired_values: npt.ArrayLike | Callable | None = None,
        weights: npt.ArrayLike = 1,
        *,
        method: Literal["quadratic", "linear"] = "quadratic",
        projection_count: int = 16,
        fs: float | None = None,
    ) -> None:
        super().__init__(frequencies, delays, desired_values, weights, fs=fs)
        _method(method, projection_count)
        self.method = method
        self.projection_count = projection_count
        self.error_bounds = self._values(error_bounds, "error_bounds", dtype=float)
        if np.any(self.error_bounds < 0):
            raise ValueError("error_bounds must be nonnegative")

    def add_to_problem(self, designer: "FarrowDesigner") -> None:
        """
        Add hard error bounds to the model.

        Parameters
        ----------
        designer : :class:`~fird.farrow.FarrowDesigner`
            Designer whose Pyomo model supplies the coefficients and constraints.
        """
        _error_bounds(
            designer,
            self._errors(designer),
            self.error_bounds.ravel(),
            self.method,
            self.projection_count,
        )


class _UniformGrid:
    def _init_grid(
        self,
        frequency_bounds: npt.ArrayLike,
        delay_bounds: npt.ArrayLike,
        frequency_points: int,
        delay_points: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        self._frequency_bounds = _uniform_bounds(frequency_bounds, delay=False)
        self._delay_bounds = _uniform_bounds(delay_bounds, delay=True)
        return (
            np.linspace(
                *self._frequency_bounds,
                _integer(frequency_points, "frequency_points", 1),
            ),
            np.linspace(*self.delay_bounds, _integer(delay_points, "delay_points", 1)),
        )

    def _set_axis(self, bounds: npt.ArrayLike, points: int, *, delay: bool) -> None:
        endpoints = _uniform_bounds(bounds, delay=delay)
        name = "delay_points" if delay else "frequency_points"
        grid = np.linspace(*endpoints, _integer(points, name, 1))
        axis = int(delay)
        shape = [self.frequencies.size, self.delays.size]
        if grid.size != shape[axis]:
            shape[axis] = grid.size
            updates = {}
            for name in ("weights", "desired_values", "error_bounds"):
                values = getattr(self, name, None)
                if values is None or callable(values):
                    continue
                first = np.take(values, [0], axis=axis)
                if not np.all(values == first):
                    raise ValueError(
                        f"cannot resize the grid: {name} varies along this axis"
                    )
                updates[name] = np.broadcast_to(first, shape).copy()
            for name, values in updates.items():
                setattr(self, name, values)
        if delay:
            self._delay_bounds = endpoints
            self.delays = grid
        else:
            self._frequency_bounds = endpoints
            self.frequencies = grid

    @property
    def frequency_bounds(self) -> tuple[float, float]:
        """Return endpoints in the specification frequency units."""
        lo, hi = self._frequency_bounds
        return lo * _nyquist(self.fs), hi * _nyquist(self.fs)

    @frequency_bounds.setter
    def frequency_bounds(self, value: npt.ArrayLike) -> None:
        self._set_axis(
            np.asarray(value) / _nyquist(self.fs), self.frequency_points, delay=False
        )

    @property
    def delay_bounds(self) -> tuple[float, float]:
        """Return the endpoints of the sampled delay interval, in samples."""
        return self._delay_bounds

    @delay_bounds.setter
    def delay_bounds(self, value: npt.ArrayLike) -> None:
        self._set_axis(value, self.delay_points, delay=True)

    @property
    def frequency_points(self) -> int:
        """Number of frequency samples."""
        return self.frequencies.size

    @frequency_points.setter
    def frequency_points(self, value: int) -> None:
        self._set_axis(self._frequency_bounds, value, delay=False)

    @property
    def delay_points(self) -> int:
        """Number of delay samples."""
        return self.delays.size

    @delay_points.setter
    def delay_points(self, value: int) -> None:
        self._set_axis(self.delay_bounds, value, delay=True)


class FarrowUniformMinimaxObjective(_UniformGrid, FarrowMinimaxObjective):
    r"""
    Construct the objective on a uniformly spaced frequency-delay grid.

    Parameters
    ----------
    frequency_bounds : :obj:`~numpy.typing.ArrayLike`
        One frequency and zero, or an ordered pair of endpoints;
        normalized range :math:`\left[-1,1\right]`.
    frequency_points, delay_points : :class:`int`
        Number of samples on each axis, including both endpoints. A count
        of one selects the lower endpoint.
    delay_bounds : :obj:`~numpy.typing.ArrayLike`, default: 0.5
        A nonnegative half-width :math:`b` for :math:`\left[-b,b\right]`
        or an ordered pair of delay endpoints in samples.
    desired_values : :obj:`~numpy.typing.ArrayLike` or :class:`~collections.abc.Callable`, optional
        Complex target on the grid; defaults to the fractional-delay response.
    weights : :obj:`~numpy.typing.ArrayLike`, default: 1
        Positive amplitude-error weights broadcasting to the grid.
    method : {"quadratic", "linear"}, default: "quadratic"
        Exact circular bounds or a conservative polygon approximation.
    projection_count : :class:`int`, default: 16
        Number of sides for the linear method.
    fs : :class:`float`, optional
        Local sample rate. Frequency inputs are in Hz when supplied and normalized
        to local Nyquist otherwise. See :doc:`/frequency-units`.
    """

    def __init__(
        self,
        frequency_bounds: npt.ArrayLike,
        *,
        frequency_points: int,
        delay_points: int,
        delay_bounds: npt.ArrayLike = 0.5,
        desired_values: npt.ArrayLike | Callable | None = None,
        weights: npt.ArrayLike = 1,
        method: Literal["quadratic", "linear"] = "quadratic",
        projection_count: int = 16,
        fs: float | None = None,
    ) -> None:
        super().__init__(
            *self._init_grid(
                np.asarray(frequency_bounds) / _nyquist(fs),
                delay_bounds,
                frequency_points,
                delay_points,
            ),
            desired_values,
            weights,
            method=method,
            projection_count=projection_count,
        )
        self._fs = fs

    def to_constraint(self, bound: float) -> "FarrowUniformMinimaxConstraint":
        """
        Bound the same weighted amplitude error on an independently editable grid.

        Parameters
        ----------
        bound : :class:`float`
            Nonnegative upper limit in the units reported by this objective.
        """
        return FarrowUniformMinimaxConstraint(
            self.frequency_bounds,
            bound,
            frequency_points=self.frequency_points,
            delay_bounds=self.delay_bounds,
            delay_points=self.delay_points,
            desired_values=self.desired_values,
            weights=self.weights,
            method=self.method,
            projection_count=self.projection_count,
            fs=self.fs,
        )


class FarrowUniformMinimaxConstraint(_UniformGrid, FarrowMinimaxConstraint):
    r"""
    Construct the constraint on a uniformly spaced frequency-delay grid.

    Parameters
    ----------
    frequency_bounds : :obj:`~numpy.typing.ArrayLike`
        One frequency and zero, or an ordered pair of endpoints;
        normalized range :math:`\left[-1,1\right]`.
    error_bounds : :obj:`~numpy.typing.ArrayLike`
        Nonnegative weighted amplitude bounds broadcasting to the grid.
    frequency_points, delay_points : :class:`int`
        Number of samples on each axis, including both endpoints. A count
        of one selects the lower endpoint.
    delay_bounds : :obj:`~numpy.typing.ArrayLike`, default: 0.5
        A nonnegative half-width :math:`b` for :math:`\left[-b,b\right]`
        or an ordered pair of delay endpoints in samples.
    desired_values : :obj:`~numpy.typing.ArrayLike` or :class:`~collections.abc.Callable`, optional
        Complex target on the grid; defaults to the fractional-delay response.
    weights : :obj:`~numpy.typing.ArrayLike`, default: 1
        Positive amplitude-error weights broadcasting to the grid.
    method : {"quadratic", "linear"}, default: "quadratic"
        Exact circular bounds or a conservative polygon approximation.
    projection_count : :class:`int`, default: 16
        Number of sides for the linear method.
    fs : :class:`float`, optional
        Local sample rate. Frequency inputs are in Hz when supplied and normalized
        to local Nyquist otherwise. See :doc:`/frequency-units`.
    """

    def __init__(
        self,
        frequency_bounds: npt.ArrayLike,
        error_bounds: npt.ArrayLike,
        *,
        frequency_points: int,
        delay_points: int,
        delay_bounds: npt.ArrayLike = 0.5,
        desired_values: npt.ArrayLike | Callable | None = None,
        weights: npt.ArrayLike = 1,
        method: Literal["quadratic", "linear"] = "quadratic",
        projection_count: int = 16,
        fs: float | None = None,
    ) -> None:
        super().__init__(
            *self._init_grid(
                np.asarray(frequency_bounds) / _nyquist(fs),
                delay_bounds,
                frequency_points,
                delay_points,
            ),
            error_bounds,
            desired_values,
            weights,
            method=method,
            projection_count=projection_count,
        )
        self._fs = fs


# The AST validation hook cannot resolve inherited constructor parameters.
class FarrowLeastSquaresObjective(
    _ResponseSpecification, FarrowObjective
):  # numpydoc ignore=PR02
    r"""
    Minimize sampled weighted squared error.

    The objective is :math:`\sum_{i,k}W_{i,k}\left|\frac{H\left(f_i,\mu_k\right)}{g}-D_{i,k}\right|^2`.

    Here :math:`g` is the coefficient gain.

    Arguments follow :class:`~fird.farrow.FarrowMinimaxObjective` without method/projection arguments.
    Weights enter once, unlike amplitude weights in minimax specifications.
    This is a sampled sum, not an analytic integral. Quadrature weights can be
    included in ``weights`` when an approximate integral is desired.

    Parameters
    ----------
    frequencies, delays : 1D :obj:`~numpy.typing.ArrayLike`
        Cartesian grid, with frequencies in the units of ``fs`` and delays in samples.
    desired_values : :obj:`~numpy.typing.ArrayLike` or :class:`~collections.abc.Callable`, optional
        Complex target broadcasting to the grid shape. A callable receives
        frequency-column and delay-row arrays. Defaults to the fractional-delay
        response :math:`\exp\left[-j\pi f\left(\tau_0+\mu\right)\right]`, where :math:`\tau_0` is ``base_delay``.
    weights : :obj:`~numpy.typing.ArrayLike`, default: 1
        Positive squared-error weights broadcasting to the grid shape.
    fs : :class:`float`, optional
        Local sample rate. Frequency inputs are in Hz when supplied and normalized
        to local Nyquist otherwise. See :doc:`/frequency-units`.
    """

    def add_to_problem(self, designer: "FarrowDesigner") -> None:
        """
        Add a convex quadratic objective.

        Parameters
        ----------
        designer : :class:`~fird.farrow.FarrowDesigner`
            Designer whose Pyomo model supplies the coefficients and constraints.
        """
        designer.problem.objective = pyo.Objective(expr=self.expression(designer))

    def expression(self, designer: "FarrowDesigner") -> NumericValue:
        """
        Return the sampled weighted squared-error sum without adding an objective.

        Parameters
        ----------
        designer : :class:`~fird.farrow.FarrowDesigner`
            Designer supplying coefficient expressions and gain normalization.

        Returns
        -------
        :class:`~pyomo.core.expr.numeric_expr.NumericValue`
            Convex quadratic expression with weights entering once.
        """
        return pyo.quicksum(
            float(weight) * (real**2 + imag**2)
            for real, imag, weight in self._errors(designer)
        )

    def to_constraint(self, bound: float) -> "FarrowLeastSquaresConstraint":
        """
        Bound the same sampled weighted squared-error sum.

        Parameters
        ----------
        bound : :class:`float`
            Finite nonnegative upper bound on the weighted squared-error sum.
        """
        target = self.desired_values
        # A caller-owned callable need not support copying.
        memo = {id(target): target} if callable(target) else None
        return FarrowLeastSquaresConstraint._from_objective(self, bound, memo=memo)


class FarrowStopbandEnergyObjective(FarrowObjective):
    r"""
    Minimize analytically integrated weighted stopband energy.

    Integrate :math:`W\left|\frac{H\left(f,\mu\right)}{g}\right|^2` over frequency and delay.

    Here :math:`g` is the coefficient gain.

    Parameters
    ----------
    bounds : 1D :obj:`~numpy.typing.ArrayLike`
        Paired band endpoints normalized to Nyquist, e.g. ``[0.6, 1]``.
        Bands must be ordered, have positive width, and not overlap.
    delay_bounds : :class:`tuple` of :class:`float`, default: (-0.5, 0.5)
        Delay integration interval in samples, with positive width.
    weights : :class:`~numbers.Number` or 1D :obj:`~numpy.typing.ArrayLike`, default: 1
        Nonnegative constant energy weight for each frequency band.
    fs : :class:`float`, optional
        Local sample rate. Frequency inputs are in Hz when supplied and normalized
        to local Nyquist otherwise. See :doc:`/frequency-units`.

    Notes
    -----
    Both integrals are analytic. The target is zero. Gaps between frequency
    bands are excluded; the result is an integral, not an average. Frequency
    and delay intervals of length other than one scale the objective accordingly.
    """

    def __init__(
        self,
        bounds: npt.ArrayLike,
        delay_bounds: tuple[float, float] = (-0.5, 0.5),
        weights: npt.ArrayLike = 1,
        *,
        fs: float | None = None,
    ) -> None:
        bounds = _vector(bounds, "bounds") / _nyquist(fs)
        if (
            bounds.size % 2
            or np.any(bounds < 0)
            or np.any(bounds > 1)
            or np.any(np.diff(bounds) < 0)
            or np.any(bounds[1::2] <= bounds[::2])
        ):
            raise ValueError(
                "bounds must be ordered nonoverlapping band pairs in [0, 1]"
            )
        self.bounds = bounds.reshape(-1, 2)
        self.delay_bounds = _vector(delay_bounds, "delay_bounds")
        if self.delay_bounds.size != 2 or self.delay_bounds[0] >= self.delay_bounds[1]:
            raise ValueError("delay_bounds must contain two increasing endpoints")
        self.weights = np.broadcast_to(
            _real_array(weights, "weights"), (len(self.bounds),)
        ).copy()
        if (
            not np.all(np.isfinite(self.weights))
            or np.any(self.weights < 0)
            or not np.any(self.weights > 0)
        ):
            raise ValueError(
                "weights must be finite and nonnegative, with a positive weight"
            )
        self._fs = fs

    def add_to_problem(self, designer: "FarrowDesigner") -> None:
        """
        Build the exact positive semidefinite Gram quadratic form.

        Parameters
        ----------
        designer : :class:`~fird.farrow.FarrowDesigner`
            Designer whose Pyomo model supplies the coefficients and constraints.
        """
        designer.problem.objective = pyo.Objective(expr=self.expression(designer))

    def expression(self, designer: "FarrowDesigner") -> NumericValue:
        """
        Return the exact stopband-energy integral without adding an objective.

        Parameters
        ----------
        designer : :class:`~fird.farrow.FarrowDesigner`
            Designer supplying coefficients, tap offsets, and gain normalization.

        Returns
        -------
        :class:`~pyomo.core.expr.numeric_expr.NumericValue`
            Positive semidefinite Gram quadratic form integrated over frequency
            and delay, in weighted energy units.
        """
        indices = list(designer.problem.coefficients)
        powers = np.array([p for p, _ in indices])
        positions = np.array([designer.tap_offsets[p] + n for p, n in indices])
        differences = positions[:, None] - positions[None, :]
        gram = np.zeros((len(indices), len(indices)))
        for (lower, upper), weight in zip(self.bounds, self.weights, strict=True):
            width = upper - lower
            gram += (
                weight
                * width
                * np.cos(np.pi * (upper + lower) / 2 * differences)
                * np.sinc(width * differences / 2)
            )
        exponents = powers[:, None] + powers[None, :] + 1
        lower, upper = self.delay_bounds
        gram *= (upper**exponents - lower**exponents) / exponents
        coefficients = list(designer._normalized_coefficients())
        return pyo.quicksum(
            float(gram[i, j] * (1 if i == j else 2)) * coefficients[i] * coefficients[j]
            for i in range(len(indices))
            for j in range(i, len(indices))
        )

    def to_constraint(self, bound: float) -> "FarrowStopbandEnergyConstraint":
        """
        Bound the same frequency-delay energy integral.

        Parameters
        ----------
        bound : :class:`float`
            Finite nonnegative upper bound on the weighted energy integral.
        """
        return FarrowStopbandEnergyConstraint._from_objective(self, bound)


_FarrowSquaredBound = TypeVar(
    "_FarrowSquaredBound", bound="_FarrowSquaredErrorConstraint"
)


class _FarrowSquaredErrorConstraint(FarrowConstraint):
    _objective: FarrowLeastSquaresObjective | FarrowStopbandEnergyObjective

    @staticmethod
    def _checked_bound(bound: float) -> float:
        if not np.isfinite(bound) or bound < 0:
            raise ValueError("bound must be finite and nonnegative")
        return float(bound)

    @classmethod
    def _from_objective(
        cls: type[_FarrowSquaredBound],
        objective: FarrowLeastSquaresObjective | FarrowStopbandEnergyObjective,
        bound: float,
        *,
        memo: dict[int, object] | None = None,
    ) -> _FarrowSquaredBound:
        constraint = cls.__new__(cls)
        constraint.bound = cls._checked_bound(bound)
        constraint._objective = deepcopy(objective, memo)
        constraint._fs = objective.fs
        return constraint


class FarrowLeastSquaresConstraint(_FarrowSquaredErrorConstraint):
    r"""
    Bound the sampled sum of weighted squared complex response errors.

    Impose :math:`\sum_{i,k}W_{i,k}\left|\frac{H\left(f_i,\mu_k\right)}{g}-D_{i,k}\right|^2\leq\mathrm{bound}`.
    Weights enter once. The bound is in squared-error units and applies to the
    whole sampled sum; it is not an individual amplitude-error bound.

    Parameters
    ----------
    frequencies, delays : 1D :obj:`~numpy.typing.ArrayLike`
        Cartesian grid, with frequencies in the units of ``fs`` and delays in samples.
    bound : :class:`float`
        Finite nonnegative bound on the weighted squared-error sum.
    desired_values : :obj:`~numpy.typing.ArrayLike` or :class:`~collections.abc.Callable`, optional
        Complex target broadcasting to the grid. A callable receives frequency
        columns and delay rows. Defaults to the fractional-delay response,
        as in :class:`~fird.farrow.FarrowLeastSquaresObjective`.
    weights : :obj:`~numpy.typing.ArrayLike`, default: 1
        Positive squared-error weights broadcasting to the grid shape.
    fs : :class:`float`, optional
        Local sample rate. Frequency inputs are in Hz when supplied and normalized
        to local Nyquist otherwise. See :doc:`/frequency-units`.

    Notes
    -----
    Supports gain normalization and mixed fixed-point precision. Quadratic
    constraints select SCIP automatically, including for continuous designs.
    """

    _supports_complex_coefficients = True

    _objective: FarrowLeastSquaresObjective

    def target_response(
        self,
        frequencies: npt.ArrayLike,
        delays: npt.ArrayLike,
        *,
        base_delay: float | None = None,
    ) -> np.ndarray:
        """
        Evaluate the complex target on a Cartesian frequency-delay grid.

        Parameters
        ----------
        frequencies : 1D :obj:`~numpy.typing.ArrayLike`
            Frequencies normalized to Nyquist.
        delays : 1D :obj:`~numpy.typing.ArrayLike`
            Fractional delays in samples.
        base_delay : :class:`float`, optional
            Designer base delay, required for the implicit delay target.

        Returns
        -------
        :class:`numpy.ndarray`
            Complex targets with one frequency per row and one delay per column.
        """
        return self._objective.target_response(
            frequencies, delays, base_delay=base_delay
        )

    def __init__(
        self,
        frequencies: npt.ArrayLike,
        delays: npt.ArrayLike,
        bound: float,
        desired_values: npt.ArrayLike | Callable | None = None,
        weights: npt.ArrayLike = 1,
        *,
        fs: float | None = None,
    ) -> None:
        self.bound = self._checked_bound(bound)
        self._objective = FarrowLeastSquaresObjective(
            frequencies,
            delays,
            desired_values,
            weights,
            fs=fs,
        )
        self._fs = fs

    def add_to_problem(self, designer: "FarrowDesigner") -> None:
        expression = self._objective.expression(designer)
        if designer.coefficient_domain == "complex":
            expression = _diagonal_quadratic(designer.problem, expression)
        designer.problem.constraints.add(pyo.inequality(None, expression, self.bound))

    def to_objective(self) -> FarrowLeastSquaresObjective:
        """Return an independent objective preserving the grid, targets, and weights."""
        return deepcopy(self._objective)


class FarrowStopbandEnergyConstraint(_FarrowSquaredErrorConstraint):
    r"""
    Bound analytically integrated weighted Farrow stopband energy.

    Impose :math:`\int\int W\left|\frac{H\left(f,\mu\right)}{g}\right|^2\,df\,d\mu\leq\mathrm{bound}`
    over the supplied bands and delay interval. The target is zero. This is
    the same integral as :class:`~fird.farrow.FarrowStopbandEnergyObjective`,
    not an average or a pointwise amplitude bound.

    Parameters
    ----------
    bounds : 1D :obj:`~numpy.typing.ArrayLike`
        Ordered nonoverlapping band endpoint pairs in the units of ``fs``.
    bound : :class:`float`
        Finite nonnegative upper bound on the weighted energy integral.
    delay_bounds : :class:`tuple` of :class:`float`, default: (-0.5, 0.5)
        Delay integration interval in samples, with positive width.
    weights : :class:`~numbers.Number` or 1D :obj:`~numpy.typing.ArrayLike`, default: 1
        Nonnegative constant energy weight per band; at least one is positive.
    fs : :class:`float`, optional
        Local sample rate. Frequency inputs are in Hz when supplied and normalized
        to local Nyquist otherwise. See :doc:`/frequency-units`.

    Notes
    -----
    Both integrals are analytic. Gain, tap offsets, symmetry, and mixed
    fixed-point precision follow the objective formulation. Quadratic
    constraints select SCIP automatically, including for continuous designs.
    """

    _objective: FarrowStopbandEnergyObjective

    def __init__(
        self,
        bounds: npt.ArrayLike,
        bound: float,
        delay_bounds: tuple[float, float] = (-0.5, 0.5),
        weights: npt.ArrayLike = 1,
        *,
        fs: float | None = None,
    ) -> None:
        self.bound = self._checked_bound(bound)
        self._objective = FarrowStopbandEnergyObjective(
            bounds, delay_bounds, weights, fs=fs
        )
        self._fs = fs

    def add_to_problem(self, designer: "FarrowDesigner") -> None:
        designer.problem.constraints.add(
            pyo.inequality(None, self._objective.expression(designer), self.bound)
        )

    def to_objective(self) -> FarrowStopbandEnergyObjective:
        """Return an independent objective preserving the bands, interval, and weights."""
        return deepcopy(self._objective)


def _branches(
    designer: "FarrowDesigner", subfilters: Sequence[int] | None
) -> list[int]:
    result = (
        list(range(len(designer.lengths))) if subfilters is None else list(subfilters)
    )
    if not result or len(set(result)) != len(result):
        raise ValueError("subfilters must be nonempty and contain no duplicates")
    for p in result:
        _integer(p, "subfilter index")
        if p >= len(designer.lengths):
            raise ValueError("subfilter index is out of range")
    return result


class FarrowFixedCoefficientConstraint(FarrowConstraint):
    """
    Fix a coefficient identified by ``(subfilter, local tap index)``.

    Parameters
    ----------
    subfilter : :class:`int`
        Zero-based polynomial branch index.
    tap : :class:`int`
        Zero-based local tap index, excluding tap offsets.
    value : :class:`float`
        Finite physical coefficient value, exactly representable on its grid.
    """

    def __init__(self, subfilter: int, tap: int, value: float) -> None:
        self.subfilter = _integer(subfilter, "subfilter")
        self.tap = _integer(tap, "tap")
        if not np.isfinite(value):
            raise ValueError("value must be finite")
        self.value = float(value)

    def add_to_problem(self, designer: "FarrowDesigner") -> None:
        """
        Require exact representability for fixed-point designs.

        Parameters
        ----------
        designer : :class:`~fird.farrow.FarrowDesigner`
            Designer whose Pyomo model supplies the coefficients and constraints.
        """
        if (self.subfilter, self.tap) not in designer.problem.coefficients:
            raise ValueError("fixed coefficient index is out of range")
        value = self.value * designer._scales[self.subfilter]
        if designer.fractional_bits[self.subfilter] is not None:
            if not np.isclose(value, round(value), rtol=0, atol=1e-10):
                raise ValueError("fixed coefficient is not on its fractional-bit grid")
            value = round(value)
        variables = designer.problem.coefficients
        fixes = [(variables[self.subfilter, self.tap], value)]
        symmetry = designer.symmetry[self.subfilter]
        if symmetry is not None:
            mirror = designer.lengths[self.subfilter] - 1 - self.tap
            mirror_value = -value if symmetry == "odd" else value
            if mirror != self.tap:
                fixes.append((variables[self.subfilter, mirror], mirror_value))
            elif mirror_value != value:
                raise ValueError("the antisymmetric center coefficient must be zero")
        for var, native in fixes:
            low, high = _native_interval(var)
            if not low <= native <= high:
                raise ValueError(
                    "fixed coefficient conflicts with its bounds or fixed value"
                )
        for var, native in fixes:
            var.fix(native)


class FarrowDCConstraint(FarrowConstraint):
    """
    Set normalized DC gain for every delay, exactly as a polynomial identity.

    ``gain`` defaults to one: branch zero sums to ``designer.gain`` and all higher
    branches sum to zero. This applies over the entire delay axis, not a grid.

    Parameters
    ----------
    gain : :class:`float`, default: 1
        Finite DC gain relative to the designer's coefficient gain.
    """

    def __init__(self, gain: float = 1) -> None:
        if not np.isfinite(gain):
            raise ValueError("DC gain must be finite")
        self.gain = float(gain)

    def add_to_problem(self, designer: "FarrowDesigner") -> None:
        """
        Add one coefficient-sum equality per branch.

        Parameters
        ----------
        designer : :class:`~fird.farrow.FarrowDesigner`
            Designer whose Pyomo model supplies the coefficients and constraints.
        """
        for p, length in enumerate(designer.lengths):
            designer.problem.constraints.add(
                pyo.quicksum(
                    designer.problem.coefficients[p, n] / designer._scales[p]
                    for n in range(length)
                )
                == (self.gain * designer.gain if p == 0 else 0)
            )


def _indicator_taps(designer: "FarrowDesigner", p: int) -> range:
    length = designer.lengths[p]
    return range(length // 2 if designer.symmetry[p] is not None else 0, length)


def _tap_interval(
    variables: pyo.Var, p: int, n: int, mirror: int, *, antisymmetric: bool
) -> _TapInterval:
    var = variables[p, n]
    low, high = _native_interval(var)
    if n != mirror:
        other_low, other_high = _native_interval(variables[p, mirror])
        if antisymmetric:
            other_low, other_high = -other_high, -other_low
        low, high = max(low, other_low), min(high, other_high)
    elif antisymmetric:
        low = high = 0
    return var, (low, high)


def _complexity_terms(
    designer: "FarrowDesigner",
    norm: Literal["l1", "l2", "nonzero"],
    subfilters: Sequence[int] | None,
    count_mode: _CountMode = "combined",
) -> list:
    selected = _branches(designer, subfilters)
    model = designer.problem
    if norm == "l2":
        return [
            real**2 + imag**2
            for p in selected
            for n in range(designer.lengths[p])
            for real, imag in [designer.coefficient_components(p, n)]
        ]
    if norm == "l1":
        if not hasattr(model, "absolute_coefficients"):
            model.absolute_coefficients = pyo.Var(
                model.coefficients.index_set(), domain=pyo.NonNegativeReals
            )
            for (p, n), var in model.coefficients.items():
                if designer.coefficient_domain == "complex":
                    real, imag = designer.coefficient_components(p, n)
                    model.constraints.add(
                        real**2 + imag**2 <= model.absolute_coefficients[p, n] ** 2
                    )
                    continue
                physical = var / designer._scales[p]
                model.constraints.add(model.absolute_coefficients[p, n] >= physical)
                model.constraints.add(model.absolute_coefficients[p, n] >= -physical)
        return [
            model.absolute_coefficients[p, n]
            for p in selected
            for n in range(designer.lengths[p])
        ]
    return _farrow_nonzero_terms(designer, selected, count_mode)


def _farrow_nonzero_terms(
    designer: "FarrowDesigner", selected: Sequence[int], count_mode: _CountMode
) -> list[NumericValue]:
    model = designer.problem
    complex_taps = designer.coefficient_domain == "complex"
    if not complex_taps and not hasattr(model, "nonzero_coefficients"):
        # Create indicators lazily per selected branch, so unrelated branches
        # do not require coefficient bounds.
        model.nonzero_coefficients = pyo.Var(pyo.Any, domain=pyo.Binary, dense=False)
    terms = []
    for p in selected:
        for n in _indicator_taps(designer, p):
            mirror = (
                designer.lengths[p] - 1 - n if designer.symmetry[p] is not None else n
            )
            real = _tap_interval(
                model.coefficients,
                p,
                n,
                mirror,
                antisymmetric=designer.symmetry[p] == "odd",
            )
            if complex_taps:
                imag = _tap_interval(
                    model.coefficients_imag,
                    p,
                    n,
                    mirror,
                    antisymmetric=designer.symmetry[p] in ("odd", "conjugate"),
                )
                count = _complex_nonzero_count(model, (p, n), real, imag, count_mode)
            else:
                if (p, n) not in model.nonzero_coefficients:
                    var, bounds = real
                    _link_nonzero(
                        model.constraints, var, model.nonzero_coefficients[p, n], bounds
                    )
                count = model.nonzero_coefficients[p, n]
            terms.append(count if n == mirror else 2 * count)
    return terms


class FarrowCoefficientObjective(FarrowObjective):
    r"""
    Minimize coefficient L1 norm, squared L2 norm, or nonzero tap count.

    The absolute-value sum is the :math:`\ell_1` coefficient norm.

    All taps are counted, including symmetric copies; this is a tap count, not
    an implementation-specific count of unique multipliers. Nonzero count uses
    binary indicators and requires finite bounds only on taps that can be
    either zero or nonzero. ``subfilters``
    optionally selects branches. The :math:`\ell_1` norm is a convex surrogate for sparsity.

    Parameters
    ----------
    norm : {"l1", "l2", "nonzero"}, default: "l1"
        Absolute-value sum, squared L2 norm, or nonzero tap count.
        L2 energy sums squared magnitudes of physical taps, including gain,
        and supports real or complex taps on continuous or fixed-point grids.
        For complex taps, L1 sums tap magnitudes and L2 sums squared magnitudes.
    subfilters : :class:`~collections.abc.Sequence` of :class:`int`, optional
        Selected polynomial branch indices. Defaults to all branches.
    count_mode : {"combined", "separate"}, default: "combined"
        For the nonzero count, count a complex tap once if either component
        is nonzero, or count its nonzero components separately.
    """

    _supports_complex_coefficients = True

    def __init__(
        self,
        norm: Literal["l1", "l2", "nonzero"] = "l1",
        *,
        subfilters: Sequence[int] | None = None,
        count_mode: _CountMode = "combined",
    ) -> None:
        if norm not in ("l1", "l2", "nonzero"):
            raise ValueError("norm must be 'l1', 'l2', or 'nonzero'")
        self.norm, self.subfilters = norm, subfilters
        _validate_count_mode(count_mode)
        if norm != "nonzero" and count_mode != "combined":
            raise ValueError("separate counting requires norm='nonzero'")
        self.count_mode = count_mode

    def add_to_problem(self, designer: "FarrowDesigner") -> None:
        """
        Add the complexity objective.

        Parameters
        ----------
        designer : :class:`~fird.farrow.FarrowDesigner`
            Designer whose Pyomo model supplies the coefficients and constraints.
        """
        designer.problem.objective = pyo.Objective(
            expr=pyo.quicksum(
                _complexity_terms(designer, self.norm, self.subfilters, self.count_mode)
            )
        )

    def to_constraint(self, bound: float) -> "FarrowCoefficientConstraint":
        """
        Limit the same norm or tap count.

        Parameters
        ----------
        bound : :class:`float`
            Finite nonnegative upper limit. For L2 this is the norm radius;
            its square bounds the energy reported by this objective.
        """
        return FarrowCoefficientConstraint(
            bound, self.norm, subfilters=self.subfilters, count_mode=self.count_mode
        )


def _filter_orders(
    designer: "FarrowDesigner", subfilters: Sequence[int] | None
) -> list:
    selected = _branches(designer, subfilters)
    _complexity_terms(designer, "nonzero", selected)
    model = designer.problem
    if not hasattr(model, "subfilter_orders"):
        model.subfilter_orders = pyo.Var(
            pyo.Any, domain=pyo.NonNegativeIntegers, dense=False
        )
    for p in selected:
        if p in model.subfilter_orders:
            continue
        order = model.subfilter_orders[p]
        order.setub(designer.lengths[p] - 1)
        for n in _indicator_taps(designer, p):
            weight = (
                n
                if designer.symmetry[p] is None
                else abs(2 * n - (designer.lengths[p] - 1))
            )
            model.constraints.add(order >= weight * model.nonzero_coefficients[p, n])
    return [model.subfilter_orders[p] for p in selected]


class FarrowFilterOrderObjective(FarrowObjective):
    r"""
    Minimize the total or maximum order of selected Farrow subfilters.

    Supplied lengths in :class:`~fird.farrow.FarrowDesigner` are upper bounds.
    Binary nonzero indicators :math:`z_{p,n}` give branch-order constraints
    :math:`N_p\geq w_{p,n}z_{p,n}`. For nonsymmetric branches,
    :math:`w_{p,n}=n`: order is the last active local tap index. For symmetric
    or antisymmetric branches, :math:`w_{p,n}=\left|2n-\left(L_p-1\right)\right|`:
    equal outer zero padding is removed and length parity is preserved.
    All-zero branches have order zero in either case.

    Minimize :math:`\sum_pN_p` for ``"total"`` or introduce
    :math:`T\geq N_p` and minimize :math:`T` for ``"maximum"``.
    This is a mixed-integer linear formulation when response constraints are
    linear. Finite coefficient bounds from :class:`~fird.bound.FarrowBound`
    are required only for selected taps that can be either zero or nonzero.
    Existing nonzero indicators are reused.
    Tap offsets and the polynomial order are excluded from the cost. Returned
    subfilter arrays retain their supplied lengths, offsets, and delays.

    Parameters
    ----------
    aggregation : {"total", "maximum"}, default: "total"
        Minimize the sum or the largest subfilter order.
    subfilters : :class:`~collections.abc.Sequence` of :class:`int`, optional
        Selected branches, defaulting to all branches in polynomial order.
    """

    def __init__(
        self,
        aggregation: Literal["total", "maximum"] = "total",
        *,
        subfilters: Sequence[int] | None = None,
    ) -> None:
        if aggregation not in ("total", "maximum"):
            raise ValueError("aggregation must be 'total' or 'maximum'")
        self.aggregation = aggregation
        self.subfilters = None if subfilters is None else tuple(subfilters)

    def add_to_problem(self, designer: "FarrowDesigner") -> None:
        orders = _filter_orders(designer, self.subfilters)
        model = designer.problem
        if self.aggregation == "total":
            expression = pyo.quicksum(orders)
        else:
            model.maximum_order = pyo.Var(
                domain=pyo.NonNegativeIntegers,
                bounds=(0, max(order.ub for order in orders)),
            )
            for order in orders:
                model.constraints.add(model.maximum_order >= order)
            expression = model.maximum_order
        model.objective = pyo.Objective(expr=expression)

    def to_constraint(self, bound: int) -> "FarrowFilterOrderConstraint":
        """
        Limit the same total or maximum subfilter order.

        Parameters
        ----------
        bound : :class:`int`
            Nonnegative upper limit in filter-order units.
        """
        return FarrowFilterOrderConstraint(
            bound, self.aggregation, subfilters=self.subfilters
        )


class FarrowFilterOrderConstraint(FarrowConstraint):
    r"""
    Limit the total order of selected Farrow subfilters.

    By default, impose :math:`\sum_pN_p\leq B`. With ``aggregation="maximum"``,
    impose :math:`N_p\leq B` on every selected branch instead. Order and
    symmetry conventions match :class:`~fird.farrow.FarrowFilterOrderObjective`.
    Finite :class:`~fird.bound.FarrowBound` endpoints are required for selected
    branches. Order variables and binary indicators are shared with other
    order objectives and constraints, including overlapping branch selections.

    Parameters
    ----------
    bound : :class:`int`
        Nonnegative upper bound on the total or maximum subfilter order.
    aggregation : {"total", "maximum"}, default: "total"
        Limit the sum or the largest subfilter order.
    subfilters : :class:`~collections.abc.Sequence` of :class:`int`, optional
        Selected branches, defaulting to all branches in polynomial order.
    """

    def __init__(
        self,
        bound: int,
        aggregation: Literal["total", "maximum"] = "total",
        *,
        subfilters: Sequence[int] | None = None,
    ) -> None:
        self.bound = _integer(bound, "bound")
        if aggregation not in ("total", "maximum"):
            raise ValueError("aggregation must be 'total' or 'maximum'")
        self.aggregation = aggregation
        self.subfilters = None if subfilters is None else tuple(subfilters)

    def add_to_problem(self, designer: "FarrowDesigner") -> None:
        orders = _filter_orders(designer, self.subfilters)
        if self.aggregation == "total":
            designer.problem.constraints.add(pyo.quicksum(orders) <= self.bound)
        else:
            for order in orders:
                designer.problem.constraints.add(order <= self.bound)


class FarrowCoefficientConstraint(FarrowConstraint):
    r"""
    Limit coefficient L1 norm, L2 norm, or nonzero tap count.

    The absolute-value sum is the :math:`\ell_1` coefficient norm.

    Parameters
    ----------
    bound : :class:`float`
        Finite nonnegative upper bound on the norm or tap count. For L2 this
        is a radius: the squared energy is bounded by its square.
    norm : {"l1", "l2", "nonzero"}, default: "l1"
        Absolute-value sum, L2 norm, or nonzero tap count. L1 and L2 include gain
        and count all selected local taps, using magnitudes for complex taps.
    subfilters : :class:`~collections.abc.Sequence` of :class:`int`, optional
        Selected polynomial branch indices. Defaults to all branches.
    count_mode : {"combined", "separate"}, default: "combined"
        For a nonzero budget, charge one unit per active complex tap or
        one unit per nonzero real or imaginary component.

    See Also
    --------
    fird.farrow.FarrowCoefficientObjective
    """

    _supports_complex_coefficients = True

    def __init__(
        self,
        bound: float,
        norm: Literal["l1", "l2", "nonzero"] = "l1",
        *,
        subfilters: Sequence[int] | None = None,
        count_mode: _CountMode = "combined",
    ) -> None:
        if not np.isfinite(bound) or bound < 0:
            raise ValueError("bound must be finite and nonnegative")
        if norm not in ("l1", "l2", "nonzero"):
            raise ValueError("norm must be 'l1', 'l2', or 'nonzero'")
        if norm == "l2" and bound > np.sqrt(np.finfo(float).max):
            raise ValueError("squared bound must be finite")
        self.bound, self.norm, self.subfilters = float(bound), norm, subfilters
        _validate_count_mode(count_mode)
        if norm != "nonzero" and count_mode != "combined":
            raise ValueError("separate counting requires norm='nonzero'")
        self.count_mode = count_mode

    def add_to_problem(self, designer: "FarrowDesigner") -> None:
        """
        Add the norm or tap-count bound.

        Parameters
        ----------
        designer : :class:`~fird.farrow.FarrowDesigner`
            Designer whose Pyomo model supplies the coefficients and constraints.
        """
        designer.problem.constraints.add(
            pyo.quicksum(
                _complexity_terms(designer, self.norm, self.subfilters, self.count_mode)
            )
            <= (self.bound**2 if self.norm == "l2" else self.bound)
        )

    def to_objective(self) -> FarrowCoefficientObjective:
        """
        Return the matching coefficient objective.

        Returns
        -------
        :class:`~fird.farrow.FarrowCoefficientObjective`
            Objective preserving the norm and selected branches. L2 objectives
            report squared energy.
        """
        return FarrowCoefficientObjective(
            self.norm, subfilters=self.subfilters, count_mode=self.count_mode
        )


class FarrowDesigner:
    r"""
    Optimize the coefficients of a polynomial Farrow filter jointly.

    Its transfer function is :math:`H\left(z,\mu\right)=\sum_{p=0}^{P}\mu^p C_p\left(z\right)`.

    Parameters
    ----------
    lengths : :class:`~collections.abc.Sequence` of :class:`int`
        Number of taps in each subfilter (not orders). Polynomial order is
        ``len(lengths)-1``. Different lengths, including mixed parity, are valid.
        With :class:`~fird.farrow.FarrowFilterOrderObjective`, these lengths
        set the upper bounds on subfilter orders.
    objective : :class:`~fird.farrow.FarrowObjective`
        Peak error, sampled least squares, integrated energy, or complexity.
    constraints : :class:`~fird.farrow.FarrowConstraint` or :class:`~collections.abc.Sequence`, optional
        Hard response, coefficient, norm, tap-count, or exact DC constraints.
    bounds : :class:`~fird.bound.FarrowBound` or :class:`~fird.bound.FarrowComplexBound`, optional
        Native bounds on actual coefficient values, including gain.
        Complex designs require :class:`~fird.bound.FarrowComplexBound` with
        separate component intervals.
    tap_offsets : :class:`~collections.abc.Sequence` of :class:`int`, optional
        Nonnegative starting tap of each branch. Defaults to half the difference
        from the longest branch length, rounded down to a whole sample.
        For lengths [9, 7, 5] this gives [0, 1, 2]. Pass zeros for left alignment.
    fractional_bits : :class:`int` or :class:`~collections.abc.Sequence` of :class:`int` or :obj:`None`, optional
        Fractional bits per branch. None uses continuous coefficients. An integer
        applies to all branches; a sequence allows mixed continuous/integer branches.
        For complex taps, each branch's precision applies to both components.
    coefficient_domain : {"real", "complex"}, default: "real"
        Complex taps use real and imaginary component variables, or integer
        grid indices when that branch has a fractional-bit count.
        Supports sampled response specifications and SPT digit models.
    symmetry : {"alternating", "conjugate"} or :class:`~collections.abc.Sequence`, optional
        Default imposes no symmetry. "alternating" means even symmetry for even
        powers and odd symmetry for odd powers. A sequence contains None,
        "even", "odd", or "conjugate" for each branch. Conjugate symmetry
        makes real components even and imaginary components odd; the string
        "conjugate" applies it to every branch. Symmetry is local to each branch;
        use offsets to align centers when desired.
        See :ref:`fir-complex-symmetry` and :ref:`ref-bruekers2009`.
    base_delay : :class:`float`, optional
        Fixed part of the default target delay. Defaults to half the maximum
        occupied tap index. Actual target delay is :math:`\tau_0+\mu`, where :math:`\tau_0` is ``base_delay``.
    gain : :class:`float`, default: 1
        Positive coefficient gain. Responses/objectives use :math:`\frac{H}{g}`, where :math:`g` is ``gain``; coefficient
        bounds and complexity use actual coefficients on their original grids.

    Notes
    -----
    ``problem`` exposes the Pyomo model for additional application-specific
    constraints. Its ``coefficients[p,n]`` variables are integer grid indices
    when fractional_bits is set; use ``coefficient(p,n)`` for actual values.
    For complex designs, ``coefficients[p,n]`` and ``coefficients_imag[p,n]``
    are the real and imaginary component variables; use
    ``coefficient_components(p,n)`` for their physical expressions.
    Quadratic constraints select SCIP by default, including continuous designs.
    Linear models use HiGHS; integer quadratic objectives also select SCIP.
    """

    def __init__(
        self,
        lengths: Sequence[int],
        objective: FarrowObjective,
        constraints: FarrowConstraint | Sequence[FarrowConstraint] | None = None,
        *,
        bounds: "FarrowBound | FarrowComplexBound | None" = None,
        tap_offsets: Sequence[int] | None = None,
        fractional_bits: int | Sequence[int | None] | None = None,
        coefficient_domain: Literal["real", "complex"] = "real",
        symmetry: Literal["alternating", "conjugate"]
        | Sequence[Literal["even", "odd", "conjugate"] | None]
        | None = None,
        base_delay: float | None = None,
        gain: float = 1,
    ) -> None:
        self.lengths = tuple(_integer(n, "subfilter length", 1) for n in lengths)
        if not self.lengths:
            raise ValueError("lengths must contain at least one subfilter")
        count = len(self.lengths)
        if tap_offsets is None:
            longest = max(self.lengths)
            self.tap_offsets = tuple((longest - length) // 2 for length in self.lengths)
        else:
            self.tap_offsets = tuple(_integer(n, "tap offset") for n in tap_offsets)
        if len(self.tap_offsets) != count:
            raise ValueError("tap_offsets must have one entry per subfilter")
        if fractional_bits is None or isinstance(fractional_bits, Integral):
            fractional_bits = [fractional_bits] * count
        self.fractional_bits = tuple(
            None if n is None else _integer(n, "fractional_bits")
            for n in fractional_bits
        )
        if len(self.fractional_bits) != count:
            raise ValueError("fractional_bits must have one entry per subfilter")
        if coefficient_domain not in ("real", "complex"):
            raise ValueError("coefficient_domain must be 'real' or 'complex'")
        self.coefficient_domain = coefficient_domain
        self._scales = tuple(1 if n is None else 2**n for n in self.fractional_bits)
        if not np.isfinite(gain) or gain <= 0:
            raise ValueError("gain must be finite and positive")
        self.gain = float(gain)
        self._response_length = max(
            o + n for o, n in zip(self.tap_offsets, self.lengths, strict=True)
        )
        self.base_delay = (
            (self._response_length - 1) / 2 if base_delay is None else float(base_delay)
        )
        if not np.isfinite(self.base_delay):
            raise ValueError("base_delay must be finite")
        if symmetry is None:
            symmetry = [None] * count
        elif isinstance(symmetry, str):
            if symmetry == "alternating":
                symmetry = ["even" if p % 2 == 0 else "odd" for p in range(count)]
            elif symmetry == "conjugate":
                symmetry = ["conjugate"] * count
            else:
                raise ValueError(
                    "symmetry must be None, 'alternating', 'conjugate', or a sequence"
                )
        symmetry = tuple(symmetry)
        if len(symmetry) != count or any(
            s not in (None, "even", "odd", "conjugate") for s in symmetry
        ):
            raise ValueError(
                "symmetry must have None, 'even', 'odd', or 'conjugate' for each subfilter"
            )
        self.symmetry = symmetry
        if not isinstance(objective, FarrowObjective):
            raise TypeError("objective must be a FarrowObjective")
        self._objective = objective
        model = self.problem = pyo.ConcreteModel(name="Farrow")
        indices = [
            (p, n) for p, length in enumerate(self.lengths) for n in range(length)
        ]
        model.coefficients = pyo.Var(
            indices,
            domain=lambda _, p, n: (
                pyo.Reals if self.fractional_bits[p] is None else pyo.Integers
            ),
        )
        if coefficient_domain == "complex":
            model.coefficients_imag = pyo.Var(
                indices,
                domain=lambda _, p, n: (
                    pyo.Reals if self.fractional_bits[p] is None else pyo.Integers
                ),
            )
        model.constraints = pyo.ConstraintList()
        for p, kind in enumerate(symmetry):
            if kind is not None:
                sign = -1 if kind == "odd" else 1
                imag_sign = -1 if kind in ("odd", "conjugate") else 1
                for n in range((self.lengths[p] + 1) // 2):
                    mirror = self.lengths[p] - 1 - n
                    if n != mirror or sign == -1:
                        model.constraints.add(
                            model.coefficients[p, n]
                            == sign * model.coefficients[p, mirror]
                        )
                    if coefficient_domain == "complex" and (
                        n != mirror or imag_sign == -1
                    ):
                        model.constraints.add(
                            model.coefficients_imag[p, n]
                            == imag_sign * model.coefficients_imag[p, mirror]
                        )
        constraints = (
            []
            if constraints is None
            else [constraints]
            if isinstance(constraints, FarrowConstraint)
            else list(constraints)
        )
        if any(not isinstance(c, FarrowConstraint) for c in constraints):
            raise TypeError("constraints must contain FarrowConstraint instances")
        self._response_fs = _common_fs([objective, *constraints])
        self._error_specs = list(_default_error_specs([objective], constraints))
        self._design_base_delay = self.base_delay
        if coefficient_domain == "complex" and not all(
            s._supports_complex_coefficients for s in [objective, *constraints]
        ):
            raise ValueError(
                "complex design requires sampled response objectives and constraints, L1/L2 or nonzero tap specifications, or SPT specifications"
            )
        # Establish native bounds before constraints or objectives need indicators.
        if bounds is not None:
            from fird.bound import FarrowComplexBound  # noqa: PLC0415 -- bound imports FarrowDesigner

            if coefficient_domain == "complex":
                if not isinstance(bounds, FarrowComplexBound):
                    raise ValueError(
                        "complex design requires FarrowComplexBound component bounds"
                    )
                bounds.apply_to(
                    model.coefficients, model.coefficients_imag, self.fractional_bits
                )
            else:
                if isinstance(bounds, FarrowComplexBound):
                    raise ValueError("FarrowComplexBound requires complex coefficients")
                bounds.apply_to(model.coefficients, self.fractional_bits)
        # A fixed tap is input to digit and nonzero models, independent of
        # where its specification appears in the supplied constraint list.
        for constraint in sorted(
            constraints,
            key=lambda spec: not isinstance(spec, FarrowFixedCoefficientConstraint),
        ):
            constraint.add_to_problem(self)
        objective.add_to_problem(self)

    @property
    def polynomial_order(self) -> int:
        """Polynomial order in the delay parameter."""
        return len(self.lengths) - 1

    def coefficient(self, subfilter: int, tap: int) -> NumericValue:
        """
        Return the Pyomo expression for an actual, unnormalized coefficient.

        Parameters
        ----------
        subfilter : :class:`int`
            Zero-based polynomial branch index.
        tap : :class:`int`
            Zero-based local tap index, excluding tap offsets.
        """
        if self.coefficient_domain == "complex":
            raise ValueError("use coefficient_components() for complex coefficients")
        return self.problem.coefficients[subfilter, tap] / self._scales[subfilter]

    def coefficient_components(self, subfilter: int, tap: int) -> tuple:
        """
        Return real and imaginary Pyomo expressions in physical coefficient units.

        Parameters
        ----------
        subfilter : :class:`int`
            Zero-based polynomial branch index.
        tap : :class:`int`
            Zero-based local tap index, excluding tap offsets.
        """
        real = self.problem.coefficients[subfilter, tap] / self._scales[subfilter]
        imag = (
            self.problem.coefficients_imag[subfilter, tap] / self._scales[subfilter]
            if self.coefficient_domain == "complex"
            else 0
        )
        return real, imag

    def _normalized_coefficient_components(self) -> Iterator[tuple]:
        for p, n in self.problem.coefficients:
            real, imag = self.coefficient_components(p, n)
            yield real / self.gain, imag / self.gain

    def _normalized_coefficients(self) -> Iterator[NumericValue]:
        for p, n in self.problem.coefficients:
            yield self.coefficient(p, n) / self.gain

    def _basis(self, frequencies: npt.ArrayLike, delays: npt.ArrayLike) -> np.ndarray:
        f = np.asarray(frequencies, dtype=float)[:, None]
        mu = np.asarray(delays, dtype=float)[None, :]
        return np.stack(
            [
                mu**p * np.exp(-1j * np.pi * f * (self.tap_offsets[p] + n))
                for p, n in self.problem.coefficients
            ],
            axis=-1,
        )

    def is_convex(self) -> bool:
        """
        Return whether the current continuous model is recognized as convex.

        Returns
        -------
        :class:`bool`
            True for recognized convex linear/quadratic objectives and
            constraints, including active user additions. Unfixed discrete
            variables and unrecognized nonlinear expressions return False.
            Fixed variables are substituted; quadratic curvature uses numerical
            eigenvalue tolerances. This does not test feasibility.
        """
        return _is_convex(self.problem)

    def _seed_subfilters(self, branches: Sequence[npt.ArrayLike]) -> set[int]:
        if len(branches) != len(self.lengths):
            raise ValueError(
                "initial_coefficients must contain one array per subfilter"
            )
        complex_taps = self.coefficient_domain == "complex"
        taps = [
            _initial_taps(values, length, complex_taps=complex_taps)
            for values, length in zip(branches, self.lengths, strict=True)
        ]
        start_ids = set()
        for p, branch in enumerate(taps):
            kind = self.symmetry[p]
            components = [
                (self.problem.coefficients, branch.real, -1 if kind == "odd" else 1)
            ]
            if complex_taps:
                components.append(
                    (
                        self.problem.coefficients_imag,
                        branch.imag,
                        -1 if kind in ("odd", "conjugate") else 1,
                    )
                )
            for variables, component, sign in components:
                values = component
                branch_vars = [variables[p, n] for n in range(len(branch))]
                lower = np.array(
                    [
                        v.value if v.fixed else v.lb if v.has_lb() else -np.inf
                        for v in branch_vars
                    ]
                )
                upper = np.array(
                    [
                        v.value if v.fixed else v.ub if v.has_ub() else np.inf
                        for v in branch_vars
                    ]
                )
                if kind is not None:
                    values = 0.5 * values + sign * 0.5 * values[::-1]
                    # Respect the bounds of both copies, including fixed taps.
                    mirror_lo, mirror_hi = (
                        (lower, upper) if sign > 0 else (-upper, -lower)
                    )
                    lower = np.maximum(lower, mirror_lo[::-1])
                    upper = np.minimum(upper, mirror_hi[::-1])
                native = values * self._scales[p]
                if self.fractional_bits[p] is not None:
                    native = np.rint(native)
                    lower, upper = np.ceil(lower), np.floor(upper)
                for var, value, valid in zip(
                    branch_vars,
                    np.clip(native, lower, upper),
                    lower <= upper,
                    strict=True,
                ):
                    if valid and not var.fixed:
                        var.set_value(value)
                        start_ids.add(id(var))
        return start_ids

    def solve(
        self,
        solver: str | OptSolver | None = None,
        *,
        solver_options: dict[str, object] | None = None,
        max_time: float | None = None,
        initial_coefficients: Sequence[npt.ArrayLike] | None = None,
        objective_scale: float = 1,
        constraint_scale: float = 1,
        log: LogDestination = False,
        verbose: bool = False,
    ) -> SolverResults:
        """
        Solve using SCIP for quadratic constraints/MIQP, HiGHS otherwise.

        Explicit Pyomo solver names or configured solver instances override
        automatic selection. Return Pyomo results; inspect their termination
        condition before reading coefficients.

        Parameters
        ----------
        solver : :class:`str` or :class:`~pyomo.opt.base.solvers.OptSolver`, optional
            Solver name or configured instance. None selects a solver automatically.
        solver_options : :class:`dict`, optional
            Solver-native options for this call only. The log argument controls
            native logging settings.
        max_time : :class:`float`, optional
            Positive time limit in seconds per solver invocation. Overrides the
            corresponding native solver option when supplied.
        initial_coefficients : :class:`~collections.abc.Sequence` of :obj:`~numpy.typing.ArrayLike`, optional
            Unpadded subfilters in physical units and increasing polynomial
            order, as returned by :meth:`get_subfilters`. Each branch is
            projected onto its symmetry and coefficient bounds. Fixed-point
            components are rounded on that branch's grid (ties to even).
            SPT digit variables are initialized from these rounded coefficients
            when present. HiGHS and SCIP receive a partial start without an error
            or objective value. Other
            constraints can make a hint infeasible; the solver may repair or
            ignore it without restricting the solution.
        objective_scale : :class:`float`, default: 1
            Finite positive multiplier on the complete objective during this solve.
            Reported objective values retain their original units. Raw solver
            results, including objective bounds, use the scaled objective units.
        constraint_scale : :class:`float`, default: 1
            Finite positive multiplier on every active constraint body and its
            endpoints during this solve. Includes auxiliary and user constraints;
            variable bounds and domains are unchanged. Both scales are temporary
            and the original expressions are restored even if the solver fails.
            See :ref:`solver-scaling` for numerical tolerance considerations.
        log : :class:`bool`, :class:`~io.TextIOBase`, or :class:`~logging.Logger`, default: False
            Suppress solver progress with False, stream to stdout with True,
            or send output to a writable text stream or logger (INFO level).
            Native logging options and configured output routing are restored
            after the call. Python warnings are controlled separately.
        verbose : :class:`bool`, default: False
            Include local DEBUG details such as individual variable fixings.
            Requires an enabled log destination; logger filters still apply.
        """
        with _factored_objective(self.problem, self.coefficient_domain == "complex"):
            if solver is None:
                solver = _default_solver(self.problem)
            if isinstance(solver, str):
                solver = pyo.SolverFactory(solver)
            solve_options = {}
            if initial_coefficients is not None:
                start_ids = self._seed_subfilters(initial_coefficients)
                _seed_spt(self.problem, start_ids)
                solver, solve_options = _start_solver(solver, start_ids)
            with _solver_logging(
                solver, log, verbose, solver_options, max_time
            ) as progress:
                _model_progress(self.problem, progress)
                progress.info("Solving Farrow model with %s", _solver_name(solver))
                with _solver_scaling(self.problem, objective_scale, constraint_scale):
                    result = solver.solve(
                        self.problem, tee=progress.tee, **solve_options
                    )
                progress.info(
                    "Farrow solve finished: %s", result.solver.termination_condition
                )
                return result

    @property
    def objective_value(self) -> float:
        """Reported objective; minimax values are weighted amplitude errors."""
        return self._objective.value(self)

    def get_subfilters(self, *, padded: bool = False) -> tuple[np.ndarray, ...]:
        """
        Return actual coefficients in increasing polynomial order.

        Default arrays retain their different local lengths; offsets are in
        ``tap_offsets``. With padded=True, insert leading/trailing zeros so
        every array spans the common physical tap axis.

        Parameters
        ----------
        padded : :class:`bool`, default: False
            Pad each branch with zeros to span the common physical tap axis.
        """
        result = []
        for p, length in enumerate(self.lengths):
            components = [self.coefficient_components(p, n) for n in range(length)]
            values = np.array(
                [_solution_value(real) for real, _ in components], dtype=float
            )
            if self.coefficient_domain == "complex":
                values = values + 1j * np.array(
                    [_solution_value(imag) for _, imag in components]
                )
            if padded:
                offset = self.tap_offsets[p]
                values = np.pad(
                    values, (offset, self._response_length - offset - length)
                )
            result.append(values)
        return tuple(result)

    def get_impulse_response(self, delay: float) -> np.ndarray:
        """
        Evaluate the polynomial at one delay, retaining actual coefficient gain.

        Parameters
        ----------
        delay : :class:`float`
            Finite variable delay in samples, excluding base_delay.
        """
        if not np.isfinite(delay):
            raise ValueError("delay must be finite")
        # Horner evaluation also avoids allocating powers for large orders.
        result = np.zeros(self._response_length)
        for values in reversed(self.get_subfilters(padded=True)):
            result = result * delay + values
        return result

    @property
    def spt_term_counts(self) -> dict:
        """
        Return solved digit counts for modeled coefficients, sorted by key.

        Keys are (branch, local tap), with the component appended for complex taps.
        Only modeled entries are included; no digit model gives an empty dictionary.
        """
        return _spt_term_counts(self.problem)

    @property
    def hardware_cost_breakdown(self) -> dict[str, int]:
        """
        Return unweighted counts from the solved hardware model.

        Without an adder model, sum direct-form multipliers (one per nonzero
        independent tap), structural adders, and registers across branches.
        An adder model reports multiplier_adders instead. Counts exclude the
        polynomial evaluation stage. Modeled register counts can have slack.
        """
        costs = _hardware_cost_breakdown(self.problem, 1)
        if "structural_adders" not in costs:
            if self.coefficient_domain == "complex":
                raise ValueError("Hardware costs are not defined for complex taps")
            branches = [
                (taps, symmetry is not None)
                for taps, symmetry in zip(
                    self.get_subfilters(), self.symmetry, strict=True
                )
            ]
            return _direct_costs(costs, branches, 1)
        return costs

    def _response_error_data(
        self,
        *,
        frequencies: npt.ArrayLike | None,
        target: npt.ArrayLike | Callable | None,
        spec: object,
        nyquist: float,
        weighted: bool,
        delays: npt.ArrayLike | None,
    ) -> _ErrorData:
        return _error_data(
            self._error_specs,
            spec,
            frequencies,
            target,
            nyquist=nyquist,
            weighted=weighted,
            response=self.frequency_response,
            delays=delays,
            base_delay=self._design_base_delay if spec is None else self.base_delay,
        )

    def response_error(
        self,
        frequencies: npt.ArrayLike | None = None,
        target: npt.ArrayLike | Callable | None = None,
        *,
        spec: FarrowObjective | FarrowConstraint | None = None,
        weighted: bool = False,
        delays: npt.ArrayLike | None = None,
        fs: float | None = None,
    ) -> np.ndarray:
        """
        Return the gain-normalized designed response minus the target in its native units.

        Parameters
        ----------
        frequencies : :obj:`~numpy.typing.ArrayLike`, optional
            Frequencies in Hz or, by default, normalized to Nyquist.
            Defaults to the design samples
            or a grid within each specified band.
        target : :obj:`~numpy.typing.ArrayLike` or :class:`~collections.abc.Callable`, optional
            Override target values on the evaluation grid. A callable receives frequencies
            in the same units as that grid. By default use
            the selected specification; sampled targets are not interpolated.
        spec : :class:`~fird.farrow.FarrowObjective` or :class:`~fird.farrow.FarrowConstraint`, optional
            Override the response objective or resolve ambiguity. If no objective
            defines a target, use the target-bearing constraints.
        weighted : :class:`bool`, optional
            Multiply the residual by the specification weight, without squaring or summing.
        delays : :obj:`~numpy.typing.ArrayLike`, optional
            Variable delays; defaults to the specification delay grid.
        fs : :class:`float`, optional
            Local sample rate for frequencies in Hz. Omit for local Nyquist units.

        Returns
        -------
        :class:`~numpy.ndarray`
            Residuals indexed by frequency and delay.
        """
        data = self._response_error_data(
            frequencies=frequencies,
            target=target,
            spec=spec,
            nyquist=_nyquist(fs),
            weighted=weighted,
            delays=delays,
        )
        return data.residual

    def plot_response_error(
        self,
        ax: "Axes | None" = None,
        frequencies: npt.ArrayLike | None = None,
        target: npt.ArrayLike | Callable | None = None,
        *,
        fs: _PlotRate = _UNSET,
        spec: FarrowObjective | FarrowConstraint | None = None,
        weighted: bool = False,
        delays: npt.ArrayLike | None = None,
        view: ErrorView = "absolute",
        over_delays: Literal["each", "peak"] = "each",
        **kwargs: object,
    ) -> list["Line2D"]:
        """
        Plot the response residual without connecting disjoint specification bands.

        Parameters
        ----------
        ax : :class:`~matplotlib.axes.Axes`, optional
            Destination axes. Defaults to the current axes.
        frequencies : :obj:`~numpy.typing.ArrayLike`, optional
            Frequencies in the units selected by ``fs``.
            Defaults to the design samples
            or a grid within each specified band.
        target : :obj:`~numpy.typing.ArrayLike` or :class:`~collections.abc.Callable`, optional
            Override target values on the evaluation grid. A callable receives frequencies
            in the same units as that grid. By default use
            the selected specification; sampled targets are not interpolated.
        fs : :class:`float`, optional
            Sample rate for the axis and supplied grid. Defaults to the common rate
            of the selected response specifications, or normalized if not unique.
            Explicit None always selects normalized frequencies.
        spec : :class:`~fird.farrow.FarrowObjective` or :class:`~fird.farrow.FarrowConstraint`, optional
            Override the response objective or resolve ambiguity. If no objective
            defines a target, use the target-bearing constraints.
        weighted : :class:`bool`, optional
            Multiply the residual by the specification weight, without squaring or summing.
        delays : :obj:`~numpy.typing.ArrayLike`, optional
            Variable delays; defaults to the specification delay grid.
        view : {"absolute", "real", "imag"}
            Plot absolute error or a signed component of the residual.
        over_delays : {"each", "peak"}
            Show each delay or maximum absolute error over delays.
        **kwargs : :class:`object`
            Style arguments passed to :meth:`~matplotlib.axes.Axes.plot`.

        Returns
        -------
        :class:`list` of :class:`~matplotlib.lines.Line2D`
            Plotted error curves.
        """
        ax = _plot_axes(ax)
        scale = _plot_nyquist(
            ax, fs, _common_fs([spec]) if spec is not None else self._response_fs
        )
        if over_delays not in ("each", "peak"):
            raise ValueError("over_delays must be each or peak")
        data = self._response_error_data(
            frequencies=frequencies,
            target=target,
            spec=spec,
            nyquist=scale,
            weighted=weighted,
            delays=delays,
        )
        return _plot_error(ax, data, view, over_delays == "peak", scale, **kwargs)

    def plot_frequency_response(
        self,
        ax: "Axes | None" = None,
        frequencies: npt.ArrayLike | None = None,
        delays: npt.ArrayLike | None = None,
        *,
        fs: _PlotRate = _UNSET,
        mode: ResponseMode = "magnitude",
        reference_delay: float | None = None,
        **plot_kwargs: object,
    ) -> list["Line2D"]:
        """
        Plot the solved frequency response on the supplied grid.

        Parameters
        ----------
        ax : :class:`~matplotlib.axes.Axes`, optional
            Destination axes. Defaults to the current axes.
        frequencies : :obj:`~numpy.typing.ArrayLike`, optional
            Defaults to 1025 points up to Nyquist, starting at negative Nyquist
            for complex taps or DC for real taps. Grid in the frequency units selected by ``fs``. For phase, pass one
            contiguous band per call to unwrap each band independently.
        delays : :obj:`~numpy.typing.ArrayLike`, optional
            Variable delay settings in samples, one curve per setting. Defaults to the first,
            middle and last distinct sorted design delays if the grid is unambiguous.
        fs : :class:`float`, optional
            Sample rate for the axis and supplied grid. Defaults to the common rate
            of the selected response specifications, or normalized if not unique.
            Explicit None always selects normalized frequencies.
        mode : {"magnitude", "db", "power", "phase", "signed"}
            Magnitude, magnitude in decibels, squared magnitude, unwrapped
            phase in radians, or signed amplitude after removing linear phase.
        reference_delay : :class:`float`, optional
            Linear-phase delay in samples. Required for signed amplitude,
            which is defined only when the compensated response is real.
        **plot_kwargs : :class:`object`
            Style arguments passed to :meth:`~matplotlib.axes.Axes.plot`.

        Returns
        -------
        :class:`list` of :class:`~matplotlib.lines.Line2D`
            Plotted response curves.
        """
        ax = _plot_axes(ax)
        scale = _plot_nyquist(ax, fs, self._response_fs)
        frequencies = _plot_frequency_grid(
            frequencies, scale, two_sided=self.coefficient_domain == "complex"
        )
        if delays is None:
            grids = [
                np.unique(spec.delays)
                for spec in self._error_specs
                if hasattr(spec, "delays")
            ]
            if not grids or any(
                not np.array_equal(grid, grids[0]) for grid in grids[1:]
            ):
                raise ValueError("Supply delays: there is no unique design delay grid")
            grid = grids[0]
            delays = np.unique(grid[[0, grid.size // 2, -1]])
        response = self.frequency_response(frequencies, delays)
        return _plot_response(
            ax, frequencies, response, mode, reference_delay, scale, **plot_kwargs
        )

    def plot_impulse_response(
        self,
        ax: "Axes | None" = None,
        delay: float | None = None,
        *,
        x_offset: float | None = None,
        x_shift: float = 0.0,
        label: str | None = None,
        **stem_kwargs: object,
    ) -> None:
        """
        Plot the aligned subfilters or the impulse response at one delay.

        Simultaneous traces are offset horizontally to keep their stems visible.

        Parameters
        ----------
        ax : :class:`~matplotlib.axes.Axes`, optional
            Destination axes. Defaults to the current axes.
        delay : :class:`float`, optional
            Variable delay in samples, excluding the base delay. If omitted,
            show individual polynomial branches at their physical tap offsets.
        x_offset : :class:`float`, optional
            Horizontal spacing in samples between adjacent traces. By default,
            traces are centered in a narrow group around each tap.
        x_shift : :class:`float`, default: 0.0
            Shift all stems horizontally in samples. Negative values shift left.
        label : :class:`str`, optional
            Legend label or prefix for multiple traces.
        **stem_kwargs
            Style arguments for :meth:`~matplotlib.axes.Axes.stem`, such as
            ``linefmt``, ``markerfmt``, and ``basefmt``.
        """
        ax = _plot_axes(ax)
        if delay is None:
            series = []
            for power, taps in enumerate(self.get_subfilters()):
                positions = np.arange(len(taps)) + self.tap_offsets[power]
                name = f"Branch {power}"
                series.append((positions, taps, f"{label}: {name}" if label else name))
        else:
            taps = self.get_impulse_response(delay)
            series = [(np.arange(len(taps)), taps, label)]
        _plot_taps(ax, series, x_offset=x_offset, x_shift=x_shift, **stem_kwargs)

    def frequency_response(
        self,
        frequencies: npt.ArrayLike,
        delays: npt.ArrayLike,
        *,
        fs: float | None = None,
    ) -> np.ndarray:
        r"""
        Return normalized complex :math:`\frac{H\left(f,\mu\right)}{g}` with shape ``(frequencies, delays)``.

        Parameters
        ----------
        frequencies : 1D :obj:`~numpy.typing.ArrayLike`
            Nonempty finite frequencies in the units of ``fs``; normalized range :math:`\left[-1,1\right]`.
        delays : 1D :obj:`~numpy.typing.ArrayLike`
            Nonempty finite variable delays in samples, excluding base_delay.
        fs : :class:`float`, optional
            Local sample rate for frequencies in Hz. Omit for local Nyquist units.
        """
        frequencies = _vector(frequencies, "frequencies") / _nyquist(fs)
        delays = _vector(delays, "delays")
        if np.any(np.abs(frequencies) > 1):
            raise ValueError("frequencies must be between -1 and 1")
        z = np.exp(-1j * np.pi * frequencies)
        response = np.zeros((frequencies.size, delays.size), dtype=complex)
        branches = self.get_subfilters()
        for power in reversed(range(len(branches))):
            taps = branches[power]
            branch = np.polynomial.polynomial.polyval(z, taps / self.gain)
            branch *= np.exp(-1j * np.pi * frequencies * self.tap_offsets[power])
            response *= delays
            response += branch[:, None]
        return response


def _farrow_spt_entries(
    designer: FarrowDesigner,
    subfilters: Sequence[int] | None,
    component: Literal["both", "real", "imag"] = "both",
) -> list[SPTEntry]:
    complex_taps = designer.coefficient_domain == "complex"
    if component == "imag" and not complex_taps:
        raise ValueError("imaginary SPT terms require complex coefficients")
    selected = _branches(designer, subfilters)
    components = [("real", designer.problem.coefficients)]
    if complex_taps:
        components.append(("imag", designer.problem.coefficients_imag))
    return [
        (
            (p, n, part) if complex_taps else (p, n),
            variables[p, n],
            designer.fractional_bits[p],
        )
        for part, variables in components
        if component in ("both", part)
        for p in selected
        for n in range(designer.lengths[p])
    ]


def _farrow_complexity(
    designer: FarrowDesigner,
    subfilters: Sequence[int] | None,
    adder_weight: float,
    register_weight: float,
) -> NumericValue:
    selected = _branches(designer, subfilters)
    model = designer.problem
    cost = 0
    if adder_weight:
        _complexity_terms(designer, "nonzero", selected)
        for p in selected:
            length = designer.lengths[p]
            symmetric = designer.symmetry[p] is not None
            taps = _indicator_taps(designer, p)
            cost += adder_weight * _adder_cost(
                model,
                p,
                [
                    ((p, n), model.coefficients[p, n], designer.fractional_bits[p])
                    for n in taps
                ],
                [model.nonzero_coefficients[p, n] for n in taps],
                [symmetric and 2 * n != length - 1 for n in taps],
            )
    if register_weight:
        cost += register_weight * pyo.quicksum(_filter_orders(designer, selected))
    return cost


class FarrowComplexityObjective(FarrowObjective):
    r"""
    Minimize weighted adders and registers over selected Farrow subfilters.

    Each symmetric or antisymmetric branch uses the folded direct-form cost of
    :class:`~fird.objective.ComplexityObjective`; branches without symmetry
    have no pre-adders and use every local coefficient independently. Sum the
    branch costs :math:`w_A\sum_p A_p+w_R\sum_p N_p`. Register counts use the
    order conventions of :class:`~fird.farrow.FarrowFilterOrderObjective`.
    Branches use separate delay lines. Tap offsets, delay-parameter multipliers,
    interbranch combining hardware, and pipeline registers are excluded.
    Word width does not affect counts.

    Parameters
    ----------
    adder_weight, register_weight : :class:`float`, default: 1
        Finite nonnegative costs, with at least one positive. Zero register
        weight omits order variables; zero adder weight omits CSD variables.
    subfilters : :class:`~collections.abc.Sequence` of :class:`int`, optional
        Selected branches, defaulting to all. Finite coefficient bounds are
        required. Positive adder weight additionally requires fixed-point
        precision on selected branches; mixed precision is supported.

    Warns
    -----
    UserWarning
        With zero adder weight, this minimizes a positive multiple of total
        subfilter order. Use :class:`~fird.farrow.FarrowFilterOrderObjective`
        with ``aggregation="total"`` and the same ``subfilters`` selection.
    """

    def __init__(
        self,
        *,
        adder_weight: float = 1,
        register_weight: float = 1,
        subfilters: Sequence[int] | None = None,
    ) -> None:
        self.adder_weight, self.register_weight = _complexity_weights(
            adder_weight, register_weight
        )
        self.subfilters = None if subfilters is None else tuple(subfilters)
        if self.adder_weight == 0:
            warnings.warn(
                "With adder_weight=0, FarrowComplexityObjective minimizes total "
                "subfilter order; use FarrowFilterOrderObjective(aggregation='total') "
                "with the same subfilters instead.",
                UserWarning,
                stacklevel=2,
            )

    def add_to_problem(self, designer: FarrowDesigner) -> None:
        designer.problem.objective = pyo.Objective(
            expr=_farrow_complexity(
                designer, self.subfilters, self.adder_weight, self.register_weight
            )
        )

    def to_constraint(self, bound: float) -> "FarrowComplexityConstraint":
        """
        Return a hardware-cost limit preserving weights and branch selection.

        Parameters
        ----------
        bound : :class:`float`
            Finite nonnegative upper bound on the weighted hardware cost.
        """
        return FarrowComplexityConstraint(
            bound,
            adder_weight=self.adder_weight,
            register_weight=self.register_weight,
            subfilters=self.subfilters,
        )


class FarrowComplexityConstraint(FarrowConstraint):
    r"""
    Limit weighted hardware cost over selected Farrow subfilters.

    Impose :math:`w_A\sum_p A_p+w_R\sum_p N_p\leq B`, using the branch costs
    defined by :class:`~fird.farrow.FarrowComplexityObjective`.

    Parameters
    ----------
    bound : :class:`float`
        Finite nonnegative upper bound on the weighted hardware cost.
    adder_weight, register_weight : :class:`float`, default: 1
        Finite nonnegative costs, with at least one positive. Zero register
        weight omits order variables; zero adder weight omits CSD variables.
    subfilters : :class:`~collections.abc.Sequence` of :class:`int`, optional
        Selected branches, defaulting to all. Finite bounds are required;
        positive adder weight also requires fixed-point precision.
    """

    def __init__(
        self,
        bound: float,
        *,
        adder_weight: float = 1,
        register_weight: float = 1,
        subfilters: Sequence[int] | None = None,
    ) -> None:
        self.bound = _complexity_bound(bound)
        self.adder_weight, self.register_weight = _complexity_weights(
            adder_weight, register_weight
        )
        self.subfilters = None if subfilters is None else tuple(subfilters)

    def add_to_problem(self, designer: FarrowDesigner) -> None:
        cost = _farrow_complexity(
            designer, self.subfilters, self.adder_weight, self.register_weight
        )
        designer.problem.constraints.add(cost <= self.bound)

    def to_objective(self) -> FarrowComplexityObjective:
        """Return a hardware-cost objective preserving weights and branches."""
        return FarrowComplexityObjective(
            adder_weight=self.adder_weight,
            register_weight=self.register_weight,
            subfilters=self.subfilters,
        )


class FarrowSPTTermObjective(FarrowObjective):
    r"""
    Minimize nonzero CSD digits over selected Farrow branches.

    Selected branches require fixed-point coefficients and finite bounds on
    unfixed taps. Mixed fractional precision is supported. Digits are signed
    and nonadjacent. Local taps, including symmetric copies, count separately.
    For branch precision :math:`F_p`, use
    :math:`c_{p,n}=2^{-F_p}\sum_b2^b d_{p,n,b}` with
    :math:`d_{p,n,b}\in\left\{-1,0,1\right\}` and nonadjacent nonzero digits.
    Minimize :math:`\sum_{p,n,b}\left|d_{p,n,b}\right|` over selected branches.

    Parameters
    ----------
    subfilters : :class:`~collections.abc.Sequence` of :class:`int`, optional
        Selected branches, defaulting to all branches in polynomial order.
    component : {"both", "real", "imag"}, default: "both"
        Select component digit counts. Both sums real and imaginary counts
        for complex taps and selects the real component for real taps.
        This is not a complex multiplier hardware-cost model.
    """

    _supports_complex_coefficients = True

    def __init__(
        self,
        *,
        subfilters: Sequence[int] | None = None,
        component: Literal["both", "real", "imag"] = "both",
    ) -> None:
        self.subfilters = None if subfilters is None else tuple(subfilters)
        self.component = _spt_component(component)

    def add_to_problem(self, designer: FarrowDesigner) -> None:
        terms = _spt_terms(
            designer.problem,
            _farrow_spt_entries(designer, self.subfilters, self.component),
        )
        designer.problem.objective = pyo.Objective(expr=pyo.quicksum(terms))

    def to_constraint(self, bound: int) -> "FarrowSPTTermConstraint":
        return FarrowSPTTermConstraint(
            bound, subfilters=self.subfilters, component=self.component
        )


class FarrowSPTTermConstraint(FarrowConstraint):
    """
    Limit total and/or per-tap SPT terms on selected Farrow branches.

    Parameters
    ----------
    max_terms : :class:`int`, optional
        Total budget over selected local taps, including symmetric copies.
    per_coefficient_terms : :class:`int` or :class:`~collections.abc.Sequence`, optional
        One limit for all selected taps, or one scalar/local-tap array per
        selected branch in selection order. At least one limit is required.
        For complex taps each selected component has this limit independently.
    subfilters : :class:`~collections.abc.Sequence` of :class:`int`, optional
        Selected branches. Defaults to all branches in polynomial order.
    component : {"both", "real", "imag"}, default: "both"
        Select components included in the total budget. Both sums real and
        imaginary digits. Separate constraints can use different component limits.

    Notes
    -----
    Selected taps require fixed-point precision and finite bounds. Nonzero
    signed digits cannot be adjacent. Single remaining values are fixed using
    bounds and the applicable term budgets before solving.
    """

    _supports_complex_coefficients = True

    def __init__(
        self,
        max_terms: int | None = None,
        *,
        per_coefficient_terms: int | Sequence[int | Sequence[int]] | None = None,
        subfilters: Sequence[int] | None = None,
        component: Literal["both", "real", "imag"] = "both",
    ) -> None:
        self.component = _spt_component(component)
        if max_terms is None and per_coefficient_terms is None:
            raise ValueError("supply max_terms or per_coefficient_terms")
        self.max_terms = None if max_terms is None else _term_limit(max_terms)
        if per_coefficient_terms is None:
            self.per_coefficient_terms = None
        elif np.isscalar(per_coefficient_terms):
            self.per_coefficient_terms = _term_limit(per_coefficient_terms)
        else:
            self.per_coefficient_terms = tuple(
                _term_limit(branch)
                if np.isscalar(branch)
                else tuple(_term_limit(v) for v in branch)
                for branch in per_coefficient_terms
            )
        self.subfilters = None if subfilters is None else tuple(subfilters)

    def add_to_problem(self, designer: FarrowDesigner) -> None:
        entries = _farrow_spt_entries(designer, self.subfilters, self.component)
        limits = self.per_coefficient_terms
        if isinstance(limits, int):
            limits = [limits] * len(entries)
        elif limits is not None:
            selected = _branches(designer, self.subfilters)
            if len(limits) != len(selected):
                raise ValueError("per_coefficient_terms must match selected branches")
            try:
                limits = [
                    int(value)
                    for p, branch in zip(selected, limits, strict=True)
                    for value in np.broadcast_to(branch, (designer.lengths[p],))
                ]
            except ValueError as exc:
                raise ValueError(
                    "per_coefficient_terms must match branch lengths"
                ) from exc
            limits *= len(entries) // sum(designer.lengths[p] for p in selected)
        _spt_limits(designer.problem, entries, self.max_terms, limits)

    def to_objective(self) -> FarrowSPTTermObjective:
        """Return the SPT objective with the same branch selection."""
        return FarrowSPTTermObjective(
            subfilters=self.subfilters, component=self.component
        )
