r"""
Joint optimization of polynomial Farrow subfilters.

Frequencies are normalized to Nyquist. Delays and tap offsets are in samples.
The polynomial basis is :math:`\mu^p`; subfilter :math:`p` multiplies that power of :math:`\mu`.
"""

import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Sequence
from copy import deepcopy
from numbers import Integral
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import pyomo.environ as pyo
from pyomo.core.expr.numeric_expr import NumericValue
from pyomo.opt import OptSolver, SolverResults

from fird._complexity import _adder_cost, _complexity_bound, _complexity_weights
from fird._solver_log import (
    LogDestination,
    _model_progress,
    _solver_logging,
    _solver_name,
)
from fird._spt import SPTEntry, _spt_limits, _spt_terms, _term_limit

if TYPE_CHECKING:
    from fird.bound import FarrowBound


def _integer(value: int, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _vector(values: npt.ArrayLike, name: str) -> npt.NDArray[np.float64]:
    result = np.asarray(values, dtype=float)
    if result.ndim != 1 or not result.size or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be a nonempty finite 1D array")
    return result.copy()


class FarrowConstraint(ABC):
    """Base for constraints on a Farrow design, separate from FIR constraints."""

    @abstractmethod
    def add_to_problem(self, designer: "FarrowDesigner") -> None:
        """
        Add constraints to the designer's Pyomo model.

        Parameters
        ----------
        designer : :class:`~fird.farrow.FarrowDesigner`
            Designer whose Pyomo model supplies the coefficients and constraints.
        """


class FarrowObjective(ABC):
    """Base for Farrow objectives."""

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
        return float(pyo.value(designer.problem.objective))


class _ResponseSpecification:
    def __init__(
        self,
        frequencies: npt.ArrayLike,
        delays: npt.ArrayLike,
        desired_values: npt.ArrayLike | Callable | None = None,
        weights: npt.ArrayLike = 1,
    ) -> None:
        self.frequencies = _vector(frequencies, "frequencies")
        if np.any((self.frequencies < 0) | (self.frequencies > 1)):
            raise ValueError("frequencies must be between 0 and 1 (Nyquist)")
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
        try:
            result = np.broadcast_to(
                np.asarray(values, dtype=dtype),
                (self.frequencies.size, self.delays.size),
            ).copy()
        except ValueError as exc:
            raise ValueError(
                f"{name} must broadcast to (number of frequencies, number of delays)"
            ) from exc
        if not np.all(np.isfinite(result)):
            raise ValueError(f"{name} must be finite")
        return result

    def _errors(self, designer: "FarrowDesigner") -> list[tuple]:
        f = self.frequencies[:, None]
        mu = self.delays[None, :]
        desired = self.desired_values
        if desired is None:
            desired = np.exp(-1j * np.pi * f * (designer.base_delay + mu))
        elif callable(desired):
            desired = self._values(desired(f, mu), "desired_values", dtype=complex)
        basis = designer._basis(self.frequencies, self.delays)
        coefficients = list(designer._normalized_coefficients())
        errors = []
        for row, target, weight in zip(
            basis.reshape(-1, len(coefficients)),
            np.asarray(desired).ravel(),
            self.weights.ravel(),
            strict=True,
        ):
            real = pyo.quicksum(
                float(b.real) * c for b, c in zip(row, coefficients, strict=True)
            )
            imag = pyo.quicksum(
                float(b.imag) * c for b, c in zip(row, coefficients, strict=True)
            )
            errors.append(
                (real - float(target.real), imag - float(target.imag), weight)
            )
        return errors


def _method(method: str, projection_count: int) -> None:
    if method not in ("quadratic", "linear"):
        raise ValueError("method must be 'quadratic' or 'linear'")
    _integer(projection_count, "projection_count", 4)


def _error_bounds(
    designer: "FarrowDesigner",
    errors: list[tuple],
    bounds: Sequence,
    method: str,
    projection_count: int,
    *,
    squared_bound: bool = False,
) -> None:
    for (real, imag, weight), bound in zip(errors, bounds, strict=True):
        if method == "quadratic":
            rhs = bound if squared_bound else bound**2
            designer.problem.constraints.add(
                (weight * real) ** 2 + (weight * imag) ** 2 <= rhs
            )
        else:
            # Inscribed regular polygon: satisfying it guarantees |W*E| <= bound.
            radius = np.cos(np.pi / projection_count)
            for theta in 2 * np.pi * np.arange(projection_count) / projection_count:
                designer.problem.constraints.add(
                    weight * (float(np.cos(theta)) * real + float(np.sin(theta)) * imag)
                    <= float(radius) * bound
                )


class FarrowMinimaxObjective(_ResponseSpecification, FarrowObjective):
    r"""
    Minimize the peak weighted complex error on a frequency-delay grid.

    Parameters
    ----------
    frequencies, delays : 1D array
        Cartesian grid. Frequencies are normalized to Nyquist, delays in samples.
    desired_values : array or callable, optional
        Complex target broadcasting to ``(len(frequencies), len(delays))``.
        A callable receives frequency column and delay row arrays. The default
        is :math:`\exp\left[-j\pi f\left(\tau_0+\mu\right)\right]`, where :math:`\tau_0` is
        ``base_delay``. Use ``values[:, None]`` for a
        frequency-dependent vector; a 1D array varies along delay.
    weights : array, default: 1
        Positive amplitude-error weights broadcasting to the grid shape.
    method : {"quadratic", "linear"}, default: "quadratic"
        Quadratic constraints give exact sampled complex-error minimax via
        :math:`W^2\left[\left(\operatorname{Re}E\right)^2+\left(\operatorname{Im}E\right)^2\right]\leq t`,
        where :math:`E=\frac{H}{g}-D` and :math:`g` is the coefficient gain.
        The reported objective is :math:`\sqrt{t}`.
        Linear constraints use a conservative inscribed polygon approximation.
    projection_count : int, default: 16
        Number of polygon sides for the linear method. More sides reduce the
        conservatism (worst radial factor :math:`\frac{1}{\cos\left(\frac{\pi}{K}\right)}`, with :math:`K` equal to ``projection_count``).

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
        method: str = "quadratic",
        projection_count: int = 16,
    ) -> None:
        super().__init__(frequencies, delays, desired_values, weights)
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

    def to_constraint(self, bound: float) -> "FarrowResponseConstraint":
        """
        Bound the same weighted amplitude error by *bound*.

        Parameters
        ----------
        bound : float
            Nonnegative upper limit in the units reported by this objective.
        """
        return FarrowResponseConstraint(
            self.frequencies,
            self.delays,
            bound,
            self.desired_values,
            self.weights,
            method=self.method,
            projection_count=self.projection_count,
        )


class FarrowResponseConstraint(_ResponseSpecification, FarrowConstraint):
    r"""
    Bound weighted complex error on a frequency-delay grid.

    Arguments follow :class:`~fird.farrow.FarrowMinimaxObjective`, with an additional ``error_bounds``
    array of nonnegative amplitude bounds broadcasting to the grid shape.
    Quadratic constraints are convex because the bound is a fixed constant.
    The linear method guarantees the bounds using an inscribed polygon.

    Parameters
    ----------
    frequencies, delays : 1D array
        Cartesian grid, with frequencies normalized to Nyquist and delays in samples.
    error_bounds : array-like
        Nonnegative weighted amplitude bounds broadcasting to the grid shape.
    desired_values : array-like or callable, optional
        Complex target broadcasting to the grid shape. A callable receives
        frequency-column and delay-row arrays. Defaults to the fractional-delay
        response :math:`\exp\left[-j\pi f\left(\tau_0+\mu\right)\right]`, where :math:`\tau_0` is ``base_delay``.
    weights : array-like, default: 1
        Positive amplitude-error weights broadcasting to the grid shape.
    method : {"quadratic", "linear"}, default: "quadratic"
        Exact circular bounds or a conservative inscribed polygon approximation.
    projection_count : int, default: 16
        Number of polygon sides for the linear method, at least four.
    """

    def __init__(
        self,
        frequencies: npt.ArrayLike,
        delays: npt.ArrayLike,
        error_bounds: npt.ArrayLike,
        desired_values: npt.ArrayLike | Callable | None = None,
        weights: npt.ArrayLike = 1,
        *,
        method: str = "quadratic",
        projection_count: int = 16,
    ) -> None:
        super().__init__(frequencies, delays, desired_values, weights)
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


class FarrowLeastSquaresObjective(_ResponseSpecification, FarrowObjective):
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
    frequencies, delays : 1D array
        Cartesian grid, with frequencies normalized to Nyquist and delays in samples.
    desired_values : array-like or callable, optional
        Complex target broadcasting to the grid shape. A callable receives
        frequency-column and delay-row arrays. Defaults to the fractional-delay
        response :math:`\exp\left[-j\pi f\left(\tau_0+\mu\right)\right]`, where :math:`\tau_0` is ``base_delay``.
    weights : array-like, default: 1
        Positive squared-error weights broadcasting to the grid shape.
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
        designer : FarrowDesigner
            Designer supplying coefficient expressions and gain normalization.

        Returns
        -------
        pyomo.core.expr.numeric_expr.NumericValue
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
        bound : float
            Finite nonnegative upper bound on the weighted squared-error sum.
        """
        return FarrowLeastSquaresConstraint(
            self.frequencies, self.delays, bound, self.desired_values, self.weights
        )


class FarrowStopbandEnergyObjective(FarrowObjective):
    r"""
    Minimize analytically integrated weighted stopband energy.

    Integrate :math:`W\left|\frac{H\left(f,\mu\right)}{g}\right|^2` over frequency and delay.

    Here :math:`g` is the coefficient gain.

    Parameters
    ----------
    bounds : 1D array
        Paired band endpoints normalized to Nyquist, e.g. ``[0.6, 1]``.
        Bands must be ordered, have positive width, and not overlap.
    delay_bounds : pair of float, default: (-0.5, 0.5)
        Delay integration interval in samples, with positive width.
    weights : scalar or 1D array, default: 1
        Nonnegative constant energy weight for each frequency band.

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
    ) -> None:
        bounds = _vector(bounds, "bounds")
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
            np.asarray(weights, dtype=float), (len(self.bounds),)
        ).copy()
        if (
            not np.all(np.isfinite(self.weights))
            or np.any(self.weights < 0)
            or not np.any(self.weights > 0)
        ):
            raise ValueError(
                "weights must be finite and nonnegative, with a positive weight"
            )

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
        designer : FarrowDesigner
            Designer supplying coefficients, tap offsets, and gain normalization.

        Returns
        -------
        pyomo.core.expr.numeric_expr.NumericValue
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
        bound : float
            Finite nonnegative upper bound on the weighted energy integral.
        """
        return FarrowStopbandEnergyConstraint(
            self.bounds.ravel(), bound, tuple(self.delay_bounds), self.weights
        )


class FarrowLeastSquaresConstraint(FarrowConstraint):
    r"""
    Bound the sampled sum of weighted squared complex response errors.

    Impose :math:`\sum_{i,k}W_{i,k}|H(f_i,\mu_k)/g-D_{i,k}|^2\leq\mathrm{bound}`.
    Weights enter once. The bound is in squared-error units and applies to the
    whole sampled sum; it is not an individual amplitude-error bound.

    Parameters
    ----------
    frequencies, delays : 1D array
        Cartesian grid, with frequencies normalized to Nyquist and delays in samples.
    bound : float
        Finite nonnegative bound on the weighted squared-error sum.
    desired_values : array-like or callable, optional
        Complex target broadcasting to the grid. A callable receives frequency
        columns and delay rows. Defaults to the fractional-delay response,
        as in :class:`~fird.farrow.FarrowLeastSquaresObjective`.
    weights : array-like, default: 1
        Positive squared-error weights broadcasting to the grid shape.

    Notes
    -----
    Supports gain normalization and mixed fixed-point precision. Quadratic
    constraints select SCIP automatically, including for continuous designs.
    """

    def __init__(
        self,
        frequencies: npt.ArrayLike,
        delays: npt.ArrayLike,
        bound: float,
        desired_values: npt.ArrayLike | Callable | None = None,
        weights: npt.ArrayLike = 1,
    ) -> None:
        if not np.isfinite(bound) or bound < 0:
            raise ValueError("bound must be finite and nonnegative")
        self.bound = float(bound)
        self._objective = FarrowLeastSquaresObjective(
            frequencies, delays, desired_values, weights
        )

    def add_to_problem(self, designer: "FarrowDesigner") -> None:
        designer.problem.constraints.add(
            pyo.inequality(None, self._objective.expression(designer), self.bound)
        )

    def to_objective(self) -> FarrowLeastSquaresObjective:
        """Return an independent objective preserving the grid, targets, and weights."""
        return deepcopy(self._objective)


class FarrowStopbandEnergyConstraint(FarrowConstraint):
    r"""
    Bound analytically integrated weighted Farrow stopband energy.

    Impose :math:`\int\int W|H(f,\mu)/g|^2\,df\,d\mu\leq\mathrm{bound}`
    over the supplied bands and delay interval. The target is zero. This is
    the same integral as :class:`~fird.farrow.FarrowStopbandEnergyObjective`,
    not an average or a pointwise amplitude bound.

    Parameters
    ----------
    bounds : 1D array
        Ordered nonoverlapping band endpoint pairs normalized to Nyquist.
    bound : float
        Finite nonnegative upper bound on the weighted energy integral.
    delay_bounds : pair of float, default: (-0.5, 0.5)
        Delay integration interval in samples, with positive width.
    weights : scalar or 1D array, default: 1
        Nonnegative constant energy weight per band; at least one is positive.

    Notes
    -----
    Both integrals are analytic. Gain, tap offsets, symmetry, and mixed
    fixed-point precision follow the objective formulation. Quadratic
    constraints select SCIP automatically, including for continuous designs.
    """

    def __init__(
        self,
        bounds: npt.ArrayLike,
        bound: float,
        delay_bounds: tuple[float, float] = (-0.5, 0.5),
        weights: npt.ArrayLike = 1,
    ) -> None:
        if not np.isfinite(bound) or bound < 0:
            raise ValueError("bound must be finite and nonnegative")
        self.bound = float(bound)
        self._objective = FarrowStopbandEnergyObjective(bounds, delay_bounds, weights)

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
    subfilter : int
        Zero-based polynomial branch index.
    tap : int
        Zero-based local tap index, excluding tap offsets.
    value : float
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
        designer.problem.constraints.add(
            designer.problem.coefficients[self.subfilter, self.tap] == value
        )


class FarrowDCConstraint(FarrowConstraint):
    """
    Set normalized DC gain for every delay, exactly as a polynomial identity.

    ``gain`` defaults to one: branch zero sums to ``designer.gain`` and all higher
    branches sum to zero. This applies over the entire delay axis, not a grid.

    Parameters
    ----------
    gain : float, default: 1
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


def _complexity_terms(
    designer: "FarrowDesigner", norm: str, subfilters: Sequence[int] | None
) -> list:
    selected = _branches(designer, subfilters)
    model = designer.problem
    if norm == "l1":
        if not hasattr(model, "absolute_coefficients"):
            model.absolute_coefficients = pyo.Var(
                model.coefficients.index_set(), domain=pyo.NonNegativeReals
            )
            for (p, n), var in model.coefficients.items():
                physical = var / designer._scales[p]
                model.constraints.add(model.absolute_coefficients[p, n] >= physical)
                model.constraints.add(model.absolute_coefficients[p, n] >= -physical)
        return [
            model.absolute_coefficients[p, n]
            for p in selected
            for n in range(designer.lengths[p])
        ]
    if not hasattr(model, "nonzero_coefficients"):
        # Create indicators lazily per selected branch, so unrelated branches
        # do not require coefficient bounds.
        model.nonzero_coefficients = pyo.Var(pyo.Any, domain=pyo.Binary, dense=False)
    for p in selected:
        for n in range(designer.lengths[p]):
            if (p, n) in model.nonzero_coefficients:
                continue
            var = model.coefficients[p, n]
            if var.lb is None or var.ub is None:
                raise ValueError(
                    "nonzero complexity requires finite coefficient bounds on selected subfilters"
                )
            indicator = model.nonzero_coefficients[p, n]
            if var.lb > 0 or var.ub < 0:
                indicator.fix(1)
            elif var.lb == var.ub == 0:
                indicator.fix(0)
            model.constraints.add(var >= var.lb * indicator)
            model.constraints.add(var <= var.ub * indicator)
    return [
        model.nonzero_coefficients[p, n]
        for p in selected
        for n in range(designer.lengths[p])
    ]


class FarrowCoefficientObjective(FarrowObjective):
    r"""
    Minimize the sum of absolute coefficients or the nonzero tap count.

    The absolute-value sum is the :math:`\ell_1` coefficient norm.

    All taps are counted, including symmetric copies; this is a tap count, not
    an implementation-specific count of unique multipliers. Nonzero count uses
    binary indicators and requires finite coefficient bounds. ``subfilters``
    optionally selects branches. The :math:`\ell_1` norm is a convex surrogate for sparsity.

    Parameters
    ----------
    norm : {"l1", "nonzero"}, default: "l1"
        Sum of absolute physical coefficients or count of nonzero taps.
    subfilters : sequence of int, optional
        Selected polynomial branch indices. Defaults to all branches.
    """

    def __init__(
        self, norm: str = "l1", *, subfilters: Sequence[int] | None = None
    ) -> None:
        if norm not in ("l1", "nonzero"):
            raise ValueError("norm must be 'l1' or 'nonzero'")
        self.norm, self.subfilters = norm, subfilters

    def add_to_problem(self, designer: "FarrowDesigner") -> None:
        """
        Add the complexity objective.

        Parameters
        ----------
        designer : :class:`~fird.farrow.FarrowDesigner`
            Designer whose Pyomo model supplies the coefficients and constraints.
        """
        designer.problem.objective = pyo.Objective(
            expr=pyo.quicksum(_complexity_terms(designer, self.norm, self.subfilters))
        )

    def to_constraint(self, bound: float) -> "FarrowCoefficientNormConstraint":
        """
        Limit the same norm or tap count.

        Parameters
        ----------
        bound : float
            Nonnegative upper limit in the units reported by this objective.
        """
        return FarrowCoefficientNormConstraint(
            bound, self.norm, subfilters=self.subfilters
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
        for n in range(designer.lengths[p]):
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
    are required on selected branches. Existing nonzero indicators are reused.
    Tap offsets and the polynomial order are excluded from the cost. Returned
    subfilter arrays retain their supplied lengths, offsets, and delays.

    Parameters
    ----------
    aggregation : {"total", "maximum"}, default: "total"
        Minimize the sum or the largest subfilter order.
    subfilters : sequence of int, optional
        Selected branches, defaulting to all branches in polynomial order.
    """

    def __init__(
        self, aggregation: str = "total", *, subfilters: Sequence[int] | None = None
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
        bound : int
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
    bound : int
        Nonnegative upper bound on the total or maximum subfilter order.
    aggregation : {"total", "maximum"}, default: "total"
        Limit the sum or the largest subfilter order.
    subfilters : sequence of int, optional
        Selected branches, defaulting to all branches in polynomial order.
    """

    def __init__(
        self,
        bound: int,
        aggregation: str = "total",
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


class FarrowCoefficientNormConstraint(FarrowConstraint):
    r"""
    Limit the sum of absolute coefficients or the nonzero tap count.

    The absolute-value sum is the :math:`\ell_1` coefficient norm.

    Parameters
    ----------
    bound : float
        Finite nonnegative upper bound on the norm or tap count.
    norm : {"l1", "nonzero"}, default: "l1"
        Sum of absolute physical coefficients or count of nonzero taps.
    subfilters : sequence of int, optional
        Selected polynomial branch indices. Defaults to all branches.

    See Also
    --------
    fird.farrow.FarrowCoefficientObjective
    """

    def __init__(
        self, bound: float, norm: str = "l1", *, subfilters: Sequence[int] | None = None
    ) -> None:
        if not np.isfinite(bound) or bound < 0:
            raise ValueError("bound must be finite and nonnegative")
        if norm not in ("l1", "nonzero"):
            raise ValueError("norm must be 'l1' or 'nonzero'")
        self.bound, self.norm, self.subfilters = float(bound), norm, subfilters

    def add_to_problem(self, designer: "FarrowDesigner") -> None:
        """
        Add the norm or tap-count bound.

        Parameters
        ----------
        designer : :class:`~fird.farrow.FarrowDesigner`
            Designer whose Pyomo model supplies the coefficients and constraints.
        """
        designer.problem.constraints.add(
            pyo.quicksum(_complexity_terms(designer, self.norm, self.subfilters))
            <= self.bound
        )


class FarrowDesigner:
    r"""
    Optimize the coefficients of a polynomial Farrow filter jointly.

    Its transfer function is :math:`H\left(z,\mu\right)=\sum_{p=0}^{P}\mu^p C_p\left(z\right)`.

    Parameters
    ----------
    lengths : sequence of int
        Number of taps in each subfilter (not orders). Polynomial order is
        ``len(lengths)-1``. Different lengths, including mixed parity, are valid.
        With :class:`~fird.farrow.FarrowFilterOrderObjective`, these lengths
        set the upper bounds on subfilter orders.
    objective : :class:`~fird.farrow.FarrowObjective`
        Peak error, sampled least squares, integrated energy, or complexity.
    constraints : :class:`~fird.farrow.FarrowConstraint` or sequence, optional
        Hard response, coefficient, norm, tap-count, or exact DC constraints.
    bounds : ~fird.bound.:class:`~fird.bound.FarrowBound`, optional
        Native bounds on actual coefficient values, including gain.
    tap_offsets : sequence of int, optional
        Nonnegative starting tap of each branch. Defaults to zero (left aligned).
        To center lengths [9, 7, 5] on sample 4, use offsets [0, 1, 2].
    fractional_bits : int or sequence of int or None, optional
        Fractional bits per branch. None uses real coefficients. An integer
        applies to all branches; a sequence allows mixed real/integer branches.
    symmetry : {None, "alternating"} or sequence, optional
        Default imposes no symmetry. "alternating" means even symmetry for even
        powers and odd symmetry for odd powers. A sequence contains None,
        "even", or "odd" for each branch. Symmetry is local to each branch;
        use offsets to align centers when desired.
    base_delay : float, optional
        Fixed part of the default target delay. Defaults to half the maximum
        occupied tap index. Actual target delay is :math:`\tau_0+\mu`, where :math:`\tau_0` is ``base_delay``.
    gain : float, default: 1
        Positive coefficient gain. Responses/objectives use :math:`\frac{H}{g}`, where :math:`g` is ``gain``; coefficient
        bounds and complexity use actual coefficients on their original grids.

    Notes
    -----
    ``problem`` exposes the Pyomo model for additional application-specific
    constraints. Its ``coefficients[p,n]`` variables are integer grid indices
    when fractional_bits is set; use ``coefficient(p,n)`` for actual values.
    Quadratic constraints select SCIP by default, including continuous designs.
    Linear models use HiGHS; integer quadratic objectives also select SCIP.
    """

    def __init__(
        self,
        lengths: Sequence[int],
        objective: FarrowObjective,
        constraints: FarrowConstraint | Sequence[FarrowConstraint] | None = None,
        *,
        bounds: "FarrowBound | None" = None,
        tap_offsets: Sequence[int] | None = None,
        fractional_bits: int | Sequence[int | None] | None = None,
        symmetry: str | Sequence[str | None] | None = None,
        base_delay: float | None = None,
        gain: float = 1,
    ) -> None:
        self.lengths = tuple(_integer(n, "subfilter length", 1) for n in lengths)
        if not self.lengths:
            raise ValueError("lengths must contain at least one subfilter")
        count = len(self.lengths)
        self.tap_offsets = (
            tuple(0 for _ in self.lengths)
            if tap_offsets is None
            else tuple(_integer(n, "tap offset") for n in tap_offsets)
        )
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
            if symmetry != "alternating":
                raise ValueError("symmetry must be None, 'alternating', or a sequence")
            symmetry = ["even" if p % 2 == 0 else "odd" for p in range(count)]
        symmetry = tuple(symmetry)
        if len(symmetry) != count or any(
            s not in (None, "even", "odd") for s in symmetry
        ):
            raise ValueError(
                "symmetry must have None, 'even', or 'odd' for each subfilter"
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
        model.constraints = pyo.ConstraintList()
        for p, kind in enumerate(symmetry):
            if kind is not None:
                sign = 1 if kind == "even" else -1
                for n in range((self.lengths[p] + 1) // 2):
                    mirror = self.lengths[p] - 1 - n
                    if n != mirror or sign == -1:
                        model.constraints.add(
                            model.coefficients[p, n]
                            == sign * model.coefficients[p, mirror]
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
        # Establish native bounds before constraints or objectives need indicators.
        if bounds is not None:
            bounds.apply_to(model.coefficients, self.fractional_bits)
        for constraint in constraints:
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
        subfilter : int
            Zero-based polynomial branch index.
        tap : int
            Zero-based local tap index, excluding tap offsets.
        """
        return self.problem.coefficients[subfilter, tap] / self._scales[subfilter]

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

    def solve(
        self,
        solver: str | OptSolver | None = None,
        *,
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
        solver : str or :class:`~pyomo.opt.base.solvers.OptSolver`, optional
            Solver name or configured instance. None selects a solver automatically.
        log : bool, text stream, or logging.Logger, default: False
            Suppress solver progress with False, stream to stdout with True,
            or send output to a writable text stream or logger (INFO level).
            Native logging options and configured output routing are restored
            after the call. Python warnings are controlled separately.
        verbose : bool, default: False
            Include local DEBUG details such as individual variable fixings.
            Requires an enabled log destination; logger filters still apply.
        """
        if solver is None:
            quadratic_constraints = any(
                c.body.polynomial_degree() not in (0, 1)
                for c in self.problem.component_data_objects(
                    pyo.Constraint, active=True
                )
            )
            integers = any(
                v.is_integer() and not v.fixed
                for v in self.problem.component_data_objects(pyo.Var, active=True)
            )
            solver = (
                "scip_direct"
                if quadratic_constraints
                or (integers and self.problem.objective.expr.polynomial_degree() == 2)
                else "highs"
            )
        if isinstance(solver, str):
            solver = pyo.SolverFactory(solver)
        with _solver_logging(solver, log, verbose) as progress:
            _model_progress(self.problem, progress)
            progress.info("Solving Farrow model with %s", _solver_name(solver))
            result = solver.solve(self.problem, tee=progress.enabled)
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
        padded : bool, default: False
            Pad each branch with zeros to span the common physical tap axis.
        """
        result = []
        for p, length in enumerate(self.lengths):
            values = np.array(
                [pyo.value(self.coefficient(p, n)) for n in range(length)], dtype=float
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
        delay : float
            Finite variable delay in samples, excluding base_delay.
        """
        if not np.isfinite(delay):
            raise ValueError("delay must be finite")
        # Horner evaluation also avoids allocating powers for large orders.
        result = np.zeros(self._response_length)
        for values in reversed(self.get_subfilters(padded=True)):
            result = result * delay + values
        return result

    def frequency_response(
        self, frequencies: npt.ArrayLike, delays: npt.ArrayLike
    ) -> np.ndarray:
        r"""
        Return normalized complex :math:`\frac{H\left(f,\mu\right)}{g}` with shape ``(frequencies, delays)``.

        Parameters
        ----------
        frequencies : 1D array
            Nonempty finite frequencies normalized to Nyquist, in [0, 1].
        delays : 1D array
            Nonempty finite variable delays in samples, excluding base_delay.
        """
        frequencies = _vector(frequencies, "frequencies")
        delays = _vector(delays, "delays")
        if np.any((frequencies < 0) | (frequencies > 1)):
            raise ValueError("frequencies must be between 0 and 1")
        values = np.array(
            [pyo.value(c) for c in self._normalized_coefficients()], dtype=float
        )
        return self._basis(frequencies, delays) @ values


def _farrow_spt_entries(
    designer: FarrowDesigner, subfilters: Sequence[int] | None
) -> list[SPTEntry]:
    return [
        ((p, n), designer.problem.coefficients[p, n], designer.fractional_bits[p])
        for p in _branches(designer, subfilters)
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
            taps = list(range(length // 2 if symmetric else 0, length))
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
    adder_weight, register_weight : float, default: 1
        Finite nonnegative costs, with at least one positive. Zero register
        weight omits order variables; zero adder weight omits CSD variables.
    subfilters : sequence of int, optional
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
        bound : float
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
    bound : float
        Finite nonnegative upper bound on the weighted hardware cost.
    adder_weight, register_weight : float, default: 1
        Finite nonnegative costs, with at least one positive. Zero register
        weight omits order variables; zero adder weight omits CSD variables.
    subfilters : sequence of int, optional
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
    subfilters : sequence of int, optional
        Selected branches, defaulting to all branches in polynomial order.
    """

    def __init__(self, *, subfilters: Sequence[int] | None = None) -> None:
        self.subfilters = None if subfilters is None else tuple(subfilters)

    def add_to_problem(self, designer: FarrowDesigner) -> None:
        terms = _spt_terms(
            designer.problem, _farrow_spt_entries(designer, self.subfilters)
        )
        designer.problem.objective = pyo.Objective(expr=pyo.quicksum(terms))

    def to_constraint(self, bound: int) -> "FarrowSPTTermConstraint":
        return FarrowSPTTermConstraint(bound, subfilters=self.subfilters)


class FarrowSPTTermConstraint(FarrowConstraint):
    """
    Limit total and/or per-tap SPT terms on selected Farrow branches.

    Parameters
    ----------
    max_terms : int, optional
        Total budget over selected local taps, including symmetric copies.
    per_coefficient_terms : int or sequence, optional
        One limit for all selected taps, or one scalar/local-tap array per
        selected branch in selection order. At least one limit is required.
    subfilters : sequence of int, optional
        Selected branches. Defaults to all branches in polynomial order.

    Notes
    -----
    Selected taps require fixed-point precision and finite bounds. Nonzero
    signed digits cannot be adjacent. Single remaining values are fixed using
    bounds and the applicable term budgets before solving.
    """

    def __init__(
        self,
        max_terms: int | None = None,
        *,
        per_coefficient_terms: int | Sequence[int | Sequence[int]] | None = None,
        subfilters: Sequence[int] | None = None,
    ) -> None:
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
        entries = _farrow_spt_entries(designer, self.subfilters)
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
        _spt_limits(designer.problem, entries, self.max_terms, limits)

    def to_objective(self) -> FarrowSPTTermObjective:
        """Return the SPT objective with the same branch selection."""
        return FarrowSPTTermObjective(subfilters=self.subfilters)
