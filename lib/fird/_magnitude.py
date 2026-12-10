"""Magnitude models with linked taps or verified real spectral factorization."""

from collections.abc import Callable, Sequence
from math import comb
from typing import TYPE_CHECKING, Literal

import numpy as np
import numpy.typing as npt
import pyomo.environ as pyo
from numpy.polynomial import Chebyshev
from pyomo.opt import OptSolver, SolverResults, TerminationCondition
from scipy.signal import minimum_phase

from fird._response import _diagonal_quadratic
from fird._solver_log import LogDestination, _Progress, _solver_logging
from fird._solver_scaling import _solver_scaling
from fird._solver_select import _default_solver
from fird._solver_start import _initial_taps, _seed_component, _start_solver
from fird._specification import _frequency_grid, _sample_bands, _sample_indices

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from fird.bound import Bound


def _piecewise_magnitude_samples(
    bounds: Sequence[float],
    values: npt.ArrayLike,
    weights: npt.ArrayLike | None,
    points: Sequence[int] | int | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    r"""
    Use the existing positive-band convention and retain shared edges.

    Parameters
    ----------
    bounds : :class:`~collections.abc.Sequence` of :class:`float`
        Ordered nonoverlapping band endpoint pairs in :math:`\left[0,1\right]`.
    values : :obj:`~numpy.typing.ArrayLike`
        Target values at each endpoint, or a scalar for all endpoints.
    weights : :obj:`~numpy.typing.ArrayLike` or :obj:`None`
        Weights per band, or None for unit weights.
    points : :class:`int`, :class:`~collections.abc.Sequence` of :class:`int`, or :obj:`None`
        Samples per band including endpoints, or None for 100 samples.
    """
    endpoints = np.asarray(bounds)
    if endpoints.ndim != 1 or not endpoints.size or endpoints.size % 2:
        raise ValueError("bounds must be a nonempty, even-length sequence")
    if np.iscomplexobj(values) or np.iscomplexobj(weights):
        raise ValueError("piecewise values and weights must be real")
    targets = np.broadcast_to(values, endpoints.shape).reshape(-1, 2)
    band_weights = (
        np.ones(len(targets))
        if weights is None
        else np.broadcast_to(weights, (len(targets),))
    )
    functions = [
        lambda f, b=b, v=v, w=w: (np.interp(f, b, v), w)
        for b, v, w in zip(endpoints.reshape(-1, 2), targets, band_weights, strict=True)
    ]
    samples = _sample_bands(bounds, functions, 100 if points is None else points)
    frequencies = np.concatenate([f for f, _ in samples])
    data = np.concatenate([v for _, v in samples])
    counts = np.array([len(f) for f, _ in samples])
    return frequencies, data[:, 0], data[:, 1], counts


class _MagnitudeSpecification:
    def __init__(
        self,
        frequencies: npt.ArrayLike,
        desired_values: npt.ArrayLike | Callable,
        weights: npt.ArrayLike = 1,
    ) -> None:
        if np.iscomplexobj(frequencies):
            raise ValueError("frequencies must be real")
        self.frequencies = np.array(frequencies, dtype=float, copy=True)
        if (
            self.frequencies.ndim != 1
            or not self.frequencies.size
            or not np.all(np.isfinite(self.frequencies))
            or np.any(np.abs(self.frequencies) > 1)
        ):
            raise ValueError(
                "frequencies must be a nonempty finite 1D array in [-1, 1]"
            )
        self._target_function = desired_values if callable(desired_values) else None
        self.desired_values = self._values(desired_values, "desired_values")
        self._weight_function = weights if callable(weights) else None
        self.weights = self._values(weights, "weights")
        if np.any(self.weights <= 0):
            raise ValueError("weights must be strictly positive")

    _plot_counts: np.ndarray | None = None

    def _plot_curve(
        self, ax: "Axes", values: np.ndarray, frequency_scale: float, kwargs: dict
    ) -> None:
        style = "." if self._plot_counts is None else ".-"
        splits = [] if self._plot_counts is None else self._plot_counts.cumsum()[:-1]
        for x, y in zip(
            np.split(self.frequencies * frequency_scale, splits),
            np.split(values, splits),
            strict=True,
        ):
            (line,) = ax.plot(x, y, style, **kwargs)
            kwargs = {**kwargs, "label": "_nolegend_"}
            if "c" not in kwargs:
                kwargs["color"] = line.get_color()

    def _values(
        self, values: npt.ArrayLike | Callable, name: str, shape: tuple | None = None
    ) -> np.ndarray:
        values = values(self.frequencies) if callable(values) else values
        if np.iscomplexobj(values):
            raise ValueError(f"{name} must be real")
        values = np.array(
            np.broadcast_to(values, self.frequencies.shape if shape is None else shape),
            dtype=float,
        )
        if not np.all(np.isfinite(values)) or np.any(values < 0):
            raise ValueError(f"{name} must be finite and nonnegative")
        return values


class _MagnitudeTarget(_MagnitudeSpecification):
    def target_response(self, frequencies: npt.ArrayLike) -> np.ndarray:
        """
        Return target magnitudes or powers in the native units of this objective.

        Parameters
        ----------
        frequencies : 1D :obj:`~numpy.typing.ArrayLike`
            Frequencies normalized to Nyquist.

        Returns
        -------
        :class:`numpy.ndarray`
            Desired response in the supplied frequency order.
        """
        grid = _frequency_grid(frequencies)
        if np.array_equal(grid, self.frequencies):
            return self.desired_values.copy()
        if self._plot_counts is not None:
            result = np.full(grid.shape, np.nan)
            start = 0
            for count in self._plot_counts:
                band = slice(start, start + count)
                f = self.frequencies[band]
                inside = (grid >= f[0]) & (grid <= f[-1])
                result[inside] = np.interp(grid[inside], f, self.desired_values[band])
                start += count
            return result
        if self._target_function is not None:
            return self._values(
                self._target_function(grid), "desired_values", grid.shape
            )
        return self.desired_values[_sample_indices(grid, self.frequencies)]


def _power_rows(problem: pyo.ConcreteModel, frequencies: np.ndarray) -> list:
    if not hasattr(problem, "Autocorrelation"):
        raise ValueError(
            "magnitude/power specifications require a magnitude phase mode"
        )
    order = len(problem.Autocorrelation) - 1
    basis = 2 * np.cos(np.pi * frequencies[:, None] * np.arange(order + 1))
    basis[:, 0] = 1
    return [
        pyo.quicksum(
            float(value) * problem.Autocorrelation[k] for k, value in enumerate(row)
        )
        for row in basis
    ]


def _power_extrema(autocorrelation: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Evaluate all stationary points and endpoints, rather than a dense grid.

    Parameters
    ----------
    autocorrelation : :class:`~numpy.ndarray`
        Real nonnegative-lag autocorrelations, starting with lag zero.
    """
    polynomial = Chebyshev(np.r_[autocorrelation[0], 2 * autocorrelation[1:]])
    roots = polynomial.deriv().roots()
    real = roots.real[(np.abs(roots.imag) < 1e-8) & (np.abs(roots.real) < 1)]
    points = np.r_[-1.0, real, 1.0]
    return np.arccos(points) / np.pi, polynomial(points)


def _spectral_factor(autocorrelation: np.ndarray, strict: bool) -> np.ndarray:
    if not np.all(np.isfinite(autocorrelation)):
        raise RuntimeError("spectral factorization requires finite autocorrelations")
    if not np.any(autocorrelation):
        if strict:
            raise RuntimeError("the zero filter is not strictly minimum phase")
        return np.zeros(len(autocorrelation))
    if autocorrelation[0] <= 0:
        raise RuntimeError("nonzero spectral factors require positive energy")
    if len(autocorrelation) == 1:
        taps = np.sqrt(np.maximum(autocorrelation, 0))
    else:
        symmetric = np.r_[autocorrelation[:0:-1], autocorrelation]
        # Homomorphic factorization avoids ill-conditioned reciprocal polynomial
        # root selection. Refine the FFT until the finite factor reconstructs r.
        for exponent in (16, 18, 20):
            taps = minimum_phase(symmetric, method="homomorphic", n_fft=2**exponent)
            taps *= np.sqrt(autocorrelation[0] / np.dot(taps, taps))
            recovered = np.correlate(taps, taps, mode="full")[len(taps) - 1 :]
            if np.max(np.abs(recovered - autocorrelation)) <= 2e-7 * max(
                1, autocorrelation[0]
            ):
                break
        else:
            raise RuntimeError(
                "spectral factorization failed autocorrelation verification"
            )
    if not np.all(np.isfinite(taps)):
        raise RuntimeError("spectral factorization returned nonfinite coefficients")
    if strict and (not taps[0] > 0 or np.any(np.abs(np.roots(taps)) >= 1)):
        raise RuntimeError(
            "spectral factorization could not verify strict minimum phase"
        )
    return taps


class _MagnitudeDesign:
    """
    Optimize normalized autocorrelations with optional linked physical taps.

    Parameters
    ----------
    order : :class:`int`
        Nonnegative order of the recovered FIR filter.
    objective : :class:`object`
        Standalone supported magnitude, power, or L2-energy objective.
    constraints : :class:`list`
        Sampled magnitude-mask or physical L2-radius constraints.
    phase : {"unrestricted", "minimum"}
        Unrestricted or minimum-phase recovery mode.
    floor : :class:`float`
        Lower bound on normalized power across all frequencies.
    fractional_bits : :class:`int` or :obj:`None`, default: None
        Physical tap grid precision, or continuous taps when None.
    gain : :class:`float`, default: 1
        Positive physical coefficient gain.
    bounds : :class:`~fird.bound.Bound` or :obj:`None`, default: None
        Physical tap intervals, required and finite for the tap formulation.
    formulation : {"autocorrelation", "taps"}, default: "autocorrelation"
        Autocorrelation recovery or linked tap optimization.
    minimum_phase_radius : :class:`float`, default: 0.999999
        Maximum zero radius in the tap formulation's minimum-phase model.
    """

    def __init__(
        self,
        order: int,
        objective: object,
        constraints: list,
        phase: Literal["unrestricted", "minimum"],
        floor: float,
        *,
        fractional_bits: int | None = None,
        gain: float = 1,
        bounds: "Bound | None" = None,
        formulation: Literal["autocorrelation", "taps"] = "autocorrelation",
        minimum_phase_radius: float = 0.999999,
    ) -> None:
        from fird.constraint import L2CoefficientsConstraint, MagnitudeBoundsConstraint  # noqa: PLC0415
        from fird.objective import (  # noqa: PLC0415
            L2CoefficientsObjective,
            MagnitudeMinimaxObjective,
            PowerLeastSquaresObjective,
        )

        if not isinstance(
            objective,
            (
                L2CoefficientsObjective,
                MagnitudeMinimaxObjective,
                PowerLeastSquaresObjective,
            ),
        ):
            raise ValueError(
                "magnitude modes require a standalone magnitude, power, or L2 objective"
            )
        if any(
            not isinstance(c, (MagnitudeBoundsConstraint, L2CoefficientsConstraint))
            for c in constraints
        ):
            raise ValueError(
                "magnitude modes support only MagnitudeBoundsConstraint or L2CoefficientsConstraint"
            )
        self.specification = objective
        self.constraints = [
            constraint
            for constraint in constraints
            if isinstance(constraint, MagnitudeBoundsConstraint)
        ]
        self.energy_objective = isinstance(objective, L2CoefficientsObjective)
        self.minimax = isinstance(objective, MagnitudeMinimaxObjective)
        self.phase = phase
        self.floor = floor
        self.formulation = formulation
        self.fractional_bits = fractional_bits
        self.gain = gain
        self.taps = None
        self.value = None
        self.model = model = pyo.ConcreteModel()
        model.Autocorrelation = pyo.Var(range(order + 1), domain=pyo.Reals)
        model.constraints = pyo.ConstraintList()
        model.positivity = pyo.ConstraintList()
        model.error_bounds = pyo.ConstraintList()
        if formulation == "taps":
            self._add_taps(order, bounds, minimum_phase_radius)
        grid = np.linspace(0, 1, max(33, 8 * order + 1))
        for row in _power_rows(model, grid):
            model.positivity.add(100 * row >= 100 * floor)
        for constraint in constraints:
            if isinstance(constraint, L2CoefficientsConstraint):
                constraint.add_to_problem(model, model.Autocorrelation, gain=gain)
            else:
                constraint.add_to_problem(model, model.Autocorrelation)
        model.objective = pyo.Objective(
            expr=0
            if self.minimax
            else objective.expression(model, model.Autocorrelation, gain=gain)
            if self.energy_objective
            else objective.expression(model, model.Autocorrelation)
        )

    def _add_taps(self, order: int, bounds: "Bound | None", radius: float) -> None:
        """
        Link physical taps to normalized autocorrelations and optional Schur factors.

        Parameters
        ----------
        order : :class:`int`
            Maximum tap index.
        bounds : :class:`~fird.bound.Bound` or :obj:`None`
            Finite physical intervals for every tap.
        radius : :class:`float`
            Maximum minimum-phase zero radius.
        """
        from fird.bound import Bound  # noqa: PLC0415

        if not isinstance(bounds, Bound):
            raise ValueError(
                "tap magnitude formulation requires finite Bound endpoints"
            )
        model = self.model
        scale = 1 if self.fractional_bits is None else 2**self.fractional_bits
        model.Coefficients = pyo.Var(
            range(order + 1),
            domain=pyo.Reals if self.fractional_bits is None else pyo.Integers,
        )
        bounds.apply_to(model.Coefficients, self.fractional_bits)
        for coefficient in model.Coefficients.values():
            if coefficient.lb is None or coefficient.ub is None:
                raise ValueError(
                    "tap magnitude formulation requires finite Bound endpoints"
                )
        taps = [model.Coefficients[n] / (scale * self.gain) for n in range(order + 1)]
        intervals = [
            (v.lb / (scale * self.gain), v.ub / (scale * self.gain))
            for v in model.Coefficients.values()
        ]
        if self.fractional_bits is None and all(lo <= 0 <= hi for lo, hi in intervals):
            # At zero every tap product has zero gradient. Start a continuous
            # solve with an impulse instead, skipping taps pinned to zero.
            for n, (lo, hi) in enumerate(intervals):
                if lo != hi:
                    amplitude = min(1.0, hi / 2) if hi >= -lo else max(-1.0, lo / 2)
                    model.Coefficients[n].set_value(amplitude * self.gain)
                    break
        model.tap_links = pyo.ConstraintList()
        for k in range(order + 1):
            products = [
                [a * b for a in intervals[n] for b in intervals[n + k]]
                for n in range(order + 1 - k)
            ]
            model.Autocorrelation[k].setlb(sum(min(p) for p in products))
            model.Autocorrelation[k].setub(sum(max(p) for p in products))
            model.tap_links.add(
                model.Autocorrelation[k]
                == pyo.quicksum(taps[n] * taps[n + k] for n in range(order + 1 - k))
            )
        if self.phase != "minimum":
            return
        # A_m(z) = A_{m-1}(z) + k_m z^-m A_{m-1}(z^-1).
        # Reflection coefficients in [-1, 1] give closed-unit-disk roots;
        # scaling coefficient i by radius**i moves them inside the unit circle.
        model.Reflection = pyo.Var(range(1, order + 1), bounds=(-1, 1))
        keys = [(m, i) for m in range(order + 1) for i in range(m + 1)]
        model.Schur = pyo.Var(keys, bounds=lambda _, m, i: (-comb(m, i), comb(m, i)))
        for m in range(order + 1):
            model.Schur[m, 0].fix(1)
            if m:
                model.tap_links.add(model.Schur[m, m] == model.Reflection[m])
                for i in range(1, m):
                    model.tap_links.add(
                        model.Schur[m, i]
                        == model.Schur[m - 1, i]
                        + model.Reflection[m] * model.Schur[m - 1, m - i]
                    )
        # Exclude an identically zero polynomial without selecting the sign.
        minimum = 1 / (scale * self.gain) if self.fractional_bits is not None else 1e-8
        model.tap_links.add(taps[0] ** 2 >= minimum**2)
        for i in range(1, order + 1):
            model.tap_links.add(taps[i] == taps[0] * radius**i * model.Schur[order, i])

    def _feasible(
        self,
        solver: OptSolver,
        progress: _Progress,
        objective_scale: float,
        constraint_scale: float,
        solve_options: dict,
    ) -> SolverResults:
        model = self.model
        for _ in range(100):
            with _solver_scaling(model, objective_scale, constraint_scale):
                result = solver.solve(
                    model, tee=progress.tee, load_solutions=False, **solve_options
                )
                # Repeated changes to nearly active bisection masks can leave
                # HiGHS with an ill-conditioned reusable simplex basis. Retry
                # from a fresh instance without changing the configured solver.
                if solver.name == "highs" and result.solver.termination_condition in (
                    TerminationCondition.unknown,
                    TerminationCondition.error,
                ):
                    solver.set_instance(model)
                    result = solver.solve(
                        model,
                        tee=progress.tee,
                        load_solutions=False,
                        **solve_options,
                    )
            if not pyo.check_optimal_termination(result):
                return result
            model.solutions.load_from(result)
            correlation = np.array(
                [pyo.value(v) for v in model.Autocorrelation.values()]
            )
            frequencies, values = _power_extrema(correlation)
            violating = frequencies[
                values < self.floor - 1e-10 * max(1, correlation[0])
            ]
            if not len(violating):
                return result
            for row in _power_rows(model, violating):
                model.positivity.add(100 * row >= 100 * self.floor)
        raise RuntimeError(
            "global power-positivity refinement did not converge: "
            f"minimum power {min(values):.6g}, required {self.floor:.6g}; "
            "tighten solver feasibility tolerances"
        )

    def _set_error(self, bound: float) -> None:
        self.model.error_bounds.clear()
        spec = self.specification
        for power, target, weight in zip(
            _power_rows(self.model, spec.frequencies),
            spec.desired_values,
            spec.weights,
            strict=True,
        ):
            self.model.error_bounds.add(
                power >= float(max(0, target - bound / weight) ** 2)
            )
            self.model.error_bounds.add(power <= float((target + bound / weight) ** 2))

    def solve(
        self,
        solver: str | OptSolver | None,
        objective_scale: float,
        constraint_scale: float,
        log: LogDestination,
        verbose: bool,
        *,
        solver_options: dict[str, object] | None = None,
        max_time: float | None = None,
        initial_coefficients: npt.ArrayLike | None = None,
    ) -> SolverResults:
        self.taps = self.value = None
        if solver is None:
            if self.minimax and self.formulation == "autocorrelation":
                solver = pyo.SolverFactory("highs")
                solver.options["primal_feasibility_tolerance"] = 1e-9
                solver.options["dual_feasibility_tolerance"] = 1e-9
            else:
                solver = pyo.SolverFactory(_default_solver(self.model, "scip_direct"))
                if solver.name == "scip_direct":
                    solver.options["numerics/feastol"] = 1e-10
        elif isinstance(solver, str):
            solver = pyo.SolverFactory(solver)
            if solver.name == "scip_direct":
                solver.options["numerics/feastol"] = 1e-10
        if not self.minimax and solver.name == "scip_direct":
            self.model.objective.set_value(
                _diagonal_quadratic(self.model, self.model.objective.expr)
            )
        solve_options = {}
        if initial_coefficients is not None:
            taps = _initial_taps(initial_coefficients, len(self.model.Autocorrelation))
            if self.formulation == "taps":
                variables = self.model.Coefficients
                _seed_component(variables, taps, self.fractional_bits)
            else:
                variables = self.model.Autocorrelation
                normalized = taps / self.gain
                correlation = np.correlate(normalized, normalized, mode="full")
                _seed_component(variables, correlation[len(taps) - 1 :], None)
            solver, solve_options = _start_solver(
                solver, {id(v) for v in variables.values()}
            )
        with _solver_logging(
            solver, log, verbose, solver_options, max_time
        ) as progress:

            def feasible() -> SolverResults:
                return self._feasible(
                    solver, progress, objective_scale, constraint_scale, solve_options
                )

            if self.minimax:
                lower, upper = 0.0, 1.0
                for _ in range(60):
                    self._set_error(upper)
                    result = feasible()
                    if pyo.check_optimal_termination(result):
                        break
                    if (
                        result.solver.termination_condition
                        != TerminationCondition.infeasible
                    ):
                        return result
                    upper *= 2
                else:
                    return result
                # First test zero, so exact targets do not acquire a ripple.
                trial = 0.0
                for _ in range(80):
                    self._set_error(trial)
                    result = feasible()
                    if pyo.check_optimal_termination(result):
                        upper = trial
                    elif (
                        result.solver.termination_condition
                        == TerminationCondition.infeasible
                    ):
                        lower = trial
                    else:
                        return result
                    if upper - lower <= 1e-7 * max(1, upper):
                        break
                    trial = (lower + upper) / 2
                self._set_error(upper)
                result = feasible()
            else:
                result = feasible()
            if not pyo.check_optimal_termination(result):
                return result
            correlation = np.array(
                [pyo.value(v) for v in self.model.Autocorrelation.values()]
            )
            if self.formulation == "autocorrelation":
                taps = _spectral_factor(correlation, self.phase == "minimum")
            else:
                native = np.array(
                    [pyo.value(v) for v in self.model.Coefficients.values()]
                )
                if self.fractional_bits is not None:
                    if np.max(np.abs(native - np.rint(native))) > 1e-5:
                        raise RuntimeError(
                            "magnitude solution violates the coefficient grid"
                        )
                    native = np.rint(native)
                for variable, value in zip(
                    self.model.Coefficients.values(), native, strict=True
                ):
                    variable.set_value(float(value))
                scale = 1 if self.fractional_bits is None else 2**self.fractional_bits
                taps = native / (scale * self.gain)
                if self.phase == "minimum" and (
                    taps[0] == 0 or np.any(np.abs(np.roots(taps)) >= 1)
                ):
                    raise RuntimeError(
                        "could not verify strict minimum phase of optimized taps"
                    )
            for specification in self.constraints:
                magnitude = np.abs(
                    np.polynomial.polynomial.polyval(
                        np.exp(-1j * np.pi * specification.frequencies), taps
                    )
                )
                if np.any(magnitude < specification.lower - 2e-6) or np.any(
                    magnitude > specification.upper + 2e-6
                ):
                    raise RuntimeError(
                        "recovered spectral factor violates a magnitude mask"
                    )
            # Verify recovered magnitudes against every linear model constraint,
            # including user masks and the final bisection bracket.
            recovered = np.correlate(taps, taps, mode="full")[len(taps) - 1 :]
            for variable, value in zip(
                self.model.Autocorrelation.values(), recovered, strict=True
            ):
                variable.set_value(float(value))
            try:
                for constraint in self.model.component_data_objects(
                    pyo.Constraint, active=True
                ):
                    body = pyo.value(constraint.body)
                    low = (
                        pyo.value(constraint.lower) if constraint.has_lb() else -np.inf
                    )
                    high = (
                        pyo.value(constraint.upper) if constraint.has_ub() else np.inf
                    )
                    if body < low - 2e-6 * max(1, abs(low)) or body > high + 2e-6 * max(
                        1, abs(high)
                    ):
                        raise RuntimeError(
                            "recovered spectral factor violates the magnitude model"
                        )
            finally:
                for variable, value in zip(
                    self.model.Autocorrelation.values(), correlation, strict=True
                ):
                    variable.set_value(float(value))
            spec = self.specification
            if not self.energy_objective:
                magnitude = np.abs(
                    np.polynomial.polynomial.polyval(
                        np.exp(-1j * np.pi * spec.frequencies), taps
                    )
                )
            if self.minimax:
                reported_value = float(
                    np.max(spec.weights * np.abs(magnitude - spec.desired_values))
                )
                result.problem.lower_bound = lower
                if reported_value > upper + 2e-6 * max(1, upper):
                    raise RuntimeError(
                        "recovered spectral factor violates the minimax error bound"
                    )
                result.problem.upper_bound = max(upper, reported_value)
            elif not self.energy_objective:
                reported_value = float(
                    np.sum(spec.weights * (magnitude**2 - spec.desired_values) ** 2)
                )
            else:
                reported_value = float(self.gain**2 * np.sum(taps**2))
            # Preserve the physical binary grid exactly, even for gains whose
            # floating-point division and multiplication do not cancel.
            self.taps = (
                self.gain * taps
                if self.formulation == "autocorrelation"
                else native / scale
            )
            self.value = reported_value
            progress.info(
                "Magnitude design finished using %s formulation", self.formulation
            )
            return result
