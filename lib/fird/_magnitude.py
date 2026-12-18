"""Magnitude models with linked taps or verified spectral factorization."""

from collections.abc import Callable, Sequence
from math import comb
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import pyomo.environ as pyo
from numpy.polynomial import Chebyshev
from pyomo.contrib.fbbt.fbbt import compute_bounds_on_expr
from pyomo.core.base.constraint import ConstraintData
from pyomo.core.expr.numeric_expr import NumericValue
from pyomo.opt import OptSolver, SolverResults, TerminationCondition
from scipy.signal import minimum_phase

from fird._frequency import _nyquist, _sample_indices, _sampled_weights
from fird._response import _diagonal_quadratic
from fird._solver import _checked_result
from fird._solver_log import LogDestination, _Progress, _solver_logging
from fird._solver_scaling import _solver_scaling
from fird._solver_select import _default_solver
from fird._solver_start import _initial_taps, _seed_component, _start_solver
from fird._specification import _frequency_grid, _sample_bands
from fird.magnitude import MagnitudeFormulation, Phase

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from fird.bound import Bound, ComplexBound


def _piecewise_magnitude_samples(
    bounds: Sequence[float],
    values: npt.ArrayLike,
    weights: npt.ArrayLike | None,
    points: Sequence[int] | int | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    r"""
    Sample signed-frequency magnitude bands and retain shared edges.

    Parameters
    ----------
    bounds : :class:`~collections.abc.Sequence` of :class:`float`
        Ordered nonoverlapping band endpoint pairs in :math:`\left[-1,1\right]`.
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
    samples = _sample_bands(
        bounds, functions, 100 if points is None else points, two_sided=True
    )
    frequencies = np.concatenate([f for f, _ in samples])
    data = np.concatenate([v for _, v in samples])
    counts = np.array([len(f) for f, _ in samples])
    return frequencies, data[:, 0], data[:, 1], counts


class _MagnitudeSpecification:
    def __init__(
        self,
        frequencies: npt.ArrayLike,
        desired_values: npt.ArrayLike | Callable,
        weights: npt.ArrayLike | Callable = 1,
        *,
        fs: float | None = None,
    ) -> None:
        self._fs = fs
        if np.iscomplexobj(frequencies):
            raise ValueError("frequencies must be real")
        self.frequencies = np.array(frequencies, dtype=float, copy=True) / _nyquist(fs)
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

    def _callable_memo(self) -> dict[int, object]:
        # Copy sampled arrays, but retain caller-owned functions for new grids.
        return {
            id(fn): fn
            for fn in (self._target_function, self._weight_function)
            if fn is not None
        }

    def _plot_curve(
        self, ax: "Axes", values: np.ndarray, nyquist: float, kwargs: dict
    ) -> None:
        style = "." if self._plot_counts is None else ".-"
        splits = [] if self._plot_counts is None else self._plot_counts.cumsum()[:-1]
        for x, y in zip(
            np.split(self.frequencies * nyquist, splits),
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
        values = (
            values(self.frequencies * _nyquist(self.fs)) if callable(values) else values
        )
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
    def _error_weights(
        self, grid: np.ndarray, delays: np.ndarray | None
    ) -> npt.ArrayLike:
        if self._weight_function is not None:
            return self._values(
                self._weight_function(grid * _nyquist(self.fs)), "weights", grid.shape
            )
        if self._plot_counts is not None:
            if np.array_equal(grid, self.frequencies):
                return self.weights
            return self._interpolate_bands(grid, self.weights)
        return _sampled_weights(grid, self.frequencies, self.weights)

    def _interpolate_bands(self, grid: np.ndarray, values: np.ndarray) -> np.ndarray:
        result = np.full(grid.shape, np.nan)
        start = 0
        for count in self._plot_counts:
            band = slice(start, start + count)
            f = self.frequencies[band]
            inside = (grid >= f[0]) & (grid <= f[-1])
            result[inside] = np.interp(grid[inside], f, values[band])
            start += count
        return result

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
            return self._interpolate_bands(grid, self.desired_values)
        if self._target_function is not None:
            return self._values(
                self._target_function(grid * _nyquist(self.fs)),
                "desired_values",
                grid.shape,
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
    rows = [
        pyo.quicksum(
            float(value) * problem.Autocorrelation[k] for k, value in enumerate(row)
        )
        for row in basis
    ]
    if hasattr(problem, "AutocorrelationImag"):
        sine = 2 * np.sin(np.pi * frequencies[:, None] * np.arange(1, order + 1))
        rows = [
            row
            + pyo.quicksum(
                float(value) * problem.AutocorrelationImag[k]
                for k, value in enumerate(weights, 1)
            )
            for row, weights in zip(rows, sine, strict=True)
        ]
    return rows


def _power_extrema(autocorrelation: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Evaluate all stationary points and endpoints, rather than a dense grid.

    Parameters
    ----------
    autocorrelation : :class:`~numpy.ndarray`
        Real or complex nonnegative-lag autocorrelations, starting with lag zero.
    """
    if np.iscomplexobj(autocorrelation):
        # Clear the negative powers of the derivative's Laurent polynomial.
        # Project all nonzero roots: extra candidates are harmless and this
        # avoids a radius tolerance discarding a repeated stationary point.
        weighted = np.arange(1, len(autocorrelation)) * autocorrelation[1:]
        roots = np.polynomial.polynomial.polyroots(
            np.r_[-weighted[::-1].conj(), 0, weighted]
        )
        frequencies = np.r_[-1.0, -np.angle(roots[roots != 0]) / np.pi, 1.0]
        response = np.polynomial.polynomial.polyval(
            np.exp(-1j * np.pi * frequencies), autocorrelation
        )
        return frequencies, 2 * response.real - autocorrelation[0].real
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
        return np.zeros_like(autocorrelation)
    energy = autocorrelation[0].real
    if energy <= 0:
        raise RuntimeError("nonzero spectral factors require positive energy")
    if len(autocorrelation) == 1:
        taps = np.sqrt(autocorrelation)
    else:
        symmetric = np.r_[autocorrelation[:0:-1].conj(), autocorrelation]
        # Homomorphic factorization avoids ill-conditioned reciprocal polynomial
        # root selection. Refine the FFT until the finite factor reconstructs r.
        for exponent in (16, 18, 20):
            size = max(2**exponent, 1 << (len(symmetric) - 1).bit_length())
            if np.iscomplexobj(autocorrelation):
                # log(power) has a Hermitian cepstrum, not necessarily a real
                # one. Its causal half gives a minimum-phase spectral factor.
                power = 2 * np.fft.fft(autocorrelation, size).real - energy
                cepstrum = np.fft.ifft(
                    np.log(np.maximum(power, np.finfo(float).eps * energy))
                )
                cepstrum[0] *= 0.5
                cepstrum[size // 2] *= 0.5
                cepstrum[size // 2 + 1 :] = 0
                taps = np.fft.ifft(np.exp(np.fft.fft(cepstrum)))[: len(autocorrelation)]
                taps *= np.exp(-1j * np.angle(taps[0]))
            else:
                taps = minimum_phase(symmetric, method="homomorphic", n_fft=size)
            taps *= np.sqrt(energy / np.vdot(taps, taps).real)
            recovered = np.correlate(taps, taps, mode="full")[len(taps) - 1 :]
            if np.max(np.abs(recovered - autocorrelation)) <= 2e-7 * max(1, energy):
                break
        else:
            raise RuntimeError(
                "spectral factorization failed autocorrelation verification"
            )
    if not np.all(np.isfinite(taps)):
        raise RuntimeError("spectral factorization returned nonfinite coefficients")
    if strict and (not taps[0].real > 0 or np.any(np.abs(np.roots(taps)) >= 1)):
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
        Sampled magnitude masks, power-error bounds, or physical L2-radius constraints.
    phase : :class:`~fird.magnitude.Phase`
        Unrestricted or minimum-phase recovery mode.
    floor : :class:`float`
        Lower bound on normalized power across all frequencies.
    fractional_bits : :class:`int` or :obj:`None`, default: None
        Physical tap grid precision, or continuous taps when None.
    gain : :class:`float`, default: 1
        Positive physical coefficient gain.
    bounds : :class:`~fird.bound.Bound`, :class:`~fird.bound.ComplexBound` or :obj:`None`, default: None
        Physical tap intervals, required and finite for the tap formulation.
    formulation : :class:`~fird.magnitude.MagnitudeFormulation`
        Resolved formulation for autocorrelation recovery or linked tap optimization.
    minimum_phase_radius : :class:`float`, default: 0.999999
        Maximum zero radius in the tap formulation's minimum-phase model.
    complex_taps : :class:`bool`, default: False
        Model complex taps using Hermitian autocorrelation lags.
    """

    def __init__(
        self,
        order: int,
        objective: object,
        constraints: list,
        phase: Phase,
        floor: float,
        *,
        fractional_bits: int | None = None,
        gain: float = 1,
        bounds: "Bound | ComplexBound | None" = None,
        formulation: MagnitudeFormulation,
        minimum_phase_radius: float = 0.999999,
        complex_taps: bool = False,
    ) -> None:
        from fird.constraint import (  # noqa: PLC0415
            L2CoefficientsConstraint,
            MagnitudeBoundsConstraint,
            PowerLeastSquaresConstraint,
        )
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
            not isinstance(
                c,
                (
                    MagnitudeBoundsConstraint,
                    PowerLeastSquaresConstraint,
                    L2CoefficientsConstraint,
                ),
            )
            for c in constraints
        ):
            raise ValueError(
                "magnitude modes support only MagnitudeBoundsConstraint, PowerLeastSquaresConstraint or L2CoefficientsConstraint"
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
        self.complex_taps = complex_taps
        self.floor = floor
        self.formulation = formulation
        self.fractional_bits = fractional_bits
        self.gain = gain
        self.taps = None
        self.value = None
        self.model = model = pyo.ConcreteModel()
        model.Autocorrelation = pyo.Var(range(order + 1), domain=pyo.Reals)
        if complex_taps:
            model.AutocorrelationImag = pyo.Var(range(1, order + 1), domain=pyo.Reals)
        model.constraints = pyo.ConstraintList()
        model.positivity = pyo.ConstraintList()
        model.error_bounds = pyo.ConstraintList()
        if formulation is MagnitudeFormulation.TAPS:
            self._add_taps(order, bounds, minimum_phase_radius)
        grid = np.linspace(
            -1 if complex_taps else 0,
            1,
            max(33, (16 if complex_taps else 8) * order + 1),
        )
        for row in _power_rows(model, grid):
            model.positivity.add(100 * row >= 100 * floor)
        for constraint in constraints:
            constraint.add_to_problem(model, model.Autocorrelation, gain=gain)
        model.objective = pyo.Objective(
            expr=0
            if self.minimax
            else objective.expression(model, model.Autocorrelation, gain=gain)
        )

    def _add_taps(
        self, order: int, bounds: "Bound | ComplexBound | None", radius: float
    ) -> None:
        """
        Link physical taps to normalized autocorrelations and optional Schur factors.

        Parameters
        ----------
        order : :class:`int`
            Maximum tap index.
        bounds : :class:`~fird.bound.Bound`, :class:`~fird.bound.ComplexBound` or :obj:`None`
            Finite physical intervals for every tap.
        radius : :class:`float`
            Maximum minimum-phase zero radius.
        """
        from fird.bound import Bound, ComplexBound  # noqa: PLC0415

        bound_type = ComplexBound if self.complex_taps else Bound
        if not isinstance(bounds, bound_type):
            raise ValueError(
                f"tap magnitude formulation requires finite {bound_type.__name__} endpoints"
            )
        model = self.model
        scale = 1 if self.fractional_bits is None else 2**self.fractional_bits
        model.Coefficients = pyo.Var(
            range(order + 1),
            domain=pyo.Reals if self.fractional_bits is None else pyo.Integers,
        )
        parts = [model.Coefficients]
        if self.complex_taps:
            model.CoefficientsImag = pyo.Var(
                range(order + 1), domain=model.Coefficients[0].domain
            )
            parts.append(model.CoefficientsImag)
        bounds.apply_to(*parts, self.fractional_bits)
        for coefficient in (v for part in parts for v in part.values()):
            if coefficient.lb is None or coefficient.ub is None:
                raise ValueError(
                    "tap magnitude formulation requires finite Bound endpoints"
                )
        taps = [model.Coefficients[n] / (scale * self.gain) for n in range(order + 1)]
        imag = (
            [model.CoefficientsImag[n] / (scale * self.gain) for n in range(order + 1)]
            if self.complex_taps
            else [0] * len(taps)
        )
        if self.fractional_bits is None:
            # At zero every tap product has zero gradient. Start a continuous
            # solve with an impulse instead, skipping taps pinned to zero.
            for variables in parts:
                if all(v.lb <= 0 <= v.ub for v in variables.values()):
                    for v in variables.values():
                        if v.lb != v.ub:
                            v.set_value(
                                min(self.gain, v.ub / 2)
                                if v.ub >= -v.lb
                                else max(-self.gain, v.lb / 2)
                            )
                            break
        model.tap_links = pyo.ConstraintList()
        for k in range(order + 1):
            terms = range(order + 1 - k)
            real_lag = pyo.quicksum(
                taps[n + k] * taps[n] + imag[n + k] * imag[n] for n in terms
            )
            self._link_lag(model.Autocorrelation[k], real_lag)
            if self.complex_taps and k:
                imag_lag = pyo.quicksum(
                    imag[n + k] * taps[n] - taps[n + k] * imag[n] for n in terms
                )
                self._link_lag(model.AutocorrelationImag[k], imag_lag)
        if self.phase is not Phase.MINIMUM:
            return
        # A_m(z) = A_{m-1}(z) + k_m z^-m A_{m-1}(z^-1).
        # Reflection coefficients in [-1, 1] give closed-unit-disk roots;
        # scaling coefficient i by radius**i moves them inside the unit circle.
        model.Reflection = pyo.Var(range(1, order + 1), bounds=(-1, 1))
        keys = [(m, i) for m in range(order + 1) for i in range(m + 1)]
        model.Schur = pyo.Var(keys, bounds=lambda _, m, i: (-comb(m, i), comb(m, i)))
        if self.complex_taps:
            model.ReflectionImag = pyo.Var(range(1, order + 1), bounds=(-1, 1))
            model.SchurImag = pyo.Var(
                keys, bounds=lambda _, m, i: (-comb(m, i), comb(m, i))
            )
        for m in range(order + 1):
            model.Schur[m, 0].fix(1)
            if self.complex_taps:
                model.SchurImag[m, 0].fix(0)
            if m:
                model.tap_links.add(model.Schur[m, m] == model.Reflection[m])
                if self.complex_taps:
                    model.tap_links.add(
                        model.SchurImag[m, m] == model.ReflectionImag[m]
                    )
                    model.tap_links.add(
                        model.Reflection[m] ** 2 + model.ReflectionImag[m] ** 2 <= 1
                    )
                for i in range(1, m):
                    model.tap_links.add(
                        model.Schur[m, i]
                        == model.Schur[m - 1, i]
                        + model.Reflection[m] * model.Schur[m - 1, m - i]
                        + (
                            model.ReflectionImag[m] * model.SchurImag[m - 1, m - i]
                            if self.complex_taps
                            else 0
                        )
                    )
                    if self.complex_taps:
                        model.tap_links.add(
                            model.SchurImag[m, i]
                            == model.SchurImag[m - 1, i]
                            + model.ReflectionImag[m] * model.Schur[m - 1, m - i]
                            - model.Reflection[m] * model.SchurImag[m - 1, m - i]
                        )
        # Exclude an identically zero polynomial without selecting the sign.
        minimum = 1 / (scale * self.gain) if self.fractional_bits is not None else 1e-8
        model.tap_links.add(taps[0] ** 2 + imag[0] ** 2 >= minimum**2)
        for i in range(1, order + 1):
            ai = model.SchurImag[order, i] if self.complex_taps else 0
            model.tap_links.add(
                taps[i] == radius**i * (taps[0] * model.Schur[order, i] - imag[0] * ai)
            )
            if self.complex_taps:
                model.tap_links.add(
                    imag[i]
                    == radius**i * (imag[0] * model.Schur[order, i] + taps[0] * ai)
                )

    def _link_lag(self, variable: pyo.Var, expression: NumericValue) -> None:
        low, high = compute_bounds_on_expr(expression)
        variable.setlb(low)
        variable.setub(high)
        self.model.tap_links.add(variable == expression)

    def _feasible(
        self,
        solver: OptSolver,
        progress: _Progress,
        objective_scale: float,
        constraint_scale: float,
        solve_options: dict,
    ) -> SolverResults:
        model = self.model

        def solve_trial() -> SolverResults:
            result = solver.solve(
                model, tee=progress.tee, load_solutions=False, **solve_options
            )
            # With no primal to load, the model can still hold coefficients
            # from an earlier trial. They do not establish feasibility here.
            if pyo.check_optimal_termination(result) and not len(result.solution):
                result.solver.status = pyo.SolverStatus.error
                result.solver.termination_condition = TerminationCondition.error
                result.solver.message = (
                    "Solver reported optimal termination without a primal solution"
                )
            return result

        for _ in range(100):
            with _solver_scaling(model, objective_scale, constraint_scale):
                result = solve_trial()
                # Repeated changes to nearly active bisection masks can leave
                # HiGHS with an ill-conditioned reusable simplex basis. Retry
                # from a fresh instance without changing the configured solver.
                if solver.name == "highs" and result.solver.termination_condition in (
                    TerminationCondition.unknown,
                    TerminationCondition.error,
                ):
                    solver.set_instance(model)
                    result = solve_trial()
            if not pyo.check_optimal_termination(result):
                return result
            model.solutions.load_from(result)
            correlation = self._correlation()
            frequencies, values = _power_extrema(correlation)
            violating = frequencies[
                values < self.floor - 1e-10 * max(1, correlation[0].real)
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

    def _correlation(self) -> np.ndarray:
        model = self.model
        result = np.array([pyo.value(v) for v in model.Autocorrelation.values()])
        if self.complex_taps:
            result = result + 1j * np.array(
                [0, *(pyo.value(v) for v in model.AutocorrelationImag.values())]
            )
        return result

    def _set_correlation(self, values: np.ndarray) -> None:
        parts = [(self.model.Autocorrelation, values.real)]
        if self.complex_taps:
            parts.append((self.model.AutocorrelationImag, values.imag[1:]))
        for variables, component in parts:
            for variable, value in zip(variables.values(), component, strict=True):
                variable.set_value(float(value))

    def _set_error(self, rows: Sequence[ConstraintData], bound: float) -> None:
        spec = self.specification
        for row, target, weight in zip(
            rows,
            spec.desired_values,
            spec.weights,
            strict=True,
        ):
            lower = float(max(0, target - bound / weight) ** 2)
            upper = float((target + bound / weight) ** 2)
            row.set_value((lower, row.body, upper))

    def _recover_linked_taps(self) -> tuple[np.ndarray, np.ndarray]:
        native = np.array([pyo.value(v) for v in self.model.Coefficients.values()])
        if self.complex_taps:
            native = native + 1j * np.array(
                [pyo.value(v) for v in self.model.CoefficientsImag.values()]
            )
        if self.fractional_bits is not None:
            if np.max(np.abs(native - np.rint(native))) > 1e-5:
                raise RuntimeError("magnitude solution violates the coefficient grid")
            native = np.rint(native)
        for variable, value in zip(
            self.model.Coefficients.values(), native, strict=True
        ):
            variable.set_value(float(value.real))
        if self.complex_taps:
            for variable, value in zip(
                self.model.CoefficientsImag.values(), native.imag, strict=True
            ):
                variable.set_value(float(value))
        scale = 1 if self.fractional_bits is None else 2**self.fractional_bits
        physical = native / scale
        taps = physical / self.gain
        if self.phase is Phase.MINIMUM and (
            taps[0] == 0 or np.any(np.abs(np.roots(taps)) >= 1)
        ):
            raise RuntimeError(
                "could not verify strict minimum phase of optimized taps"
            )
        return taps, physical

    def solve(
        self,
        solver: str | OptSolver | None,
        objective_scale: float,
        constraint_scale: float,
        log: LogDestination,
        verbose: bool,
        *,
        assert_optimal: bool = False,
        solver_options: dict[str, object] | None = None,
        max_time: float | None = None,
        initial_coefficients: npt.ArrayLike | None = None,
    ) -> SolverResults:
        self.taps = self.value = None
        if solver is None:
            linear_minimax = (
                self.minimax
                and self.formulation is MagnitudeFormulation.AUTOCORRELATION
            )
            solver = pyo.SolverFactory(
                _default_solver(
                    self.model, "highs" if linear_minimax else "scip_direct"
                )
            )
            if solver.name == "highs":
                solver.options["primal_feasibility_tolerance"] = 1e-9
                solver.options["dual_feasibility_tolerance"] = 1e-9
            elif solver.name == "scip_direct":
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
            taps = _initial_taps(
                initial_coefficients,
                len(self.model.Autocorrelation),
                complex_taps=self.complex_taps,
            )
            if self.formulation is MagnitudeFormulation.TAPS:
                parts = [self.model.Coefficients]
                _seed_component(parts[0], taps.real, self.fractional_bits)
                if self.complex_taps:
                    parts.append(self.model.CoefficientsImag)
                    _seed_component(parts[1], taps.imag, self.fractional_bits)
            else:
                parts = [self.model.Autocorrelation]
                if self.complex_taps:
                    parts.append(self.model.AutocorrelationImag)
                normalized = taps / self.gain
                correlation = np.correlate(normalized, normalized, mode="full")
                self._set_correlation(correlation[len(taps) - 1 :])
            solver, solve_options = _start_solver(
                solver, {id(v) for part in parts for v in part.values()}
            )
        with _solver_logging(
            solver, log, verbose, solver_options, max_time
        ) as progress:

            def feasible() -> SolverResults:
                return self._feasible(
                    solver, progress, objective_scale, constraint_scale, solve_options
                )

            if self.minimax:
                # Keep the same rows throughout bisection so that imported
                # constraint suffixes still refer to the accepted solution.
                self.model.error_bounds.clear()
                rows = [
                    self.model.error_bounds.add(power >= 0)
                    for power in _power_rows(self.model, self.specification.frequencies)
                ]
                lower, upper = 0.0, 1.0
                for _ in range(60):
                    self._set_error(rows, upper)
                    result = feasible()
                    if pyo.check_optimal_termination(result):
                        break
                    if (
                        result.solver.termination_condition
                        != TerminationCondition.infeasible
                    ):
                        return _checked_result(result, assert_optimal)
                    upper *= 2
                else:
                    return _checked_result(result, assert_optimal)
                # Keep the globally checked solution with its feasible bound.
                # Later positivity refinements can load intermediate solutions
                # even when the trial ultimately proves infeasible.
                upper_solution = self.model.solutions[0]
                # First test zero, so exact targets do not acquire a ripple.
                trial = 0.0
                for _ in range(80):
                    self._set_error(rows, trial)
                    trial_result = feasible()
                    if pyo.check_optimal_termination(trial_result):
                        upper = trial
                        result = trial_result
                        upper_solution = self.model.solutions[0]
                    elif (
                        trial_result.solver.termination_condition
                        == TerminationCondition.infeasible
                    ):
                        lower = trial
                    else:
                        return _checked_result(trial_result, assert_optimal)
                    if upper - lower <= 1e-7 * max(1, upper):
                        break
                    trial = (lower + upper) / 2
                self._set_error(rows, upper)
                self.model.solutions.solutions[:] = [upper_solution]
                self.model.solutions.select(0)
            else:
                result = feasible()
            if not pyo.check_optimal_termination(result):
                return _checked_result(result, assert_optimal)
            correlation = self._correlation()
            if self.formulation is MagnitudeFormulation.AUTOCORRELATION:
                taps = _spectral_factor(correlation, self.phase is Phase.MINIMUM)
                physical = self.gain * taps
            else:
                taps, physical = self._recover_linked_taps()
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
            # Check recovered taps against the full model, including quadratic
            # power budgets, user masks and the final bisection bracket.
            recovered = np.correlate(taps, taps, mode="full")[len(taps) - 1 :]
            self._set_correlation(recovered)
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
                self._set_correlation(correlation)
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
                reported_value = float(self.gain**2 * np.vdot(taps, taps).real)
            self.taps = physical
            self.value = reported_value
            progress.info(
                "Magnitude design finished using %s formulation", self.formulation.value
            )
            return _checked_result(result, assert_optimal)
