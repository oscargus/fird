"""Shared real-variable formulations of complex sampled responses."""

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from numbers import Integral
from typing import TYPE_CHECKING, Literal

import numpy as np
import numpy.typing as npt
import pyomo.environ as pyo
from pyomo.common.modeling import unique_component_name
from pyomo.core.expr.numeric_expr import NumericValue
from pyomo.repn import generate_standard_repn
from scipy.special import erf, wofz

from fird._cascade import _cascade_response
from fird._frequency import _UNSET, _nyquist, _PlotRate
from fird._plot import _plot_axes, _plot_nyquist
from fird._specification import _frequency_grid, _real_array, _sample_indices

if TYPE_CHECKING:
    from matplotlib.axes import Axes


def _response_method(
    method: Literal["quadratic", "linear"], projection_count: int
) -> None:
    if method not in ("quadratic", "linear"):
        raise ValueError("method must be 'quadratic' or 'linear'")
    if (
        isinstance(projection_count, bool)
        or not isinstance(projection_count, Integral)
        or projection_count < 4
    ):
        raise ValueError("projection_count must be an integer >= 4")


def _fractional_delay_samples(
    frequency_range: npt.ArrayLike,
    delay: float,
    points: int,
    *,
    fs: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return samples and the ideal causal fractional-delay response.

    Parameters
    ----------
    frequency_range : :obj:`~numpy.typing.ArrayLike`
        Increasing pair of Nyquist-normalized frequency endpoints.
    delay : :class:`float`
        Finite total target delay in samples.
    points : :class:`int`
        Number of uniformly spaced frequencies, including both endpoints.
        Must be at least two.
    fs : :class:`float`, optional
        Sample rate for frequency endpoints in Hz.
    """
    endpoints = _real_array(frequency_range, "frequency_range") / _nyquist(fs)
    if (
        endpoints.shape != (2,)
        or not np.all(np.isfinite(endpoints))
        or np.any(np.abs(endpoints) > 1)
        or endpoints[0] >= endpoints[1]
    ):
        raise ValueError("frequency_range must be an increasing finite pair in [-1, 1]")
    if not np.isfinite(delay):
        raise ValueError("delay must be finite")
    if (
        isinstance(points, (bool, np.bool_))
        or not isinstance(points, (int, np.integer))
        or points < 2
    ):
        raise ValueError("points must be an integer >= 2")
    frequencies = np.linspace(*endpoints, int(points))
    desired = np.exp(-1j * np.pi * frequencies * float(delay))
    return frequencies, desired


def _differentiator_samples(
    frequency_range: npt.ArrayLike,
    delay: float,
    points: int,
    order: float,
    *,
    fs: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Sample the principal-branch derivative with the specified delay.

    Parameters
    ----------
    frequency_range : :obj:`~numpy.typing.ArrayLike`
        Increasing Nyquist-normalized band endpoints.
    delay : :class:`float`
        Target delay in samples.
    points : :class:`int`
        Sample count including both endpoints.
    order : :class:`float`
        Nonnegative derivative order.
    fs : :class:`float`, optional
        Sample rate for frequency endpoints in Hz.
    """
    if not np.isfinite(order) or order < 0:
        raise ValueError("order must be finite and nonnegative")
    frequencies, phase = _fractional_delay_samples(
        frequency_range, delay, points, fs=fs
    )
    return frequencies, _differentiator_target(frequencies, order, phase)


def _differentiator_target(
    frequencies: np.ndarray, order: float, phase: np.ndarray
) -> np.ndarray:
    return (1j * np.pi * frequencies) ** order * phase


def _chirp_integral(
    dispersion: float, rates: np.ndarray, lower: float, upper: float
) -> np.ndarray:
    r"""
    Integrate :math:`\frac{e^{j\left(K\omega^2+r\omega\right)}}{2\pi}` in closed form.

    Complete the square as in :ref:`ref-chromatic-dispersion2014`,
    equations (12)-(13).
    Scaled complementary error functions avoid subtracting two values close
    to one and avoid cancellation in the large completing-the-square phase.

    Parameters
    ----------
    dispersion : :class:`float`
        Quadratic phase coefficient :math:`K`.
    rates : :class:`~numpy.ndarray`
        Linear phase coefficients :math:`r`, one per integral.
    lower, upper : :class:`float`
        Angular-frequency integration endpoints in radians per sample.
    """
    width = upper - lower
    midpoint = (upper + lower) / 2
    if dispersion == 0:
        return (
            width
            / (2 * np.pi)
            * np.exp(1j * rates * midpoint)
            * np.sinc(rates * width / (2 * np.pi))
        )
    root = np.sqrt(complex(0, -dispersion))
    # This ordering avoids overflowing rates/(2*K) for very small nonzero K.
    shift = (-1j * rates / 2) / root
    zlo, zhi = root * lower + shift, root * upper + shift
    result = np.empty(rates.shape, dtype=complex)
    positive = (zlo.real >= 0) & (zhi.real >= 0)
    negative = (zlo.real <= 0) & (zhi.real <= 0) & ~positive
    for mask, sign in ((positive, 1), (negative, -1)):
        phase_lo = np.exp(1j * (dispersion * lower**2 + rates[mask] * lower))
        phase_hi = np.exp(1j * (dispersion * upper**2 + rates[mask] * upper))
        result[mask] = sign * (
            phase_lo * wofz(1j * sign * zlo[mask])
            - phase_hi * wofz(1j * sign * zhi[mask])
        )
    crossing = ~(positive | negative)
    result[crossing] = np.exp(
        -1j * (rates[crossing] / 4 / dispersion) * rates[crossing]
    ) * (erf(zhi[crossing]) - erf(zlo[crossing]))
    return result / (4 * np.sqrt(np.pi) * root)


def _complex_parts(row: np.ndarray, components: Sequence[tuple]) -> tuple:
    real = pyo.quicksum(
        float(b.real) * a - float(b.imag) * c
        for b, (a, c) in zip(row, components, strict=True)
    )
    imag = pyo.quicksum(
        float(b.imag) * a + float(b.real) * c
        for b, (a, c) in zip(row, components, strict=True)
    )
    return real, imag


def _fold_basis(problem: pyo.Block, basis: np.ndarray) -> tuple[list, np.ndarray]:
    if not hasattr(problem, "_fir_response_reduction"):
        return problem._fir_response[0], basis
    components, indices, signs = problem._fir_response_reduction
    reduced = np.zeros((len(basis), len(components)), dtype=complex)
    np.add.at(reduced.T, indices, (basis * signs).T)
    return components, reduced


def _complex_errors(
    basis: np.ndarray,
    components: Sequence[tuple],
    desired: np.ndarray,
    weights: np.ndarray,
) -> list[tuple]:
    """
    Form complex response errors without complex solver expressions.

    Parameters
    ----------
    basis : :class:`~numpy.ndarray`
        Complex response basis with one column per coefficient and one row
        per sample after flattening the leading dimensions.
    components : :class:`~collections.abc.Sequence` of :class:`tuple`
        Real and imaginary solver expressions for each coefficient.
    desired : :class:`~numpy.ndarray`
        Complex targets aligned with the basis samples.
    weights : :class:`~numpy.ndarray`
        Sample weights aligned with the targets. Returned unchanged alongside
        each real and imaginary error pair.
    """
    errors = []
    for row, target, weight in zip(
        basis.reshape(-1, len(components)),
        desired.ravel(),
        weights.ravel(),
        strict=True,
    ):
        real, imag = _complex_parts(row, components)
        errors.append((real - float(target.real), imag - float(target.imag), weight))
    return errors


def _sampled_fir_basis(
    problem: pyo.Block, frequencies: np.ndarray
) -> tuple[list, np.ndarray]:
    if not hasattr(problem, "_fir_response"):
        raise ValueError("sampled response specifications require FIRDesigner")
    if hasattr(problem, "GainScale"):
        raise ValueError("sampled response specifications require fixed gain")
    components, period, cascade, gain = problem._fir_response
    basis = np.exp(
        -1j * np.pi * frequencies[:, None] * period * np.arange(len(components))
    )
    components, basis = _fold_basis(problem, basis)
    if cascade is not None:
        basis *= _cascade_response(cascade, frequencies)[:, None]
    return components, basis / gain


def _explicit_errors(problem: pyo.ConcreteModel, errors: list[tuple]) -> list[tuple]:
    # Keep squared errors diagonal after a solver expands its expressions.
    # The affine equalities preserve the exact response and target semantics.
    real_errors = pyo.Var(range(len(errors)), domain=pyo.Reals)
    imag_errors = pyo.Var(range(len(errors)), domain=pyo.Reals)
    problem.add_component(
        unique_component_name(problem, "response_real_error"), real_errors
    )
    problem.add_component(
        unique_component_name(problem, "response_imag_error"), imag_errors
    )
    for i, (real, imag, _) in enumerate(errors):
        problem.constraints.add(real_errors[i] == real)
        problem.constraints.add(imag_errors[i] == imag)
    return [
        (real_errors[i], imag_errors[i], weight)
        for i, (_, _, weight) in enumerate(errors)
    ]


def _diagonal_quadratic(problem: pyo.Block, expression: NumericValue) -> NumericValue:
    """
    Expose a convex dense quadratic through linear links and squared variables.

    Parameters
    ----------
    problem : :class:`~pyomo.core.base.PyomoModel.ConcreteModel`
        Model receiving auxiliary variables and linear links in its
        ``constraints`` constraint list.
    expression : :class:`~pyomo.core.expr.numeric_expr.NumericValue`
        Quadratic expression to factor. Nonquadratic, already diagonal, or
        nonconvex expressions are returned unchanged.
    """
    repn = generate_standard_repn(expression)
    if not repn.is_quadratic() or all(a is b for a, b in repn.quadratic_vars):
        return expression
    variables = list({id(v): v for pair in repn.quadratic_vars for v in pair}.values())
    indices = {id(v): i for i, v in enumerate(variables)}
    gram = np.zeros((len(variables), len(variables)))
    for (a, b), coefficient in zip(
        repn.quadratic_vars, repn.quadratic_coefs, strict=True
    ):
        i, j = indices[id(a)], indices[id(b)]
        gram[i, j] += float(coefficient) / 2
        gram[j, i] += float(coefficient) / 2
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    tolerance = (
        100 * np.finfo(float).eps * len(variables) * max(1, np.max(np.abs(eigenvalues)))
    )
    if np.min(eigenvalues) < -tolerance:
        return expression
    factor = np.sqrt(np.maximum(eigenvalues, 0))[:, None] * eigenvectors.T
    transformed = pyo.Var(range(len(factor)), domain=pyo.Reals)
    problem.add_component(
        unique_component_name(problem, "quadratic_factor"), transformed
    )
    for i, row in enumerate(factor):
        problem.constraints.add(
            transformed[i]
            == pyo.quicksum(float(c) * v for c, v in zip(row, variables, strict=True))
        )
    return (
        pyo.quicksum(transformed[i] ** 2 for i in transformed)
        + pyo.quicksum(
            float(c) * v
            for c, v in zip(repn.linear_coefs, repn.linear_vars, strict=True)
        )
        + float(repn.constant)
    )


@contextmanager
def _factored_objective(model: pyo.ConcreteModel, enabled: bool) -> Iterator[None]:
    if not enabled or model.objective.expr.polynomial_degree() != 2:
        yield
        return
    integers = any(
        v.is_integer() and not v.fixed
        for v in model.component_data_objects(pyo.Var, active=True)
    )
    if not integers and all(
        c.body.polynomial_degree() in (0, 1)
        for c in model.component_data_objects(pyo.Constraint, active=True)
    ):
        yield
        return
    original = model.objective.expr
    block = pyo.Block()
    model.add_component(unique_component_name(model, "objective_factorization"), block)
    try:
        block.constraints = pyo.ConstraintList()
        model.objective.set_value(_diagonal_quadratic(block, original))
        yield
    finally:
        model.objective.set_value(original)
        model.del_component(block)


class _DelayTarget:
    def target_response(self, frequencies: npt.ArrayLike) -> np.ndarray:
        """
        Evaluate the ideal causal delay response.

        Parameters
        ----------
        frequencies : 1D :obj:`~numpy.typing.ArrayLike`
            Frequencies normalized to Nyquist.

        Returns
        -------
        :class:`numpy.ndarray`
            Desired response in the supplied frequency order.
        """
        return np.exp(-1j * np.pi * _frequency_grid(frequencies) * self.delay)


class _DerivativeTarget:
    def target_response(self, frequencies: npt.ArrayLike) -> np.ndarray:
        """
        Evaluate the ideal delayed differentiator.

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
        return _differentiator_target(
            grid, self.order, np.exp(-1j * np.pi * grid * self.delay)
        )


class _FIRResponseSpecification:
    _supports_complex_response = True

    def __init__(
        self,
        frequencies: npt.ArrayLike,
        desired_values: npt.ArrayLike | Callable,
        weights: npt.ArrayLike = 1,
        *,
        fs: float | None = None,
    ) -> None:
        self._fs = fs
        self.frequencies = _frequency_grid(frequencies, fs).copy()
        if not self.frequencies.size:
            raise ValueError("frequencies must be nonempty")
        self.desired_values = (
            desired_values
            if callable(desired_values)
            else self._values(desired_values, "desired_values", complex)
        )
        self.weights = self._values(weights, "weights", float)
        if np.any(self.weights <= 0):
            raise ValueError("weights must be strictly positive")

    def _values(self, values: npt.ArrayLike, name: str, dtype: type) -> np.ndarray:
        array = (
            _real_array(values, name)
            if dtype is float
            else np.asarray(values, dtype=dtype)
        )
        try:
            result = np.broadcast_to(array, self.frequencies.shape).copy()
        except ValueError as exc:
            raise ValueError(f"{name} must broadcast to the frequency grid") from exc
        if not np.all(np.isfinite(result)):
            raise ValueError(f"{name} must be finite")
        return result

    def target_response(self, frequencies: npt.ArrayLike) -> np.ndarray:
        """
        Evaluate a callable target or look up specified design samples.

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
        if callable(self.desired_values):
            values = np.broadcast_to(
                np.asarray(
                    self.desired_values(grid * _nyquist(self.fs)), dtype=complex
                ),
                grid.shape,
            )
            if not np.all(np.isfinite(values)):
                raise ValueError("desired_values must be finite")
            return values.copy()
        return self.desired_values[_sample_indices(grid, self.frequencies)]

    def _target_values(self) -> np.ndarray:
        desired = self.desired_values
        if callable(desired):
            desired = self._values(
                desired(self.frequencies * _nyquist(self.fs)), "desired_values", complex
            )
        return desired

    def plot(
        self,
        ax: "Axes | None" = None,
        *,
        fs: _PlotRate = _UNSET,
        component: Literal["real", "imag", "magnitude", "phase"] = "magnitude",
        **kwargs: object,
    ) -> None:
        r"""
        Plot one component of the full complex target at the supplied samples.

        Parameters
        ----------
        ax : :class:`~matplotlib.axes.Axes`, optional
            Destination axes. Defaults to the current axes.
        fs : :class:`float`, optional
            Omit to use the specification rate; pass None for local Nyquist units
            or a positive sample rate for a physical frequency axis.
        component : {"real", "imag", "magnitude", "phase"}
            Target component. Phase is the principal angle in radians.
        **kwargs : :class:`dict`
            Additional `Matplotlib line properties
            <https://matplotlib.org/stable/api/_as_gen/matplotlib.lines.Line2D.html>`_.
        """
        ax = _plot_axes(ax)
        nyquist = _plot_nyquist(ax, fs, self.fs)
        target = self._target_values()
        if component == "real":
            values = target.real
        elif component == "imag":
            values = target.imag
        elif component == "phase":
            values = np.angle(target)
        elif component == "magnitude":
            values = np.abs(target)
        else:
            raise ValueError("component must be real, imag, magnitude, or phase")
        ax.plot(self.frequencies * nyquist, values, ".", **kwargs)

    def _errors(self, problem: pyo.ConcreteModel) -> list[tuple]:
        components, basis = _sampled_fir_basis(problem, self.frequencies)
        return _complex_errors(basis, components, self._target_values(), self.weights)


class _FIRPeakErrorSpecification(_FIRResponseSpecification):
    def __init__(
        self,
        frequencies: npt.ArrayLike,
        desired_values: npt.ArrayLike | Callable,
        weights: npt.ArrayLike = 1,
        *,
        method: Literal["quadratic", "linear"] = "quadratic",
        projection_count: int = 16,
        fs: float | None = None,
    ) -> None:
        super().__init__(frequencies, desired_values, weights, fs=fs)
        _response_method(method, projection_count)
        self.method = method
        self.projection_count = projection_count

    def _add_peak_bounds(
        self,
        problem: pyo.ConcreteModel,
        bounds: Sequence,
        *,
        squared_bound: bool = False,
    ) -> None:
        _sampled_error_bounds(
            problem,
            self._errors(problem),
            bounds,
            self.method,
            self.projection_count,
            squared_bound=squared_bound,
        )


def _sampled_error_bounds(
    problem: pyo.ConcreteModel,
    errors: list[tuple],
    bounds: Sequence,
    method: Literal["quadratic", "linear"],
    projection_count: int,
    *,
    squared_bound: bool = False,
) -> None:
    if method == "quadratic" and (
        hasattr(problem, "_fir_response") or hasattr(problem, "coefficients_imag")
    ):
        errors = _explicit_errors(problem, errors)
    for (real, imag, weight), bound in zip(errors, bounds, strict=True):
        if method == "quadratic":
            problem.constraints.add(
                (weight * real) ** 2 + (weight * imag) ** 2
                <= (bound if squared_bound else bound**2)
            )
        else:
            radius = np.cos(np.pi / projection_count)
            for theta in 2 * np.pi * np.arange(projection_count) / projection_count:
                problem.constraints.add(
                    weight * (float(np.cos(theta)) * real + float(np.sin(theta)) * imag)
                    <= float(radius) * bound
                )
