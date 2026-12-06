import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from types import NotImplementedType
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import pyomo.environ as pyo
from pyomo.common.modeling import unique_component_name
from pyomo.core.expr.numeric_expr import NumericValue

from fird._adder_graph import _fir_sharing_adders, _sharing_graph
from fird._complexity import _complexity_weights, _fir_complexity, _fir_order
from fird._sharing import _sharing_options
from fird._spt import _spt_terms
from fird.sharing import SharingConfig
from fird.util import _fir_basis, _plot_mag, magnitude_response

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from fird.constraint import (
        Constraint,
        LinearConstraint,
        QuadraticConstraint,
        SharingConstraint,
        SubexpressionSharingConstraint,
    )


class Objective(ABC):
    _need_L1: bool = False
    _need_Linf: bool = False
    _supports_adaptive_gain: bool = False

    @abstractmethod
    def __init__(self) -> None: ...

    @abstractmethod
    def expression(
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
    ) -> NumericValue | float:
        """
        Build the expression to minimize and add any auxiliary model components.

        Parameters
        ----------
        problem : :class:`~pyomo.core.base.PyomoModel.ConcreteModel`
            Model with a ``constraints`` ConstraintList. Auxiliary variables,
            expressions, and constraints are added here as needed.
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

        Returns
        -------
        pyomo.core.expr.numeric_expr.NumericValue or float
            Scalar Pyomo expression representing the objective cost, or a
            numeric constant for an empty compound objective. The caller wraps
            it in a minimizing :class:`~pyomo.core.base.objective.Objective`.

        Notes
        -----
        This method does not create or replace a Pyomo objective. It can mutate
        the model by adding auxiliary components. Error and norm variables
        represent upper bounds that become tight when minimized with positive
        weights. Subclasses implement this method to support both standalone
        and compound objectives. Implementations requiring absolute-value or
        nonzero indicators declare ``_need_L1`` or ``_need_Linf`` respectively
        so the designer supplies the corresponding coefficient variables.
        Custom coefficient/complexity objectives can opt into adaptive gain
        with ``_supports_adaptive_gain = True``. Their expression must remain
        valid when the shared gain multiplier varies; response error
        minimization currently requires fixed gain.
        """
        ...

    def __mul__(self, scale: object) -> "CompoundObjective | NotImplementedType":
        """Scale this objective by a finite nonnegative integer or float."""
        if not isinstance(scale, (int, float)):
            return NotImplemented
        return CompoundObjective([self], [scale])

    def __rmul__(self, scale: object) -> "CompoundObjective | NotImplementedType":
        """Support scalar multiplication with the weight on the left."""
        return self.__mul__(scale)

    def __add__(self, other: object) -> "CompoundObjective | NotImplementedType":
        """Combine two objectives into a sum."""
        if not isinstance(other, Objective):
            return NotImplemented
        return CompoundObjective([self, other])

    def __radd__(self, other: object) -> "Objective | NotImplementedType":
        """Support the initial zero used by Python's sum()."""
        # Python's sum() starts with zero.
        if isinstance(other, (int, float)) and other == 0:
            return self
        return NotImplemented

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


class CompoundObjective(Objective):
    """
    Minimize a weighted sum of objectives.

    Parameters
    ----------
    objectives : sequence of Objective
        Objectives to combine. Nested compound objectives are flattened.
    weights : sequence of int or float, optional
        Finite nonnegative weights, one per objective. Defaults to all ones.
        Zero-weight terms are omitted, including their auxiliary constraints.

    Notes
    -----
    Objectives also support ``a + b``, ``2 * a``, ``a * 0.5``, and
    ``sum([a, b])``. Subtraction and negative weights are unsupported because
    auxiliary error and norm variables are only tight when minimized.
    """

    def __init__(
        self,
        objectives: Sequence[Objective],
        weights: Sequence[int | float] | None = None,
    ) -> None:
        if weights is None:
            weights = [1] * len(objectives)
        if len(objectives) != len(weights):
            raise ValueError("weights must have one entry per objective")
        terms = []
        for objective, weight in zip(objectives, weights, strict=True):
            if not isinstance(objective, Objective):
                raise TypeError("All terms must be objectives")
            if not isinstance(weight, (int, float)):
                raise TypeError("weights must be integers or floats")
            if not np.isfinite(weight) or weight < 0:
                raise ValueError("weights must be finite and nonnegative")
            if weight == 0:
                continue
            children = (
                objective._terms
                if isinstance(objective, CompoundObjective)
                else ((objective, 1),)
            )
            for child, child_weight in children:
                combined_weight = weight * child_weight
                if not np.isfinite(combined_weight):
                    raise ValueError("combined weights must be finite")
                if combined_weight:
                    terms.append((child, combined_weight))
        self._terms = tuple(terms)
        self._need_L1 = any(obj._need_L1 for obj, _ in self._terms)
        self._need_Linf = any(obj._need_Linf for obj, _ in self._terms)
        self._supports_adaptive_gain = all(
            obj._supports_adaptive_gain for obj, _ in self._terms
        )

    def expression(
        self,
        problem: pyo.ConcreteModel,
        coefficients: pyo.Var,
        **kwargs: object,
    ) -> NumericValue | float:
        return pyo.quicksum(
            weight * objective.expression(problem, coefficients, **kwargs)
            for objective, weight in self._terms
        )


class MinimaxObjective(Objective):
    """
    Minimize the maximum of one or more objective values.

    Parameters
    ----------
    objectives : sequence of Objective
        Nonempty sequence of objectives. Scale individual objectives with
        finite nonnegative weights before combining them, for example
        ``MinimaxObjective([2 * error, complexity])``.

    Notes
    -----
    Introduces a shared upper bound on the component expressions and minimizes
    that bound. May be nested within weighted sums or other minimax objectives.
    Quadratic component expressions introduce quadratic constraints and require
    a compatible solver; FIRDesigner selects SCIP automatically.
    """

    def __init__(self, objectives: Sequence[Objective]) -> None:
        if not objectives:
            raise ValueError("MinimaxObjective requires at least one objective")
        if any(not isinstance(obj, Objective) for obj in objectives):
            raise TypeError("All terms must be objectives")
        self._objectives = tuple(objectives)
        self._need_L1 = any(obj._need_L1 for obj in self._objectives)
        self._need_Linf = any(obj._need_Linf for obj in self._objectives)
        self._supports_adaptive_gain = all(
            obj._supports_adaptive_gain for obj in self._objectives
        )

    def expression(
        self,
        problem: pyo.ConcreteModel,
        coefficients: pyo.Var,
        **kwargs: object,
    ) -> NumericValue:
        maximum = pyo.Var(domain=pyo.Reals)
        problem.add_component(unique_component_name(problem, "maximum"), maximum)
        for objective in self._objectives:
            problem.constraints.add(
                objective.expression(problem, coefficients, **kwargs) <= maximum
            )
        return maximum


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

    def expression(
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
    ) -> NumericValue:
        delta = pyo.Var(domain=pyo.NonNegativeReals)
        problem.add_component(unique_component_name(problem, "delta"), delta)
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
        return delta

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

    def expression(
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
        _desired_scale: NumericValue | float = 1,
    ) -> NumericValue:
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
        return (
            pyo.quicksum(
                float(quadratic[i, j])
                * (1 if i == j else 2)
                * variables[i]
                * variables[j]
                for i in range(len(variables))
                for j in range(i, len(variables))
                if quadratic[i, j] != 0
            )
            - 2
            * _desired_scale
            * pyo.quicksum(
                float(value) * var for value, var in zip(linear, variables, strict=True)
            )
            + float(constant) * _desired_scale**2
        )

    def to_constraint(self, bound: float) -> "QuadraticConstraint":
        """
        Limit the same weighted integrated squared error.

        Parameters
        ----------
        bound : float
            Finite nonnegative upper bound on the integral, in squared-error
            units. Weights and integration intervals are preserved.

        Returns
        -------
        fird.constraint.QuadraticConstraint
            Constraint with the same bands, desired values, and weights.
        """
        from fird.constraint import QuadraticConstraint  # noqa: PLC0415 -- conversion avoids an import cycle

        return QuadraticConstraint(
            self._bound_pairs.ravel(),
            self._desired_values_pairs.ravel(),
            bound,
            self._weights.ravel(),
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
    _supports_adaptive_gain = True

    def __init__(self) -> None:
        pass

    def expression(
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
    ) -> NumericValue:
        if Linf_coefficients is None:
            raise ValueError(
                "Linf_coefficients must be provided for FilterOrderObjective"
            )
        return _fir_order(problem, coefficients, Linf_coefficients, odd_order)


class MaxNonzeroCoefficientsObjective(Objective):
    r"""
    Minimize the number of nonzero independent coefficients.

    The objective is :math:`\left\lVert c\right\rVert_0=\sum_i\mathbf{1}_{c_i\ne0}`.

    Independent FIR coefficients count once per symmetry group. Binary
    indicators identify nonzero coefficients; bounds tighten their links.
    """

    _need_Linf = True
    _supports_adaptive_gain = True

    def __init__(
        self,
    ) -> None:
        pass

    def expression(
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
    ) -> NumericValue:
        if Linf_coefficients is None:
            raise ValueError(
                "Linf_coefficients must be provided for MaxNonzeroCoefficientsConstraint"
            )
        return pyo.quicksum(Linf_coefficients.values())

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
    _supports_adaptive_gain = True

    def __init__(self) -> None:
        pass

    def expression(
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
    ) -> NumericValue:
        if L1_coefficients is None:
            raise ValueError(
                "L1_coefficients must be provided for L1CoefficientsConstraint"
            )
        return pyo.quicksum(L1_coefficients.values()) / 2 ** (fractional_bits or 0)


class ComplexityObjective(Objective):
    r"""
    Minimize weighted FIR adders and word registers.

    For each independent coefficient let :math:`T_i` be its CSD term count,
    :math:`z_i` its nonzero indicator, :math:`K=\sum_i z_i`, and
    :math:`a=\mathbf{1}_{K>0}`. Let :math:`P` count active symmetry pairs.
    Multiplier adders number :math:`\sum_i\left(T_i-z_i\right)`; structural
    adders number :math:`P+K-a`, including symmetry pre-adders/subtractors and
    accumulation. Thus :math:`A=\sum_iT_i+P-a`. Shifts and signs are free;
    coefficients do not share partial products by default. The zero filter costs zero.
    With ``subexpression_sharing=True``, multiplier cost instead uses the common
    input CSD pattern model of :class:`~fird.objective.SubexpressionSharingObjective`;
    the structural-adder count and register formula are retained.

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
    subexpression_sharing : bool, default: False
        Jointly optimize reusable CSD patterns for the multiplier block instead
        of using independent CSD multipliers. Applies when adder weight is positive.
    max_pattern_terms : int, optional
        Maximum digits per shared pattern; None permits all fitting patterns.
        Only used with subexpression sharing. One disables shared patterns.
    max_patterns : int, default: 10000
        Candidate-pattern limit when subexpression sharing is enabled.
    adder_graph : SharingConfig, optional
        Select sharing approach, candidate spaces, and multiplier depth.
        None retains independent CSD costs. Cannot be combined with legacy
        ``subexpression_sharing`` or nondefault pattern options.

    Notes
    -----
    Positive adder weight requires fixed-point precision and finite
    :class:`~fird.bound.Bound` endpoints on unfixed independent coefficients.
    :class:`~fird.constraint.ComplexityConstraint` limits the same cost.

    Warns
    -----
    UserWarning
        With zero adder weight, this minimizes a positive multiple of filter
        order. Use :class:`~fird.objective.FilterOrderObjective` for that purpose.
    """

    _need_Linf = True
    _supports_adaptive_gain = True

    def __init__(
        self,
        *,
        adder_weight: float = 1,
        register_weight: float = 1,
        subexpression_sharing: bool = False,
        max_pattern_terms: int | None = None,
        max_patterns: int = 10000,
        adder_graph: SharingConfig | None = None,
    ) -> None:
        self.adder_weight, self.register_weight = _complexity_weights(
            adder_weight, register_weight
        )
        self.subexpression_sharing = subexpression_sharing
        self.max_pattern_terms, self.max_patterns = _sharing_options(
            max_pattern_terms, max_patterns
        )
        _sharing_graph(
            adder_graph, subexpression_sharing, max_pattern_terms, max_patterns
        )
        self.adder_graph = adder_graph
        if self.adder_weight == 0:
            warnings.warn(
                "With adder_weight=0, ComplexityObjective minimizes a positive "
                "multiple of filter order; use FilterOrderObjective instead.",
                UserWarning,
                stacklevel=2,
            )

    def expression(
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
    ) -> NumericValue:
        return _fir_complexity(
            problem,
            coefficients,
            Linf_coefficients,
            odd_order=odd_order,
            fractional_bits=fractional_bits,
            period=period,
            adder_weight=self.adder_weight,
            register_weight=self.register_weight,
            subexpression_sharing=self.subexpression_sharing,
            max_pattern_terms=self.max_pattern_terms,
            max_patterns=self.max_patterns,
            adder_graph=self.adder_graph,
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
            bound,
            adder_weight=self.adder_weight,
            register_weight=self.register_weight,
            subexpression_sharing=self.subexpression_sharing,
            max_pattern_terms=self.max_pattern_terms,
            max_patterns=self.max_patterns,
            adder_graph=self.adder_graph,
        )


class SharingObjective(Objective):
    """
    Minimize shared multiplier adders and structural FIR additions.

    Parameters
    ----------
    graph : SharingConfig, optional
        Immutable approach, candidate-space, and depth settings. Defaults to
        ``SharingConfig()`` (magnitude-ordered adder graphs). See the sharing
        documentation for the CSD and unordered hypergraph alternatives.

    Notes
    -----
    Requires fixed-point coefficients and a finite search space. Missing native
    endpoints are inferred from coefficient sets or the designer's ``bigM``
    and emit :class:`~fird.sharing.SharingBoundsWarning`. Set
    ``SharingConfig(warn_missing_bounds=False)`` to suppress it. Signs and
    shifts are free. Counts actual coefficient integers, including adaptive
    gain. The graph's depth excludes structural additions. Word widths,
    pipeline registers, and cascade hardware are excluded. Compatible linear
    response specifications produce MILPs for all three approaches.
    """

    _need_Linf = True
    _supports_adaptive_gain = True

    def __init__(self, *, graph: SharingConfig | None = None) -> None:
        if graph is not None and not isinstance(graph, SharingConfig):
            raise TypeError("graph must be a SharingConfig or None")
        self.graph = SharingConfig() if graph is None else graph

    def expression(
        self,
        problem: pyo.ConcreteModel,
        coefficients: pyo.Var,
        *,
        odd_order: bool = True,
        fractional_bits: int | None = None,
        Linf_coefficients: pyo.Var | None = None,
        **kwargs: object,
    ) -> NumericValue:
        return _fir_sharing_adders(
            problem,
            coefficients,
            Linf_coefficients,
            odd_order=odd_order,
            fractional_bits=fractional_bits,
            config=self.graph,
        )

    def to_constraint(self, bound: int) -> "SharingConstraint":
        """
        Return an adder budget with identical graph-search settings.

        Parameters
        ----------
        bound : int
            Nonnegative upper bound on multiplier and structural adders.
        """
        from fird.constraint import SharingConstraint  # noqa: PLC0415 -- avoids an import cycle

        return SharingConstraint(bound, graph=self.graph)


class SubexpressionSharingObjective(SharingObjective):
    """
    Minimize FIR adders with shared CSD subexpressions.

    Jointly select fixed-point coefficients and reusable signed-digit patterns
    following Gustafsson and Wanhammar, MWSCAS 2002, DOI
    ``10.1109/MWSCAS.2002.1186957``. A pattern is built from a smaller available
    pattern and one signed digit. Its adder is counted once across the common
    input multiplier block. Coefficient combination and symmetry-related
    structural additions are also counted. Shifts and signs are free.

    Parameters
    ----------
    max_pattern_terms : int, optional
        Maximum nonzero digits per shared pattern. None permits all patterns
        fitting the bounded coefficients. One disables shared patterns and
        recovers independent CSD multiplier costs. Limits restrict the search
        space; they do not limit total digits per coefficient.
    max_patterns : int, default: 10000
        Maximum number of candidate shared patterns before raising ValueError.
        Pattern counts grow rapidly with coefficient width. Tighten bounds or
        limit pattern terms to reduce model size.

    Notes
    -----
    Requires fixed-point precision and finite native bounds on unfixed taps.
    Includes a CSD carry digit. Fixed coefficients use only matching patterns.
    The zero filter costs zero; symmetry copies share coefficient products.
    Counts additions and subtractions, excluding registers, word widths,
    pipeline stages, and cascade hardware. This optimizes within CSD pattern
    sharing, not unrestricted adder graphs. With ``unity_gain=False``, the
    designer jointly adapts gain while counting the actual integer coefficients.
    Compatible specifications produce MILPs; quadratic costs or constraints
    retain their existing solver requirements.

    The model block ``SharedSubexpressions`` exposes ``available`` patterns,
    ``uses[index, sign, shift, pattern]``, ``multiplier_adders``,
    ``structural_adders``, and ``total_adders``. Pattern values are positive
    odd integers; uses apply a sign and a left shift in coefficient-grid units.
    """

    _need_Linf = True
    _supports_adaptive_gain = True

    def __init__(
        self, *, max_pattern_terms: int | None = None, max_patterns: int = 10000
    ) -> None:
        self.max_pattern_terms, self.max_patterns = _sharing_options(
            max_pattern_terms, max_patterns
        )
        super().__init__(
            graph=SharingConfig(
                approach="csd",
                max_subexpression_terms=self.max_pattern_terms,
                max_candidates=self.max_patterns,
            )
        )

    def expression(
        self,
        problem: pyo.ConcreteModel,
        coefficients: pyo.Var,
        *,
        odd_order: bool = True,
        fractional_bits: int | None = None,
        Linf_coefficients: pyo.Var | None = None,
        **kwargs: object,
    ) -> NumericValue:
        return super().expression(
            problem,
            coefficients,
            Linf_coefficients=Linf_coefficients,
            odd_order=odd_order,
            fractional_bits=fractional_bits,
            **kwargs,
        )

    def to_constraint(self, bound: int) -> "SubexpressionSharingConstraint":
        """
        Return an adder budget preserving the pattern-search settings.

        Parameters
        ----------
        bound : int
            Nonnegative upper bound on multiplier and structural adders.
        """
        from fird.constraint import SubexpressionSharingConstraint  # noqa: PLC0415 -- conversion avoids an import cycle

        return SubexpressionSharingConstraint(
            bound,
            max_pattern_terms=self.max_pattern_terms,
            max_patterns=self.max_patterns,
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

    _supports_adaptive_gain = True

    def __init__(self) -> None:
        pass

    def expression(
        self,
        problem: pyo.ConcreteModel,
        coefficients: pyo.Var,
        *,
        fractional_bits: int | None = None,
        **kwargs: object,
    ) -> NumericValue:
        terms = _spt_terms(
            problem, [(i, var, fractional_bits) for i, var in coefficients.items()]
        )
        return pyo.quicksum(terms)

    def to_constraint(self, bound: int) -> "Constraint":
        from fird.constraint import SPTTermConstraint  # noqa: PLC0415 -- conversion avoids an import cycle

        return SPTTermConstraint(bound)
