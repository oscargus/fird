import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from functools import partial as _partial
from itertools import pairwise
from types import NotImplementedType
from typing import TYPE_CHECKING, Literal

import numpy as np
import numpy.typing as npt
import pyomo.environ as pyo
from pyomo.common.modeling import unique_component_name
from pyomo.core.expr.numeric_expr import NumericValue
from scipy.integrate import quad_vec as _quad_vec

from fird._adder_graph import _fir_sharing_adders
from fird._cascade import _require_fir_cascade
from fird._cic import (
    _check_cic_points,
    _cic_bands,
    _cic_response,
    _configure_sampled_cic,
)
from fird._coefficient import _fir_coefficient_energy, _fir_coefficient_l1
from fird._complexity import (
    _complexity_weights,
    _CountMode,
    _fir_complexity,
    _fir_nonzero_count,
    _fir_order,
    _validate_count_mode,
)
from fird._frequency import (
    _UNSET,
    _FrequencySpec,
    _nyquist,
    _PlotRate,
    _sampled_weights,
)
from fird._group_delay import _delay_limit, _GroupDelaySpec
from fird._hamming import _hamming_distance
from fird._magnitude import (
    _MagnitudeTarget,
    _piecewise_magnitude_samples,
    _power_rows,
)
from fird._plot import _plot_axes, _plot_nyquist
from fird._response import (
    _chirp_integral,
    _DelayTarget,
    _DerivativeTarget,
    _differentiator_samples,
    _FIRPeakErrorSpecification,
    _FIRResponseSpecification,
    _fractional_delay_samples,
)
from fird._specification import (
    ResponseFunction,
    _band_point_counts,
    _BandTarget,
    _frequency_grid,
    _FunctionTarget,
    _linear_band_pairs,
    _real_array,
    _sample_bands,
    _SampledAmplitudeTarget,
)
from fird._spt import _fir_spt_entries, _spt_component, _spt_terms
from fird._step import _step_indices, _step_response, _step_values
from fird.sharing import SharingConfig
from fird.symmetry import Symmetry, _amplitude_symmetry, _FIRSymmetry
from fird.util import _plot_mag

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from fird.constraint import (
        Constraint,
        LinearConstraint,
        PiecewiseFunctionConstraint,
        PiecewiseLinearConstraint,
        PiecewiseLinearMagnitudeBoundsConstraint,
        PiecewiseLinearPowerLeastSquaresConstraint,
        PiecewiseQuadraticConstraint,
        PowerLeastSquaresConstraint,
        RaisedCosineLeastSquaresConstraint,
        RaisedCosineLinearConstraint,
        RaisedCosineQuadraticConstraint,
        RootRaisedCosineQuadraticConstraint,
        SharingConstraint,
        StepResponseConstraint,
    )


def _error_epigraph(problem: pyo.Block, name: str, domain: pyo.Set) -> pyo.Var:
    variable = pyo.Var(domain=domain)
    problem.add_component(unique_component_name(problem, name), variable)
    variable._fird_error_epigraph = True
    return variable


class Objective(_FrequencySpec, ABC):
    """
    Abstract base class for FIR filter design objectives.

    Subclasses implement :meth:`expression` to return a scalar cost and add
    any required auxiliary model components. The designer creates the Pyomo
    objective and selects an appropriate solver.

    Objectives support addition and multiplication by finite nonnegative
    weights through :class:`CompoundObjective`. Use :class:`MinimaxObjective`
    to minimize the maximum of several costs instead. Component costs retain
    their own units; weights do not normalize them automatically.
    Conversion with :meth:`to_constraint` is available only for objectives
    with a corresponding constraint formulation.
    """

    _supports_complex_response: bool = False
    _need_L1: bool = False
    _need_Linf: bool = False
    _supports_adaptive_gain: bool = False

    def _reported_value(self, value: float) -> float:
        return value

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
        symmetry: _FIRSymmetry = Symmetry.EVEN,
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
        odd_order : :class:`bool`, default: True
            If the filter order is odd or even.
        fractional_bits : :class:`int`, optional
            Number of fractional bits for fixed-point coefficients.
            If not provided, continuous (floating-point) coefficients are used.
        symmetry : :class:`~fird.symmetry.Symmetry` or {"none", "even", "odd", "conjugate"}, default: "even"
            Tap symmetry of the designed filter.
        cascade_filter : 1D :obj:`~numpy.typing.ArrayLike`, optional
            The optional filter in cascade with the designed.
        period : :class:`int`, default: 1
            The period of the designed filter in relation to the specification.
        gain : :class:`float`, default: 1
            Coefficient gain used to normalize frequency responses. Coefficient
            bounds and L1 limits apply to the actual, unnormalized coefficients.
        Linf_coefficients : :class:`~pyomo.core.base.var.Var`, optional
            Binary variables saying if a coefficient is non-zero or not.
        L1_coefficients : :class:`~pyomo.core.base.var.Var`, optional
            Variables with absolute value of the coefficients.

        Returns
        -------
        :class:`~pyomo.core.expr.numeric_expr.NumericValue` or :class:`float`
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
        """
        Scale this objective by a finite nonnegative integer or float.

        Parameters
        ----------
        scale : :class:`int` or :class:`float`
            Finite nonnegative weight applied to this objective.
        """
        if not isinstance(scale, (int, float)):
            return NotImplemented
        return CompoundObjective([self], [scale])

    def __rmul__(self, scale: object) -> "CompoundObjective | NotImplementedType":
        """
        Support scalar multiplication with the weight on the left.

        Parameters
        ----------
        scale : :class:`int` or :class:`float`
            Finite nonnegative weight applied to this objective.
        """
        return self.__mul__(scale)

    def __add__(self, other: object) -> "CompoundObjective | NotImplementedType":
        """
        Combine two objectives into a sum.

        Parameters
        ----------
        other : :class:`~fird.objective.Objective`
            Objective to add with unit weight.
        """
        if not isinstance(other, Objective):
            return NotImplemented
        return CompoundObjective([self, other])

    def __radd__(self, other: object) -> "Objective | NotImplementedType":
        """
        Support the initial zero used by Python's sum().

        Parameters
        ----------
        other : :class:`int` or :class:`float`
            Initial zero value supplied by Python's sum().
        """
        # Python's sum() starts with zero.
        if isinstance(other, (int, float)) and other == 0:
            return self
        return NotImplemented

    def to_constraint(self, bound: float) -> "Constraint":
        """
        Convert objective to the corresponding constraint.

        Parameters
        ----------
        bound : :class:`float`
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


class GroupDelayMinimaxObjective(_GroupDelaySpec, Objective):
    """
    Minimize worst-case weighted group-delay error in output samples.

    Parameters
    ----------
    frequencies : 1D :obj:`~numpy.typing.ArrayLike`
        Nonempty design grid in the units of ``fs``, including negative frequencies if needed.
    desired_delay : :obj:`~numpy.typing.ArrayLike`, default: 0
        Target delay profile in output samples; a scalar broadcasts to the grid.
    weights : :obj:`~numpy.typing.ArrayLike`, default: 1
        Positive weights multiplying delay error, broadcast to the design grid.
    min_magnitude : :class:`float`, default: 0.01
        Strictly positive lower bound on gain-normalized magnitude in the selected
        scope, including the reference sample if supplied.
    free_offset : :class:`bool`, default: False
        Fit one common latency in addition to the specified delay profile.
    reference_frequency : :class:`float`, optional
        Subtract the delay at this frequency before applying the specification.
        Mutually exclusive with ``free_offset``.
    fs : :class:`float`, optional
        Local sample rate. Frequency inputs are in Hz when supplied and normalized
        to local Nyquist otherwise. See :doc:`/frequency-units`.

    Notes
    -----
    Fit the total group delay when a known cascade is present. The cost is
    not squared, including in compound objectives. See :ref:`fir-group-delay`.
    """

    def __init__(
        self,
        frequencies: npt.ArrayLike,
        desired_delay: npt.ArrayLike = 0,
        weights: npt.ArrayLike = 1,
        *,
        min_magnitude: float = 0.01,
        free_offset: bool = False,
        reference_frequency: float | None = None,
        fs: float | None = None,
    ) -> None:
        super().__init__(
            frequencies, min_magnitude, free_offset, reference_frequency, fs=fs
        )
        self.desired_delay = self._values(desired_delay, "desired_delay")
        self.weights = self._values(weights, "weights")
        if np.any(self.weights <= 0):
            raise ValueError("weights must be strictly positive")

    def expression(
        self, problem: pyo.ConcreteModel, coefficients: pyo.Var, **kwargs: object
    ) -> NumericValue:
        # Docstring inherited.
        peak = _error_epigraph(problem, "delay_error", pyo.NonNegativeReals)
        self._bind(
            problem,
            self.desired_delay,
            self.desired_delay,
            radii=[peak / float(weight) for weight in self.weights],
        )
        return peak

    def to_constraint(self, bound: float) -> "Constraint":
        """
        Convert a peak-error limit to sampled delay bounds.

        Parameters
        ----------
        bound : :class:`float`
            Finite nonnegative weighted error in samples.
        """
        from fird.constraint import GroupDelayBoundsConstraint  # noqa: PLC0415

        radius = _delay_limit(bound, "bound") / self.weights
        return GroupDelayBoundsConstraint(
            self.frequencies * _nyquist(self.fs),
            self.desired_delay - radius,
            self.desired_delay + radius,
            min_magnitude=self.min_magnitude,
            free_offset=self.free_offset,
            reference_frequency=None
            if self.reference_frequency is None
            else self.reference_frequency * _nyquist(self.fs),
            fs=self.fs,
        )

    def plot(
        self,
        ax: "Axes | None" = None,
        *,
        fs: _PlotRate = _UNSET,
        **kwargs: object,
    ) -> None:
        r"""
        Plot the sampled delay specification in its own reference frame.

        Parameters
        ----------
        ax : :class:`~matplotlib.axes.Axes`, optional
            Destination axes. Defaults to the current axes.
        fs : :class:`float`, optional
            Omit to use the specification rate; pass None for local Nyquist units
            or a positive sample rate for a physical frequency axis.
        **kwargs : :class:`dict`
            Matplotlib line properties.
        """
        ax = _plot_axes(ax)
        nyquist = _plot_nyquist(ax, fs, self.fs)
        ax.plot(self.frequencies * nyquist, self.desired_delay, ".", **kwargs)


class GroupDelayRippleObjective(GroupDelayMinimaxObjective):
    """
    Minimize peak-to-peak delay ripple after subtracting a specified profile.

    Parameters
    ----------
    frequencies : 1D :obj:`~numpy.typing.ArrayLike`
        Nonempty design grid in the units of ``fs``, including negative frequencies if needed.
    desired_delay : :obj:`~numpy.typing.ArrayLike`, default: 0
        Target delay profile in output samples; a scalar broadcasts to the grid.
    min_magnitude : :class:`float`, default: 0.01
        Strictly positive lower bound on gain-normalized magnitude in the selected
        scope, including the reference sample if supplied.
    fs : :class:`float`, optional
        Local sample rate. Frequency inputs are in Hz when supplied and normalized
        to local Nyquist otherwise. See :doc:`/frequency-units`.

    Notes
    -----
    The cost in samples is the full peak-to-peak spread, not the maximum
    deviation from the best common latency. See :ref:`fir-group-delay`.
    """

    def __init__(
        self,
        frequencies: npt.ArrayLike,
        desired_delay: npt.ArrayLike = 0,
        *,
        min_magnitude: float = 0.01,
        fs: float | None = None,
    ) -> None:
        super().__init__(
            frequencies,
            desired_delay,
            min_magnitude=min_magnitude,
            free_offset=True,
            fs=fs,
        )

    def expression(
        self, problem: pyo.ConcreteModel, coefficients: pyo.Var, **kwargs: object
    ) -> NumericValue:
        # The best common offset is the midpoint of the extreme residuals.
        return 2 * super().expression(problem, coefficients, **kwargs)

    def to_constraint(self, bound: float) -> "Constraint":
        """
        Bound the full peak-to-peak residual spread.

        Parameters
        ----------
        bound : :class:`float`
            Finite nonnegative peak-to-peak delay limit in samples.
        """
        from fird.constraint import GroupDelayRippleConstraint  # noqa: PLC0415

        return GroupDelayRippleConstraint(
            self.frequencies * _nyquist(self.fs),
            bound,
            desired_delay=self.desired_delay,
            min_magnitude=self.min_magnitude,
            fs=self.fs,
        )


def _set_composite_capabilities(
    objective: Objective, children: Sequence[Objective]
) -> None:
    objective._supports_complex_response = all(
        obj._supports_complex_response for obj in children
    )
    objective._need_L1 = any(obj._need_L1 for obj in children)
    objective._need_Linf = any(obj._need_Linf for obj in children)
    objective._supports_adaptive_gain = all(
        obj._supports_adaptive_gain for obj in children
    )


class CompoundObjective(Objective):
    """
    Minimize a weighted sum of objectives.

    Parameters
    ----------
    objectives : :class:`~collections.abc.Sequence` of :class:`~fird.objective.Objective`
        Objectives to combine. Nested compound objectives are flattened.
    weights : :class:`~collections.abc.Sequence` of :class:`int` or :class:`float`, optional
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
        _set_composite_capabilities(self, [obj for obj, _ in self._terms])

    def expression(
        self,
        problem: pyo.ConcreteModel,
        coefficients: pyo.Var,
        **kwargs: object,
    ) -> NumericValue | float:
        r"""
        Build this objective cost and its auxiliary model components.

        Parameters
        ----------
        problem : :class:`~pyomo.core.base.PyomoModel.ConcreteModel`
            Model with a ``constraints`` ConstraintList. Auxiliary variables,
            expressions, and constraints are added here as needed.
        coefficients : :class:`~pyomo.core.base.var.Var`
            Coefficient variables.
        **kwargs : :class:`object`
            Additional designer context, following :meth:`Objective.expression`.

        Returns
        -------
        :class:`~pyomo.core.expr.numeric_expr.NumericValue` or :class:`float`
            Scalar cost, in the units described by :class:`CompoundObjective`.
        """
        return pyo.quicksum(
            weight * objective.expression(problem, coefficients, **kwargs)
            for objective, weight in self._terms
        )


class MinimaxObjective(Objective):
    """
    Minimize the maximum of one or more objective values.

    Parameters
    ----------
    objectives : :class:`~collections.abc.Sequence` of :class:`~fird.objective.Objective`
        Nonempty sequence of objectives. Scale individual objectives with
        finite nonnegative weights before combining them, for example
        ``MinimaxObjective([2 * error, complexity])``.

    Notes
    -----
    Introduces a shared upper bound on the component expressions and minimizes
    that bound. May be nested within weighted sums or other minimax objectives.
    Quadratic component expressions introduce quadratic constraints and require
    a compatible solver; :class:`~fird.designer.FIRDesigner` selects SCIP automatically.
    """

    def __init__(self, objectives: Sequence[Objective]) -> None:
        if not objectives:
            raise ValueError("MinimaxObjective requires at least one objective")
        if any(not isinstance(obj, Objective) for obj in objectives):
            raise TypeError("All terms must be objectives")
        self._objectives = tuple(objectives)
        _set_composite_capabilities(self, self._objectives)

    def to_constraint(self, bound: float) -> "Constraint":
        """
        Bound the original maximum without changing its component units.

        Parameters
        ----------
        bound : :class:`float`
            Finite upper bound in the units of the composed objective expression.
            In particular, squared-error terms retain squared units.
        """
        from fird.constraint import _ObjectiveUpperBound  # noqa: PLC0415

        return _ObjectiveUpperBound(self, bound)

    def expression(
        self,
        problem: pyo.ConcreteModel,
        coefficients: pyo.Var,
        **kwargs: object,
    ) -> NumericValue:
        r"""
        Build this objective cost and its auxiliary model components.

        Parameters
        ----------
        problem : :class:`~pyomo.core.base.PyomoModel.ConcreteModel`
            Model with a ``constraints`` ConstraintList. Auxiliary variables,
            expressions, and constraints are added here as needed.
        coefficients : :class:`~pyomo.core.base.var.Var`
            Coefficient variables.
        **kwargs : :class:`object`
            Additional designer context, following :meth:`Objective.expression`.

        Returns
        -------
        :class:`~pyomo.core.expr.numeric_expr.NumericValue` or :class:`float`
            Scalar cost, in the units described by :class:`MinimaxObjective`.
        """
        maximum = _error_epigraph(problem, "maximum", pyo.Reals)
        for objective in self._objectives:
            problem.constraints.add(
                objective.expression(problem, coefficients, **kwargs) <= maximum
            )
        return maximum


# The AST-based hook cannot resolve the inherited constructor's parameters.
class MagnitudeMinimaxObjective(_MagnitudeTarget, Objective):  # numpydoc ignore=PR02
    r"""
    Minimize sampled weighted magnitude error without specifying phase.

    Parameters
    ----------
    frequencies : 1D :obj:`~numpy.typing.ArrayLike`
        Finite frequencies in the units of ``fs``; normalized range :math:`\left[-1,1\right]`.
    desired_values : :obj:`~numpy.typing.ArrayLike` or :class:`~collections.abc.Callable`
        Finite nonnegative target magnitudes broadcasting to the grid. A callable
        receives the frequency array.
    weights : :obj:`~numpy.typing.ArrayLike`, default: 1
        Finite strictly positive amplitude-error weights broadcasting to the grid.
    fs : :class:`float`, optional
        Local sample rate. Frequency inputs are in Hz when supplied and normalized
        to local Nyquist otherwise. See :doc:`/frequency-units`.

    Notes
    -----
    Minimizes :math:`\max_i W_i\left|\left|\frac{H\left(f_i\right)}{g}\right|-A_i\right|` by bisection
    on autocorrelation feasibility problems, convex only without linked tap
    constraints. Requires :class:`~fird.designer.FIRDesigner` with
    :class:`~fird.magnitude.Phase` set to ``Phase.UNRESTRICTED`` or
    ``Phase.MINIMUM``. Both standalone reporting
    and constraint conversion use amplitude-error units. Composition is not
    supported. See :ref:`ref-wu1998`, equations (1.5)-(1.6).
    """

    def plot(
        self,
        ax: "Axes | None" = None,
        *,
        fs: _PlotRate = _UNSET,
        plot_db: bool = False,
        **kwargs: object,
    ) -> None:
        r"""
        Plot desired magnitudes at the design frequencies.

        Parameters
        ----------
        ax : :class:`~matplotlib.axes.Axes`, optional
            Destination axes. Defaults to the current axes.
        fs : :class:`float`, optional
            Omit to use the specification rate; pass None for local Nyquist units
            or a positive sample rate for a physical frequency axis.
        plot_db : :class:`bool`, default: False
            Display decibels instead of linear units.
        **kwargs : :class:`dict`
            Additional `Matplotlib line properties
            <https://matplotlib.org/stable/api/_as_gen/matplotlib.lines.Line2D.html>`_.
        """
        ax = _plot_axes(ax)
        nyquist = _plot_nyquist(ax, fs, self.fs)
        values = _plot_mag(self.desired_values, False, plot_db)
        self._plot_curve(ax, values, nyquist, kwargs)

    def expression(
        self, problem: pyo.ConcreteModel, coefficients: pyo.Var, **kwargs: object
    ) -> NumericValue:
        """
        Reject use outside the dedicated magnitude bisection backend.

        Parameters
        ----------
        problem : :class:`~pyomo.core.base.PyomoModel.ConcreteModel`
            Optimization model.
        coefficients : :class:`~pyomo.core.base.var.Var`
            Optimization variables.
        **kwargs : :class:`object`
            Additional designer context.
        """
        raise ValueError(
            "MagnitudeMinimaxObjective requires standalone magnitude bisection"
        )

    def to_constraint(self, bound: float) -> "Constraint":
        """
        Convert weighted peak magnitude error to lower and upper masks.

        Parameters
        ----------
        bound : :class:`float`
            Finite nonnegative bound in weighted amplitude-error units.
        """
        from fird.constraint import MagnitudeBoundsConstraint  # noqa: PLC0415

        lower, upper = self._magnitude_limits(bound)
        return MagnitudeBoundsConstraint(
            self.frequencies * _nyquist(self.fs), lower=lower, upper=upper, fs=self.fs
        )

    def _magnitude_limits(self, bound: float) -> tuple[np.ndarray, np.ndarray]:
        if not np.isfinite(bound) or bound < 0:
            raise ValueError("bound must be finite and nonnegative")
        deviation = bound / self.weights
        lower = np.maximum(0, self.desired_values - deviation)
        return lower, self.desired_values + deviation


class PowerLeastSquaresObjective(_MagnitudeTarget, Objective):  # numpydoc ignore=PR02
    r"""
    Minimize sampled weighted squared power-response error.

    Parameters
    ----------
    frequencies : 1D :obj:`~numpy.typing.ArrayLike`
        Finite frequencies in the units of ``fs``; normalized range :math:`\left[-1,1\right]`.
    desired_values : :obj:`~numpy.typing.ArrayLike` or :class:`~collections.abc.Callable`
        Finite nonnegative target powers broadcasting to the grid. A callable
        receives the frequency array. Supply power, not amplitude.
    weights : :obj:`~numpy.typing.ArrayLike` or :class:`~collections.abc.Callable`, default: 1
        Finite strictly positive energy weights broadcasting to the grid,
        or a callable receiving the frequency array.
    fs : :class:`float`, optional
        Local sample rate. Frequency inputs are in Hz when supplied and normalized
        to local Nyquist otherwise. See :doc:`/frequency-units`.

    Notes
    -----
    Minimizes :math:`\sum_i W_i\left(\left|\frac{H\left(f_i\right)}{g}\right|^2-P_i\right)^2`; weights enter once.
    This is distinct from magnitude least squares. Requires a magnitude phase
    mode and a standalone objective. See :ref:`ref-wu1998`, equation (1.6).
    """

    def to_constraint(self, bound: float) -> "PowerLeastSquaresConstraint":
        """
        Limit the same weighted sum of squared power errors.

        Parameters
        ----------
        bound : :class:`float`
            Finite nonnegative bound on the sum, not a per-sample tolerance.
        """
        from fird.constraint import PowerLeastSquaresConstraint  # noqa: PLC0415

        return PowerLeastSquaresConstraint._from_objective(
            self, bound, memo=self._callable_memo()
        )

    def plot(
        self,
        ax: "Axes | None" = None,
        *,
        fs: _PlotRate = _UNSET,
        plot_db: bool = False,
        **kwargs: object,
    ) -> None:
        r"""
        Plot desired power at the design frequencies.

        Parameters
        ----------
        ax : :class:`~matplotlib.axes.Axes`, optional
            Destination axes. Defaults to the current axes.
        fs : :class:`float`, optional
            Omit to use the specification rate; pass None for local Nyquist units
            or a positive sample rate for a physical frequency axis.
        plot_db : :class:`bool`, default: False
            Display decibels instead of linear units.
        **kwargs : :class:`dict`
            Additional `Matplotlib line properties
            <https://matplotlib.org/stable/api/_as_gen/matplotlib.lines.Line2D.html>`_.
        """
        ax = _plot_axes(ax)
        nyquist = _plot_nyquist(ax, fs, self.fs)
        values = self.desired_values
        if plot_db:
            with np.errstate(divide="ignore"):
                values = 10 * np.log10(values)
        kwargs.setdefault("label", "Desired power")
        self._plot_curve(ax, values, nyquist, kwargs)

    def expression(
        self, problem: pyo.ConcreteModel, coefficients: pyo.Var, **kwargs: object
    ) -> NumericValue:
        """
        Build the quadratic power-error expression in autocorrelation variables.

        Parameters
        ----------
        problem : :class:`~pyomo.core.base.PyomoModel.ConcreteModel`
            Magnitude model with normalized autocorrelation variables.
        coefficients : :class:`~pyomo.core.base.var.Var`
            Autocorrelation variables.
        **kwargs : :class:`object`
            Additional designer context.
        """
        return pyo.quicksum(
            float(weight) * (power - float(target)) ** 2
            for power, target, weight in zip(
                _power_rows(problem, self.frequencies),
                self.desired_values,
                self.weights,
                strict=True,
            )
        )


class PiecewiseLinearMagnitudeMinimaxObjective(MagnitudeMinimaxObjective):
    r"""
    Specify magnitude minimax targets by linearly interpolated band endpoints.

    Parameters
    ----------
    bounds : :class:`~collections.abc.Sequence` of :class:`float`
        Ordered nonoverlapping band endpoint pairs; normalized range :math:`\left[-1,1\right]`. Gaps are unspecified.
    desired_values : :obj:`~numpy.typing.ArrayLike`
        Nonnegative magnitudes at each endpoint, or a scalar for all endpoints.
    weights : :obj:`~numpy.typing.ArrayLike`, optional
        Strictly positive constant weight per band; defaults to one.
    points : :class:`int` or :class:`~collections.abc.Sequence` of :class:`int`, optional
        Samples per band including endpoints; defaults to 100. At least two
        per band. Both copies of shared endpoints are retained.
    fs : :class:`float`, optional
        Local sample rate. Frequency inputs are in Hz when supplied and normalized
        to local Nyquist otherwise. See :doc:`/frequency-units`.
    """

    def __init__(
        self,
        bounds: Sequence[float],
        desired_values: npt.ArrayLike,
        weights: npt.ArrayLike | None = None,
        points: Sequence[int] | int | None = None,
        *,
        fs: float | None = None,
    ) -> None:
        bounds = _real_array(bounds, "bounds") / _nyquist(fs)
        frequencies, targets, band_weights, self._plot_counts = (
            _piecewise_magnitude_samples(bounds, desired_values, weights, points)
        )
        super().__init__(frequencies, targets, band_weights)
        self._fs = fs

    def to_constraint(self, bound: float) -> "PiecewiseLinearMagnitudeBoundsConstraint":
        """
        Bound the magnitude error separately in each sampled band.

        Parameters
        ----------
        bound : :class:`float`
            Finite nonnegative bound in weighted amplitude-error units.
        """
        from fird.constraint import PiecewiseLinearMagnitudeBoundsConstraint  # noqa: PLC0415

        lower, upper = self._magnitude_limits(bound)
        return PiecewiseLinearMagnitudeBoundsConstraint._from_samples(
            self.frequencies, lower, upper, self._plot_counts, self.fs
        )


class PiecewiseLinearPowerLeastSquaresObjective(PowerLeastSquaresObjective):
    r"""
    Specify power least-squares targets by linear interpolation within bands.

    Parameters
    ----------
    bounds : :class:`~collections.abc.Sequence` of :class:`float`
        Ordered nonoverlapping band endpoint pairs; normalized range :math:`\left[-1,1\right]`. Gaps are unspecified.
    desired_values : :obj:`~numpy.typing.ArrayLike`
        Nonnegative powers at each endpoint, or a scalar for all endpoints.
        Interpolation is in power, not amplitude.
    weights : :obj:`~numpy.typing.ArrayLike`, optional
        Strictly positive energy weight per band; defaults to one.
    points : :class:`int` or :class:`~collections.abc.Sequence` of :class:`int`, optional
        Samples per band including endpoints; defaults to 100. At least two
        per band. Both copies of shared endpoints are retained.
    fs : :class:`float`, optional
        Local sample rate. Frequency inputs are in Hz when supplied and normalized
        to local Nyquist otherwise. See :doc:`/frequency-units`.
    """

    def __init__(
        self,
        bounds: Sequence[float],
        desired_values: npt.ArrayLike,
        weights: npt.ArrayLike | None = None,
        points: Sequence[int] | int | None = None,
        *,
        fs: float | None = None,
    ) -> None:
        bounds = _real_array(bounds, "bounds") / _nyquist(fs)
        frequencies, targets, band_weights, self._plot_counts = (
            _piecewise_magnitude_samples(bounds, desired_values, weights, points)
        )
        super().__init__(frequencies, targets, band_weights)
        self._fs = fs

    def to_constraint(
        self, bound: float
    ) -> "PiecewiseLinearPowerLeastSquaresConstraint":
        """
        Limit the weighted squared power error across all sampled bands.

        Parameters
        ----------
        bound : :class:`float`
            Finite nonnegative bound on the sum over all samples.
        """
        from fird.constraint import PiecewiseLinearPowerLeastSquaresConstraint  # noqa: PLC0415

        return PiecewiseLinearPowerLeastSquaresConstraint._from_objective(self, bound)


class ResponseLeastSquaresObjective(  # numpydoc ignore=PR02
    _FIRResponseSpecification, Objective
):
    r"""
    Minimize sampled weighted squared complex FIR response error.

    Parameters
    ----------
    frequencies : 1D :obj:`~numpy.typing.ArrayLike`
        Sample frequencies in the units of ``fs``; normalized range :math:`\left[-1,1\right]`.
    desired_values : :obj:`~numpy.typing.ArrayLike` or :class:`~collections.abc.Callable`
        Complex target broadcasting to the frequency grid, or a callable
        receiving that grid. Targets describe the full response, including phase.
    weights : :obj:`~numpy.typing.ArrayLike`, default: 1
        Strictly positive energy weights broadcasting to the frequency grid.
    fs : :class:`float`, optional
        Local sample rate. Frequency inputs are in Hz when supplied and normalized
        to local Nyquist otherwise. See :doc:`/frequency-units`.

    Notes
    -----
    Minimizes :math:`\sum_i W_i\left|\frac{H\left(f_i\right)}{g}-D_i\right|^2`. Weights enter once. This is a
    sampled sum, not an analytic integral. Supports real or complex continuous
    or fixed-point FIR coefficients, symmetry, period, and a known cascade response.
    """

    def expression(
        self, problem: pyo.ConcreteModel, coefficients: pyo.Var, **kwargs: object
    ) -> NumericValue:
        r"""
        Build this objective cost and its auxiliary model components.

        Parameters
        ----------
        problem : :class:`~pyomo.core.base.PyomoModel.ConcreteModel`
            Model with a ``constraints`` ConstraintList. Auxiliary variables,
            expressions, and constraints are added here as needed.
        coefficients : :class:`~pyomo.core.base.var.Var`
            Coefficient variables.
        **kwargs : :class:`object`
            Additional designer context, following :meth:`Objective.expression`.

        Returns
        -------
        :class:`~pyomo.core.expr.numeric_expr.NumericValue` or :class:`float`
            Scalar cost, in the units described by :class:`ResponseLeastSquaresObjective`.
        """
        return pyo.quicksum(
            float(weight) * (real**2 + imag**2)
            for real, imag, weight in self._errors(problem)
        )

    def to_constraint(self, bound: float) -> "Constraint":
        """
        Bound the sampled squared-error sum in squared-error units.

        Parameters
        ----------
        bound : :class:`float`
            Finite nonnegative bound on the weighted squared-error sum.
        """
        from fird.constraint import ResponseLeastSquaresConstraint  # noqa: PLC0415 -- avoids an import cycle

        # Caller-owned target functions need not be copyable.
        target = self.desired_values
        memo = {id(target): target} if callable(target) else None
        return ResponseLeastSquaresConstraint._from_objective(self, bound, memo=memo)


class ResponseMinimaxObjective(_FIRPeakErrorSpecification, Objective):
    r"""
    Minimize the peak weighted complex FIR response error on a sampled grid.

    Parameters
    ----------
    frequencies : 1D :obj:`~numpy.typing.ArrayLike`
        Sample frequencies in the units of ``fs``; normalized range :math:`\left[-1,1\right]`.
    desired_values : :obj:`~numpy.typing.ArrayLike` or :class:`~collections.abc.Callable`
        Complex full-response target broadcasting to the grid, or a callable
        receiving the frequency grid.
    weights : :obj:`~numpy.typing.ArrayLike`, default: 1
        Strictly positive amplitude-error weights broadcasting to the grid.
    method : {"quadratic", "linear"}, default: "quadratic"
        Exact circular error bounds, or a conservative inscribed polygon.
    projection_count : :class:`int`, default: 16
        Number of polygon sides, at least four.
    fs : :class:`float`, optional
        Local sample rate. Frequency inputs are in Hz when supplied and normalized
        to local Nyquist otherwise. See :doc:`/frequency-units`.

    Notes
    -----
    The quadratic formulation minimizes a squared peak-error variable using
    convex quadratic constraints. Standalone ``objective_value`` reports its
    square root in amplitude units. Within compound or minimax combinations,
    the expression contributes squared peak error. The linear method uses
    amplitude units throughout. All guarantees apply only at the supplied grid.
    """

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
        super().__init__(
            frequencies,
            desired_values,
            weights,
            method=method,
            projection_count=projection_count,
            fs=fs,
        )

    def _reported_value(self, value: float) -> float:
        if self.method == "quadratic":
            return float(np.sqrt(max(0, value)))
        return value

    def expression(
        self, problem: pyo.ConcreteModel, coefficients: pyo.Var, **kwargs: object
    ) -> NumericValue:
        r"""
        Build this objective cost and its auxiliary model components.

        Parameters
        ----------
        problem : :class:`~pyomo.core.base.PyomoModel.ConcreteModel`
            Model with a ``constraints`` ConstraintList. Auxiliary variables,
            expressions, and constraints are added here as needed.
        coefficients : :class:`~pyomo.core.base.var.Var`
            Coefficient variables.
        **kwargs : :class:`object`
            Additional designer context, following :meth:`Objective.expression`.

        Returns
        -------
        :class:`~pyomo.core.expr.numeric_expr.NumericValue` or :class:`float`
            Scalar cost, in the units described by :class:`ResponseMinimaxObjective`.
        """
        error = _error_epigraph(problem, "response_error", pyo.NonNegativeReals)
        self._add_peak_bounds(
            problem,
            [error] * len(self.frequencies),
            squared_bound=self.method == "quadratic",
        )
        return error

    def to_constraint(self, bound: float) -> "Constraint":
        """
        Bound weighted peak amplitude error by a nonnegative value.

        Parameters
        ----------
        bound : :class:`float`
            Finite nonnegative bound on weighted peak amplitude error.
        """
        from fird.constraint import ResponseErrorConstraint  # noqa: PLC0415 -- avoids an import cycle

        return ResponseErrorConstraint(
            self.frequencies * _nyquist(self.fs),
            self.desired_values,
            bound,
            self.weights,
            method=self.method,
            projection_count=self.projection_count,
            fs=self.fs,
        )


class FractionalDelayObjective(_DelayTarget, ResponseMinimaxObjective):
    r"""
    Minimize sampled peak error to a causal fractional-delay response.

    The objective samples the ideal complex response on a uniform frequency
    grid and minimizes the maximum weighted circular error.

    Parameters
    ----------
    frequency_range : 1D :obj:`~numpy.typing.ArrayLike`
        Increasing frequency endpoints in the units of ``fs``; normalized range
        :math:`\left[-1,1\right]`.
    delay : :class:`float`
        Total causal delay in samples. This may be non-integer.
    points : :class:`int`, default: 100
        Number of uniformly spaced samples, including both endpoints.
    weights : :obj:`~numpy.typing.ArrayLike`, default: 1
        Positive amplitude-error weights, broadcast to the sample grid.
    method : {"quadratic", "linear"}, default: "quadratic"
        Exact circular error constraints, or a conservative inscribed polygon.
    projection_count : :class:`int`, default: 16
        Number of polygon sides when ``method="linear"``.
    fs : :class:`float`, optional
        Local sample rate. Frequency inputs are in Hz when supplied and normalized
        to local Nyquist otherwise. See :doc:`/frequency-units`.

    See Also
    --------
    :class:`~fird.constraint.FractionalDelayConstraint`
        Bound the same sampled response error.

    Notes
    -----
    The target is :math:`D(f)=\exp\left[-j\pi f\tau\right]`. For an order
    :math:`N` centered FIR with fractional offset :math:`\mu`, pass
    ``delay=N / 2 + mu``. The specification is sampled; check a separate
    dense grid for peaks between samples.

    Examples
    --------
    ``FractionalDelayObjective((-0.9, 0.9), 10.25, points=181)``
    """

    def __init__(
        self,
        frequency_range: npt.ArrayLike,
        delay: float,
        *,
        points: int = 100,
        weights: npt.ArrayLike = 1,
        method: Literal["quadratic", "linear"] = "quadratic",
        projection_count: int = 16,
        fs: float | None = None,
    ) -> None:
        frequencies, desired = _fractional_delay_samples(
            frequency_range, delay, points, fs=fs
        )
        super().__init__(
            frequencies,
            desired,
            weights,
            method=method,
            projection_count=projection_count,
        )
        self.frequency_range = frequencies[[0, -1]].copy()
        self.delay = float(delay)
        self.points = int(points)
        self._fs = fs

    def to_constraint(self, bound: float) -> "Constraint":
        """
        Convert to a matching :class:`~fird.constraint.FractionalDelayConstraint`.

        Parameters
        ----------
        bound : :class:`float`
            Finite nonnegative limit on weighted complex-error magnitude
            at each design frequency, in amplitude units.
        """
        from fird.constraint import FractionalDelayConstraint  # noqa: PLC0415

        return FractionalDelayConstraint(
            self.frequency_range * _nyquist(self.fs),
            self.delay,
            bound,
            points=self.points,
            weights=self.weights.copy(),
            method=self.method,
            projection_count=self.projection_count,
            fs=self.fs,
        )


class DifferentiatorObjective(_DerivativeTarget, ResponseMinimaxObjective):
    r"""
    Minimize sampled peak error to a delayed differentiator response.

    The objective samples the ideal complex response on a uniform frequency
    grid and minimizes the maximum weighted circular error.

    Parameters
    ----------
    frequency_range : 1D :obj:`~numpy.typing.ArrayLike`
        Increasing frequency endpoints in the units of ``fs``; normalized range
        :math:`\left[-1,1\right]`.
    delay : :class:`float`
        Total causal delay in samples. This may be non-integer.
    order : :class:`float`, default: 1
        Nonnegative derivative order. Zero gives a pure delay.
    points : :class:`int`, default: 100
        Number of uniformly spaced samples, including both endpoints.
    weights : :obj:`~numpy.typing.ArrayLike`, default: 1
        Positive amplitude-error weights, broadcast to the sample grid.
    method : {"quadratic", "linear"}, default: "quadratic"
        Exact circular error constraints, or a conservative inscribed polygon.
    projection_count : :class:`int`, default: 16
        Number of polygon sides when ``method="linear"``.
    fs : :class:`float`, optional
        Local sample rate. Frequency inputs are in Hz when supplied and normalized
        to local Nyquist otherwise. See :doc:`/frequency-units`.

    See Also
    --------
    :class:`~fird.constraint.DifferentiatorConstraint`
        Bound the same sampled response error.

    Notes
    -----
    The target is :math:`D(f)=\left(j\pi f\right)^\alpha
    \exp\left(-j\pi f\tau\right)`, using the principal complex power.
    For a centered FIR, set the delay to half the filter order.
    Fractional orders generally require independent taps.
    """

    def __init__(
        self,
        frequency_range: npt.ArrayLike,
        delay: float,
        *,
        order: float = 1,
        points: int = 100,
        weights: npt.ArrayLike = 1,
        method: Literal["quadratic", "linear"] = "quadratic",
        projection_count: int = 16,
        fs: float | None = None,
    ) -> None:
        frequencies, desired = _differentiator_samples(
            frequency_range, delay, points, order, fs=fs
        )
        super().__init__(
            frequencies,
            desired,
            weights,
            method=method,
            projection_count=projection_count,
        )
        self.frequency_range = frequencies[[0, -1]].copy()
        self.order = float(order)
        self.delay = float(delay)
        self.points = int(points)
        self._fs = fs

    def to_constraint(self, bound: float) -> "Constraint":
        """
        Convert to a matching :class:`~fird.constraint.DifferentiatorConstraint`.

        Parameters
        ----------
        bound : :class:`float`
            Finite nonnegative limit on weighted complex-error magnitude
            at each design frequency, in amplitude units.
        """
        from fird.constraint import DifferentiatorConstraint  # noqa: PLC0415

        return DifferentiatorConstraint(
            self.frequency_range * _nyquist(self.fs),
            self.delay,
            bound,
            order=self.order,
            points=self.points,
            weights=self.weights.copy(),
            method=self.method,
            projection_count=self.projection_count,
            fs=self.fs,
        )


class ChromaticDispersionObjective(Objective):
    r"""
    Minimize analytic least-squares chromatic-dispersion compensation error.

    Parameters
    ----------
    dispersion : :class:`float`
        Signed dimensionless parameter :math:`K`. The compensator target is
        :math:`D\left(f\right)=\exp\left[jK\left(\pi f\right)^2-j\tau\pi f\right]`. In SI units,
        :math:`K=\frac{D_\mathrm{fiber}\lambda^2 z}{4\pi cT^2}`, where
        :math:`D_\mathrm{fiber}` is dispersion, :math:`\lambda` is wavelength,
        :math:`z` is distance, :math:`c` is the speed of light, and :math:`T`
        is the sampling period.
    bounds : :obj:`~numpy.typing.ArrayLike`, optional
        Lower and upper integration frequencies in the units of ``fs``. Defaults to the full Nyquist interval.
    delay : :class:`float`, optional
        Causal target delay in samples. Defaults to half the designed filter's
        physical order, including period. The dispersion phase is added to
        this linear phase; the target need not have constant group delay.
    regularization : :class:`float`, default: 0
        Nonnegative coefficient-energy penalty on the normalized full tap
        vector. Adds :math:`\epsilon I` to the Gram matrix, as in equation (17) of
        Eghbali et al. Useful for ill-conditioned band-limited designs.
    fs : :class:`float`, optional
        Local sample rate. Frequency inputs are in Hz when supplied and normalized
        to local Nyquist otherwise. See :doc:`/frequency-units`.

    Notes
    -----
    Implements equations (6), (10), and (12)-(13) of
    :ref:`Eghbali et al. <ref-chromatic-dispersion2014>`, with a causal target delay. Minimizes
    :math:`\frac12\int_l^u \left|\frac{H\left(f\right)}{g}-D\left(f\right)\right|^2\,\mathrm{d}f`
    plus :math:`\epsilon\sum_n\left|\frac{h_n}{g}\right|^2`.
    The constant target energy is retained. The Gram matrix and chirp cross
    terms are integrated analytically using complex error functions, without
    frequency sampling or numerical quadrature. No matrix inverse is used.
    Supports real or complex taps, symmetry, gain, and period. Known cascade
    filters and adaptive gain are currently unsupported.
    With even or odd tap symmetry, the full-tap quadratic is projected onto
    independent tap pairs before factorization. The reduced Gram is real,
    separating real and imaginary component quadratic terms. A symmetric
    integration band and centered target delay permit even complex tap symmetry
    in continuous convex designs when all other specifications preserve reversal;
    see :ref:`fir-complex-symmetry` for qualifications, including fixed-point grids.
    Conjugate tap symmetry requires zero dispersion and a centered target delay;
    incompatible combinations raise ValueError, including through constraints
    and compound objectives.
    """

    _supports_complex_response = True

    def target_response(
        self, frequencies: npt.ArrayLike, *, physical_order: int | None = None
    ) -> np.ndarray:
        """
        Evaluate the ideal unit-magnitude dispersion response.

        Parameters
        ----------
        frequencies : 1D :obj:`~numpy.typing.ArrayLike`
            Frequencies normalized to Nyquist.
        physical_order : :class:`int`, optional
            Physical filter order when the delay is implicit.

        Returns
        -------
        :class:`numpy.ndarray`
            Desired response in the supplied frequency order.
        """
        delay = self.delay
        if delay is None:
            if physical_order is None or physical_order < 0:
                raise ValueError(
                    "a nonnegative physical_order is required for implicit delay"
                )
            delay = physical_order / 2
        omega = np.pi * _frequency_grid(frequencies)
        return np.exp(1j * (self.dispersion * omega**2 - delay * omega))

    def __init__(
        self,
        dispersion: float,
        bounds: npt.ArrayLike | None = None,
        *,
        delay: float | None = None,
        regularization: float = 0,
        fs: float | None = None,
    ) -> None:
        nyquist = _nyquist(fs)
        self._fs = fs
        if not np.isfinite(dispersion):
            raise ValueError("dispersion must be finite")
        endpoints = (
            np.array([-1.0, 1.0])
            if bounds is None
            else _real_array(bounds, "bounds") / nyquist
        )
        if (
            endpoints.shape != (2,)
            or not np.all(np.isfinite(endpoints))
            or np.any(np.abs(endpoints) > 1)
            or endpoints[0] >= endpoints[1]
        ):
            raise ValueError("bounds must be an increasing finite pair in [-1, 1]")
        if delay is not None and not np.isfinite(delay):
            raise ValueError("delay must be finite")
        if not np.isfinite(regularization) or regularization < 0:
            raise ValueError("regularization must be finite and nonnegative")
        self.dispersion = float(dispersion)
        self.bounds = endpoints.copy()
        self.delay = None if delay is None else float(delay)
        self.regularization = float(regularization)

    def plot(
        self,
        ax: "Axes | None" = None,
        *,
        fs: _PlotRate = _UNSET,
        physical_order: int | None = None,
        **kwargs: object,
    ) -> None:
        r"""
        Plot the analytic target phase in radians over the integration band.

        Parameters
        ----------
        ax : :class:`~matplotlib.axes.Axes`, optional
            Destination axes. Defaults to the current axes.
        fs : :class:`float`, optional
            Omit to use the specification rate; pass None for local Nyquist units
            or a positive sample rate for a physical frequency axis.
        physical_order : :class:`int`, optional
            Filter order including period expansion. Required when the target delay is implicit.
        **kwargs : :class:`dict`
            Additional `Matplotlib line properties
            <https://matplotlib.org/stable/api/_as_gen/matplotlib.lines.Line2D.html>`_.
        """
        ax = _plot_axes(ax)
        nyquist = _plot_nyquist(ax, fs, self.fs)
        delay = self.delay
        if delay is None:
            if physical_order is None or physical_order < 0:
                raise ValueError(
                    "a nonnegative physical_order is required for implicit delay"
                )
            delay = physical_order / 2
        frequencies = np.linspace(*self.bounds, 501)
        omega = np.pi * frequencies
        ax.plot(
            frequencies * nyquist,
            self.dispersion * omega**2 - delay * omega,
            **kwargs,
        )

    def _quadratic_terms(self, positions: np.ndarray) -> tuple:
        lower, upper = self.bounds * np.pi
        width, midpoint = upper - lower, (upper + lower) / 2
        differences = positions[:, None] - positions[None, :]
        gram = (
            width
            / (2 * np.pi)
            * np.exp(1j * differences * midpoint)
            * np.sinc(differences * width / (2 * np.pi))
        )
        gram += self.regularization * np.eye(len(positions))
        delay = positions[-1] / 2 if self.delay is None else self.delay
        cross = _chirp_integral(self.dispersion, positions - delay, lower, upper)
        return gram, cross, width / (2 * np.pi)

    def expression(
        self, problem: pyo.ConcreteModel, coefficients: pyo.Var, **kwargs: object
    ) -> NumericValue:
        r"""
        Build this objective cost and its auxiliary model components.

        Parameters
        ----------
        problem : :class:`~pyomo.core.base.PyomoModel.ConcreteModel`
            Model with a ``constraints`` ConstraintList. Auxiliary variables,
            expressions, and constraints are added here as needed.
        coefficients : :class:`~pyomo.core.base.var.Var`
            Coefficient variables.
        **kwargs : :class:`object`
            Additional designer context, following :meth:`Objective.expression`.

        Returns
        -------
        :class:`~pyomo.core.expr.numeric_expr.NumericValue` or :class:`float`
            Scalar cost, in the units described by :class:`ChromaticDispersionObjective`.
        """
        if not hasattr(problem, "_fir_response"):
            raise ValueError("ChromaticDispersionObjective requires FIRDesigner")
        components, period, cascade, gain = problem._fir_response
        if cascade is not None:
            raise ValueError(
                "ChromaticDispersionObjective does not support cascade_filter"
            )
        if hasattr(problem, "GainScale"):
            raise ValueError("ChromaticDispersionObjective requires fixed gain")
        if getattr(problem, "_fir_symmetry", None) is Symmetry.CONJUGATE and (
            self.dispersion != 0
            or (
                self.delay is not None
                and self.delay != (len(components) - 1) * period / 2
            )
        ):
            raise ValueError(
                "ChromaticDispersionObjective with conjugate tap symmetry requires "
                "zero dispersion and a centered target delay: conjugate symmetry "
                "forces a real centered response"
            )
        gram, cross, constant = self._quadratic_terms(
            np.arange(len(components)) * period
        )
        if hasattr(problem, "_fir_response_reduction"):
            components, indices, signs = problem._fir_response_reduction
            expansion = np.zeros((len(indices), len(components)))
            expansion[np.arange(len(indices)), indices] = signs
            # Fold the full-tap quadratic onto the independent symmetry pairs.
            # Their centered bases are all cosines (even) or -j*sines (odd),
            # so the reduced Gram is real, including on asymmetric bands.
            gram = (expansion.T @ gram @ expansion).real
            cross = expansion.T @ cross
        real = [a / gain for a, _ in components]
        imag = [b / gain for _, b in components]
        # A sum-of-squares representation makes convexity explicit to solvers
        # that cannot recognize a dense PSD quadratic form directly.
        eigenvalues, eigenvectors = np.linalg.eigh(gram)
        factor = np.sqrt(np.maximum(eigenvalues, 0))[:, None] * eigenvectors.conj().T
        # Keep the factorization visible across solver expression expansion:
        # a diagonal sum of squares plus linear equalities is convex without
        # requiring an eigenvalue test in the solver's nonlinear handler.
        transformed_real = pyo.Var(range(len(factor)), domain=pyo.Reals)
        transformed_imag = pyo.Var(range(len(factor)), domain=pyo.Reals)
        problem.add_component(
            unique_component_name(problem, "dispersion_real"), transformed_real
        )
        problem.add_component(
            unique_component_name(problem, "dispersion_imag"), transformed_imag
        )
        for i, row in enumerate(factor):
            real_term = pyo.quicksum(
                float(z.real) * a
                for z, a, b in zip(row, real, imag, strict=True)
                if z.real != 0
            ) - pyo.quicksum(
                float(z.imag) * b
                for z, a, b in zip(row, real, imag, strict=True)
                if z.imag != 0
            )
            imag_term = pyo.quicksum(
                float(z.imag) * a
                for z, a, b in zip(row, real, imag, strict=True)
                if z.imag != 0
            ) + pyo.quicksum(
                float(z.real) * b
                for z, a, b in zip(row, real, imag, strict=True)
                if z.real != 0
            )
            problem.constraints.add(transformed_real[i] == real_term)
            problem.constraints.add(transformed_imag[i] == imag_term)
        return (
            pyo.quicksum(
                transformed_real[i] ** 2 + transformed_imag[i] ** 2
                for i in range(len(factor))
            )
            - 2
            * pyo.quicksum(
                float(d.real) * a + float(d.imag) * b
                for d, a, b in zip(cross, real, imag, strict=True)
            )
            + float(constant)
        )

    def to_constraint(self, bound: float) -> "Constraint":
        """
        Bound the same analytic squared error, including regularization.

        Parameters
        ----------
        bound : :class:`float`
            Finite nonnegative bound in integrated squared-error units.
        """
        from fird.constraint import ChromaticDispersionConstraint  # noqa: PLC0415 -- avoids an import cycle

        return ChromaticDispersionConstraint._from_objective(self, bound)


class LinearObjective(_SampledAmplitudeTarget, Objective):
    r"""
    Minimize sampled weighted peak signed-amplitude error.

    A linear objective is based on constraints of the form

    .. math::

        \begin{array}{ll}
        \mathrm{minimize} &  \delta \\
        \mathrm{subject\ to} & W\left(f\right)\left|H_R\left(f\right) - D\left(f\right)\right|  \leq \delta
        \end{array}

    where :math:`H_R\left(f\right)` is the gain-normalized signed zero-phase amplitude.
    For antisymmetric filters, the real amplitude is defined by removing both
    the linear phase and the factor :math:`-j` from the frequency response.

    Frequencies are normalized to Nyquist; angular frequency is :math:`\omega=\pi f`.

    The values are represented as arrays with *frequencies* :math:`= f`,
    *desired_values* :math:`= D\left(f\right)`, and *weights* :math:`= W\left(f\right)`.

    Parameters
    ----------
    frequencies : 1D :obj:`~numpy.typing.ArrayLike`
        Array of frequencies to form constraints for.
    desired_values : 1D :obj:`~numpy.typing.ArrayLike`
        Array of desired values at *frequencies*.
    weights : 1D :obj:`~numpy.typing.ArrayLike`
        Array of weights at *frequencies*.
    fs : :class:`float`, optional
        Local sample rate. Frequency inputs are in Hz when supplied and normalized
        to local Nyquist otherwise. See :doc:`/frequency-units`.

    See Also
    --------
    fird.objective.PiecewiseLinearObjective
    fird.objective.FunctionLinearObjective
    """

    __slots__ = ("_desired_value_points", "_frequencies", "_weight_points")

    def _error_weights(
        self, grid: np.ndarray, delays: np.ndarray | None
    ) -> npt.ArrayLike:
        return _sampled_weights(grid, self._frequencies, self._weight_points)

    def __init__(
        self,
        frequencies: npt.ArrayLike,
        desired_values: npt.ArrayLike,
        weights: npt.ArrayLike,
        *,
        fs: float | None = None,
    ) -> None:
        self._fs = fs
        grid = _frequency_grid(frequencies, fs)
        if not grid.size:
            raise ValueError("frequencies must be nonempty")
        targets = _real_array(desired_values, "desired_values")
        weights = _real_array(weights, "weights")
        if targets.shape != grid.shape or weights.shape != grid.shape:
            raise ValueError(
                "desired_values and weights must have the same shape as frequencies"
            )
        if not np.all(np.isfinite(targets)):
            raise ValueError("desired_values must be finite")
        if not np.all(np.isfinite(weights)) or np.any(weights < 0):
            raise ValueError("weights must be finite and nonnegative")
        self._frequencies = grid.copy()
        self._desired_value_points = targets.copy()
        self._weight_points = weights.copy()

    def expression(
        self,
        problem: pyo.ConcreteModel,
        coefficients: pyo.Var,
        *,
        odd_order: bool = True,
        fractional_bits: int | None = None,
        symmetry: _FIRSymmetry = Symmetry.EVEN,
        cascade_filter: npt.ArrayLike | None = None,
        period: int = 1,
        gain: float = 1,
        Linf_coefficients: pyo.Var | None = None,
        L1_coefficients: pyo.Var | None = None,
    ) -> NumericValue:
        delta = _error_epigraph(problem, "delta", pyo.NonNegativeReals)
        active = self._weight_points != 0
        rows = self._response_rows(
            coefficients,
            odd_order=odd_order,
            symmetry=symmetry,
            period=period,
            gain=gain,
            fractional_bits=fractional_bits,
            cascade_filter=cascade_filter,
            selection=active,
        )
        for response, desired, weight in zip(
            rows,
            self._desired_value_points[active],
            self._weight_points[active],
            strict=True,
        ):
            problem.constraints.add(weight * (response - desired) <= delta)
            problem.constraints.add(weight * (desired - response) <= delta)
        return delta

    def to_constraint(self, bound: float) -> "LinearConstraint":
        """
        Convert objective to the corresponding constraint.

        Parameters
        ----------
        bound : :class:`float`
            The bound that the constraint should have.
            This is the maximum allowed weighted approximation error,
            where *bound* corresponds to error obtained with weight 1.

        Returns
        -------
        :class:`~fird.constraint.Constraint`

        Raises
        ------
        ValueError
            Weights must be finite and positive and the bound finite and nonnegative.
        """
        from fird.constraint import LinearConstraint  # noqa: PLC0415

        self._check_constraint_bound(bound)
        converted = LinearConstraint(
            self._frequencies, self._desired_value_points, bound / self._weight_points
        )
        self._copy_response_to(converted)
        return converted

    def _check_constraint_bound(self, bound: float) -> None:
        if not np.all(np.isfinite(self._weight_points)) or np.any(
            self._weight_points <= 0
        ):
            raise ValueError(
                "Conversion to a constraint requires finite, positive weights"
            )
        if not np.isfinite(bound) or bound < 0:
            raise ValueError("bound must be finite and nonnegative")

    def _plot_targets(self, band: slice) -> np.ndarray:
        return self._desired_value_points[band]

    def plot(
        self,
        ax: "Axes | None" = None,
        *,
        fs: _PlotRate = _UNSET,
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
        ax : :class:`~matplotlib.axes.Axes`, optional
            Destination axes. Defaults to the current axes.
        fs : :class:`float`, optional
            Omit to use the specification rate; pass None for local Nyquist units
            or a positive sample rate for a physical frequency axis.
        zero_phase : :class:`bool`, default: False
            If plotting the zero-phase magnitude response, i.e., the magnitude can take on negative values, set this to True.
        desired_line : :class:`str` or :obj:`None`, default: 'g'
            Matplotlib line definition string for the desired values. Set to None to not plot desired line.
        plot_db : :class:`bool`, default: False
            If True, plot :math:`20\log_{10}\left|D\left(f\right)\right|` for desired amplitude :math:`D\left(f\right)`.
        plot_range : :class:`bool`, default: False
            Mark where the objective is active.
        **kwargs : :class:`dict`
            Additional keyword arguments passed to Matplotlib :meth:`~matplotlib.axes.Axes.plot`.
        """
        ax = _plot_axes(ax)
        nyquist = _plot_nyquist(ax, fs, self.fs)
        active_samples = set()
        for band in self._band_slices():
            frequencies = self._frequencies[band] * nyquist
            if desired_line is not None:
                ax.plot(
                    frequencies,
                    _plot_mag(self._plot_targets(band), zero_phase, plot_db),
                    desired_line,
                    **kwargs,
                )
            if plot_range:
                active = self._weight_points[band] != 0
                if self._points is not None and np.all(active):
                    ax.axvspan(frequencies[0], frequencies[-1], color="k", alpha=0.1)
                else:
                    active_samples.update(frequencies[active])
        for frequency in sorted(active_samples):
            ax.axvline(frequency, color="k", alpha=0.1)


def _exponential_moments(
    rates: npt.NDArray[np.float64], lower: float, upper: float
) -> npt.NDArray[np.complex128]:
    r"""
    Integrate the first three centered monomial moments of a complex exponential.

    Integrate :math:`t^n e^{j r f}` over frequency for :math:`n=0,1,2`, where
    :math:`f=\frac{l+u}{2}+\frac{\left(u-l\right)t}{2}` and :math:`t\in\left[-1,1\right]`.

    Parameters
    ----------
    rates : :class:`~numpy.ndarray` of :class:`float`
        One-dimensional array of exponential rates in radians per unit frequency.
    lower : :class:`float`
        Lower frequency endpoint of the integration band.
    upper : :class:`float`
        Upper frequency endpoint of the integration band.

    Returns
    -------
    :class:`~numpy.ndarray` of :class:`complex`
        Array with shape ``(3, len(rates))`` containing the integrals with
        respect to frequency, one row per monomial degree.
    """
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


class PiecewiseQuadraticObjective(_BandTarget, Objective):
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
    bounds : :class:`~collections.abc.Sequence` of :class:`float`
        Ordered band endpoints; normalized range :math:`\left[0,1\right]`, e.g. ``[0, 0.3, 0.5, 1]``.
        Bands must have positive widths and may touch but must not overlap.
    desired_values : :class:`~collections.abc.Sequence` of :class:`float`
        One value per band for constant targets, or one value per endpoint
        for linear interpolation within each band.
    weights : :class:`~collections.abc.Sequence` of :class:`float`, optional
        Nonnegative weights, defaulting to one. Accepts one value per band
        or one value per endpoint. Weights multiply the squared error once.
    fs : :class:`float`, optional
        Local sample rate. Frequency inputs are in Hz when supplied and normalized
        to local Nyquist otherwise. See :doc:`/frequency-units`.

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

    def _error_weights(
        self, grid: np.ndarray, delays: np.ndarray | None
    ) -> npt.ArrayLike:
        return self._band_weights(grid)

    def __init__(
        self,
        bounds: Sequence[float],
        desired_values: Sequence[float],
        weights: Sequence[float] | None = None,
        *,
        fs: float | None = None,
    ) -> None:
        endpoints = _real_array(bounds, "bounds") / _nyquist(fs)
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
        self._fs = fs

    def _endpoint_values(
        self, values: Sequence[float], name: str
    ) -> npt.NDArray[np.float64]:
        array = _real_array(values, name)
        bands = len(self._bound_pairs)
        if array.ndim != 1 or array.size not in (bands, 2 * bands):
            raise ValueError(f"{name} must have one value per band or per endpoint")
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{name} must be finite")
        if array.size == bands:
            return np.repeat(array[:, None], 2, axis=1)
        return array.reshape(bands, 2).copy()

    def _target_integrals(
        self,
        rates: npt.NDArray[np.float64],
        lower: float,
        upper: float,
        desired: npt.NDArray[np.float64],
        weights: npt.NDArray[np.float64],
        *,
        moments: npt.NDArray[np.complex128],
    ) -> tuple[npt.NDArray[np.complex128], float]:
        r"""
        Integrate weighted target cross terms and energy over one band.

        Compute :math:`\int_l^u W\left(f\right)D\left(f\right)e^{j r f}\,\mathrm{d}f` and
        :math:`\int_l^u W\left(f\right)D\left(f\right)^2\,\mathrm{d}f` using linearly interpolated
        targets and weights.

        Parameters
        ----------
        rates : :class:`~numpy.ndarray` of :class:`float`
            One-dimensional array of exponential rates in radians per unit frequency.
        lower : :class:`float`
            Lower frequency endpoint of the integration band.
        upper : :class:`float`
            Upper frequency endpoint of the integration band.
        desired : :class:`~numpy.ndarray` of :class:`float`
            Desired amplitude values at the lower and upper band endpoints.
        weights : :class:`~numpy.ndarray` of :class:`float`
            Error weights at the lower and upper band endpoints.
        moments : :class:`~numpy.ndarray` of :class:`complex`
            Centered exponential moments returned by :func:`_exponential_moments`
            for these rates and band endpoints.

        Returns
        -------
        cross : :class:`~numpy.ndarray` of :class:`complex`
            Weighted target cross integral for each exponential rate.
        energy : float
            Weighted squared-target integral over the band.
        """
        d0, d1 = np.mean(desired), (desired[1] - desired[0]) / 2
        w0, w1 = np.mean(weights), (weights[1] - weights[0]) / 2
        cross = (
            w0 * d0 * moments[0]
            + (w0 * d1 + w1 * d0) * moments[1]
            + w1 * d1 * moments[2]
        )
        energy = (upper - lower) * (w0 * d0**2 + (w0 * d1**2 + 2 * w1 * d0 * d1) / 3)
        return cross, float(energy)

    def _band_moments(
        self,
        rates: np.ndarray,
        lower: float,
        upper: float,
        desired: np.ndarray,
        weights: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        moments = _exponential_moments(rates, lower, upper)
        w0, w1 = np.mean(weights), (weights[1] - weights[0]) / 2
        weighted_cosine = (w0 * moments[0] + w1 * moments[1]).real
        desired_moments, desired_energy = self._target_integrals(
            rates,
            lower,
            upper,
            desired,
            weights,
            moments=moments,
        )
        return weighted_cosine, desired_moments, desired_energy

    def expression(
        self,
        problem: pyo.ConcreteModel,
        coefficients: pyo.Var,
        *,
        odd_order: bool = True,
        fractional_bits: int | None = None,
        symmetry: _FIRSymmetry = Symmetry.EVEN,
        cascade_filter: npt.ArrayLike | None = None,
        period: int = 1,
        gain: float = 1,
        Linf_coefficients: pyo.Var | None = None,
        L1_coefficients: pyo.Var | None = None,
        _desired_scale: NumericValue | float = 1,
    ) -> NumericValue:
        r"""
        Build this objective cost and its auxiliary model components.

        Parameters
        ----------
        problem : :class:`~pyomo.core.base.PyomoModel.ConcreteModel`
            Model with a ``constraints`` ConstraintList. Auxiliary variables,
            expressions, and constraints are added here as needed.
        coefficients : :class:`~pyomo.core.base.var.Var`
            Coefficient variables.
        odd_order : :class:`bool`, default: True
            If the filter order is odd or even.
        fractional_bits : :class:`int`, optional
            Number of fractional bits for fixed-point coefficients.
            If not provided, continuous (floating-point) coefficients are used.
        symmetry : :class:`~fird.symmetry.Symmetry` or {"even", "odd"}, default: "even"
            Tap symmetry of the linear-phase filter.
        cascade_filter : 1D :obj:`~numpy.typing.ArrayLike`, optional
            The optional filter in cascade with the designed.
        period : :class:`int`, default: 1
            The period of the designed filter in relation to the specification.
        gain : :class:`float`, default: 1
            Coefficient gain used to normalize frequency responses. Coefficient
            bounds and L1 limits apply to the actual, unnormalized coefficients.
        Linf_coefficients : :class:`~pyomo.core.base.var.Var`, optional
            Binary variables saying if a coefficient is non-zero or not.
        L1_coefficients : :class:`~pyomo.core.base.var.Var`, optional
            Variables with absolute value of the coefficients.
        _desired_scale : :class:`~pyomo.core.expr.numeric_expr.NumericValue` or :class:`float`, default: 1
            Target amplitude multiplier used for homogeneous constraint conversion.

        Returns
        -------
        :class:`~pyomo.core.expr.numeric_expr.NumericValue` or :class:`float`
            Scalar cost, in the units described by :class:`PiecewiseQuadraticObjective`.
        """
        symmetry = _amplitude_symmetry(symmetry)
        cascade_gain = 1.0
        if cascade_filter is not None:
            _require_fir_cascade(cascade_filter, type(self).__name__)
            cascade = np.asarray(cascade_filter, dtype=complex)
            if (
                cascade.ndim != 1
                or not cascade.size
                or not np.all(np.isfinite(cascade))
            ):
                raise ValueError("cascade_filter must be a finite, nonempty 1D array")
            if np.count_nonzero(cascade) > 1:
                raise NotImplementedError(
                    "Analytic PiecewiseQuadraticObjective requires a constant cascade magnitude"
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
        if not odd_order and symmetry is Symmetry.EVEN:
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
            weighted_cosine, cross, desired_energy = self._band_moments(
                rates, lower, upper, desired, weights
            )
            desired_moments = cross[harmonics]
            gram = (
                weighted_cosine[differences]
                + (1 if symmetry is Symmetry.EVEN else -1) * weighted_cosine[sums]
            ) / 2
            quadratic += amplitude[:, None] * amplitude[None, :] * gram
            linear += amplitude * (
                desired_moments.real
                if symmetry is Symmetry.EVEN
                else desired_moments.imag
            )
            constant += desired_energy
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

    def to_constraint(self, bound: float) -> "PiecewiseQuadraticConstraint":
        """
        Limit the same weighted integrated squared error.

        Parameters
        ----------
        bound : :class:`float`
            Finite nonnegative upper bound on the integral, in squared-error
            units. Weights and integration intervals are preserved.

        Returns
        -------
        fird.constraint.:class:`~fird.constraint.PiecewiseQuadraticConstraint`
            Constraint with the same bands, desired values, and weights.
        """
        from fird.constraint import PiecewiseQuadraticConstraint  # noqa: PLC0415 -- conversion avoids an import cycle

        return PiecewiseQuadraticConstraint._from_objective(self, bound)

    def plot(
        self,
        ax: "Axes | None" = None,
        *,
        fs: _PlotRate = _UNSET,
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
        ax : :class:`~matplotlib.axes.Axes`, optional
            Destination axes. Defaults to the current axes.
        fs : :class:`float`, optional
            Omit to use the specification rate; pass None for local Nyquist units
            or a positive sample rate for a physical frequency axis.
        zero_phase : :class:`bool`, default: False
            Retain signed desired amplitudes instead of taking absolute values.
        desired_line : :class:`str` or :obj:`None`, default: 'g'
            Matplotlib line format for the target; None omits the line.
        plot_db : :class:`bool`, default: False
            Plot desired amplitudes as :math:`20\log_{10}\left|D\left(f\right)\right|`.
        plot_range : :class:`bool`, default: False
            Shade bands with nonzero objective weights.
        **kwargs : :class:`dict`
            Additional keyword arguments passed to :meth:`~matplotlib.axes.Axes.plot`.
        """
        ax = _plot_axes(ax)
        nyquist = _plot_nyquist(ax, fs, self.fs)
        for bounds, desired, weights in zip(
            self._bound_pairs, self._desired_values_pairs, self._weights, strict=True
        ):
            scaled_bounds = bounds * nyquist
            if desired_line is not None:
                ax.plot(
                    scaled_bounds,
                    _plot_mag(desired, zero_phase, plot_db),
                    desired_line,
                    **kwargs,
                )
            if plot_range and np.any(weights):
                ax.axvspan(*scaled_bounds, color="k", alpha=0.1)


class FunctionQuadraticObjective(PiecewiseQuadraticObjective):
    r"""
    Integrate squared error against a sampled callable target.

    Parameters
    ----------
    bounds : :class:`~collections.abc.Sequence` of :class:`float`
        Ordered nonoverlapping band endpoint pairs in the units of ``fs``.
    function : :class:`~collections.abc.Callable` or :class:`~collections.abc.Sequence` of :class:`~collections.abc.Callable`
        A shared function or one function per band. Called with a scalar
        frequency; returns a desired amplitude or ``(desired, weight)``.
        Weights default to one and must be finite and nonnegative.
    sample_number : :class:`int` or :class:`~collections.abc.Sequence` of :class:`int`, default: 100
        Number of samples including endpoints. An integer applies to every
        band; a sequence supplies one count per band. Each count must be at
        least two. Spacing is :math:`\frac{u-l}{N-1}`, where :math:`l,u` are the band endpoints and :math:`N` is the sample count.
    fs : :class:`float`, optional
        Local sample rate. Frequency inputs are in Hz when supplied and normalized
        to local Nyquist otherwise. See :doc:`/frequency-units`.

    Notes
    -----
    Samples are taken at construction. Targets and weights are linearly
    interpolated between samples, then the weighted squared error is
    integrated analytically using :class:`PiecewiseQuadraticObjective`. Thus only
    the target and weight functions are approximated. Gaps are excluded;
    touching bands retain their independent endpoint values. Refine the
    sampling to resolve curved targets or weights. Constant-magnitude
    cascades, gain, period, and symmetry follow :class:`~fird.objective.PiecewiseQuadraticObjective`.
    """

    def __init__(
        self,
        bounds: Sequence[float],
        function: ResponseFunction | Sequence[ResponseFunction],
        sample_number: Sequence[int] | int = 100,
        *,
        fs: float | None = None,
    ) -> None:
        bands = _sample_bands(bounds, function, sample_number, fs=fs)
        intervals = np.concatenate(
            [np.column_stack((f[:-1], f[1:])).ravel() for f, _ in bands]
        )
        desired = np.concatenate(
            [np.column_stack((v[:-1, 0], v[1:, 0])).ravel() for _, v in bands]
        )
        weights = np.concatenate(
            [np.column_stack((v[:-1, 1], v[1:, 1])).ravel() for _, v in bands]
        )
        super().__init__(intervals, desired, weights)
        self._fs = fs


def _cosine_amplitude(
    frequency: float, *, rolloff: float, sps: int, root: bool
) -> float:
    if frequency <= (1 - rolloff) / sps:
        return 1.0
    upper = (1 + rolloff) / sps
    if frequency >= upper:
        return 0.0
    # Evaluate from the stopband edge to avoid cancellation in 1 + cos(phase).
    root_amplitude = np.sin((np.pi / 4) * ((upper - frequency) * sps / rolloff))
    return float(root_amplitude if root else root_amplitude**2)


def _cosine_target(rolloff: float, sps: int, *, root: bool) -> Callable[[float], float]:
    r"""
    Validate pulse parameters and return the normalized amplitude target.

    Parameters
    ----------
    rolloff : :class:`float`
        Finite excess bandwidth in :math:`\left[0,1\right]`.
    sps : :class:`int`
        Positive number of samples per symbol.
    root : :class:`bool`
        Whether to return the root raised-cosine amplitude instead of the
        raised-cosine amplitude.

    Returns
    -------
    :class:`~collections.abc.Callable`
        Amplitude target accepting a scalar frequency normalized to Nyquist.
    """
    if not np.isfinite(rolloff) or not 0 <= rolloff <= 1:
        raise ValueError("rolloff must be finite and in [0, 1]")
    if isinstance(sps, bool) or not isinstance(sps, (int, np.integer)) or sps < 1:
        raise ValueError("sps must be a positive integer")

    return _partial(_cosine_amplitude, rolloff=rolloff, sps=sps, root=root)


class RaisedCosineLeastSquaresObjective(ResponseLeastSquaresObjective):
    r"""
    Fit a delayed raised-cosine response by sampled complex least squares.

    Unlike :class:`RaisedCosineQuadraticObjective`, this objective uses the
    full complex cascade response, including the phase of a known FIR stage.

    Parameters
    ----------
    rolloff : :class:`float`
        Excess bandwidth in :math:`\left[0,1\right]`.
    frequencies : 1D :obj:`~numpy.typing.ArrayLike`
        Design frequencies in the units of ``fs``; normalized range :math:`\left[-1,1\right]`.
    sps : :class:`int`, default: 2
        Positive samples per symbol.
    delay : :class:`float`, default: 0
        Desired group delay in fast-clock samples, including any cascade.
    amplitude : :class:`float`, default: 1
        Desired passband amplitude. Use the samples per symbol for a
        unit-center Nyquist pulse when the spectrum fits below Nyquist.
    weights : :obj:`~numpy.typing.ArrayLike`, default: 1
        Positive squared-error weights broadcasting to the design grid.
    fs : :class:`float`, optional
        Local sample rate. Frequency inputs are in Hz when supplied and normalized
        to local Nyquist otherwise. See :doc:`/frequency-units`.
    """

    def __init__(
        self,
        rolloff: float,
        frequencies: npt.ArrayLike,
        *,
        sps: int = 2,
        delay: float = 0,
        amplitude: float = 1,
        weights: npt.ArrayLike = 1,
        fs: float | None = None,
    ) -> None:
        cosine = _cosine_target(rolloff, sps, root=False)
        if not np.isfinite(delay) or not np.isfinite(amplitude):
            raise ValueError("delay and amplitude must be finite")

        def target(grid: np.ndarray) -> np.ndarray:
            grid = grid / _nyquist(fs)
            envelope = np.array([cosine(abs(f)) for f in grid])
            return amplitude * envelope * np.exp(-1j * np.pi * grid * delay)

        super().__init__(frequencies, target, weights, fs=fs)

    def to_constraint(self, bound: float) -> "RaisedCosineLeastSquaresConstraint":
        """
        Bound the same sampled raised-cosine squared-error sum.

        Parameters
        ----------
        bound : :class:`float`
            Finite nonnegative bound in squared-error units.
        """
        from fird.constraint import RaisedCosineLeastSquaresConstraint  # noqa: PLC0415

        return RaisedCosineLeastSquaresConstraint._from_objective(self, bound)


class RaisedCosineQuadraticObjective(PiecewiseQuadraticObjective):
    r"""
    Analytically integrate squared error against a raised-cosine amplitude.

    Parameters
    ----------
    rolloff : :class:`float`
        Excess bandwidth in :math:`\left[0,1\right]`. Zero gives a rectangular target.
    sps : :class:`int`, default: 2
        Positive samples per symbol. Transition endpoints are
        :math:`\frac{1-\alpha}{s}` and :math:`\frac{1+\alpha}{s}`, where :math:`\alpha` is ``rolloff`` and :math:`s` is ``sps``.
    fs : :class:`float`, optional
        Local sample rate. Frequency inputs are in Hz when supplied and normalized
        to local Nyquist otherwise. See :doc:`/frequency-units`.

    Notes
    -----
    Uses unit weights on :math:`\left[0,1\right]`. In the transition interval, with
    :math:`l=\frac{1-\alpha}{s}` and :math:`k=\frac{\pi s}{2\alpha}`, the target is
    :math:`D\left(f\right)=\frac{1+\cos\left(k\left(f-l\right)\right)}{2}`. Products with the FIR sine/cosine
    basis and the squared target are integrated analytically. No frequency
    sampling or target interpolation is used to form the objective.
    Zero rolloff gives an exact rectangular target. Transition portions above
    Nyquist are excluded. Gain, period, symmetry, coefficient scaling, and
    constant-magnitude cascades follow :class:`PiecewiseQuadraticObjective`.
    """

    def __init__(
        self,
        rolloff: float,
        sps: int = 2,
        *,
        fs: float | None = None,
    ) -> None:
        _nyquist(fs)
        self._initialize_cosine(rolloff, sps, root=False)
        self._fs = fs

    def to_constraint(self, bound: float) -> "RaisedCosineQuadraticConstraint":
        """
        Bound the integrated squared raised-cosine error.

        Parameters
        ----------
        bound : :class:`float`
            Finite nonnegative upper bound on the integral.
        """
        from fird.constraint import RaisedCosineQuadraticConstraint  # noqa: PLC0415

        return RaisedCosineQuadraticConstraint._from_objective(self, bound)

    def _initialize_cosine(
        self,
        rolloff: float,
        sps: int,
        *,
        root: bool,
    ) -> None:
        self._function = _cosine_target(rolloff, sps, root=root)
        self._rolloff = rolloff
        self._sps = sps
        self._root = root
        edges = sorted(
            {0.0, 1.0, min(1.0, (1 - rolloff) / sps), min(1.0, (1 + rolloff) / sps)}
        )
        bounds = [edge for pair in pairwise(edges) for edge in pair]
        desired = []
        for lower, upper in pairwise(edges):
            # Keep independent endpoint values at a rectangular jump,
            # including transitions narrower than floating-point resolution.
            if upper <= (1 - rolloff) / sps:
                desired.extend([1, 1])
            elif lower >= (1 + rolloff) / sps:
                desired.extend([0, 0])
            else:
                desired.extend([self._function(lower), self._function(upper)])
        super().__init__(bounds, desired)

    def _band_values(
        self, grid: np.ndarray, bounds: Sequence, desired: Sequence
    ) -> np.ndarray:
        if desired[0] == desired[1]:
            return np.full_like(grid, desired[0])
        return np.array([self._function(f) for f in grid])

    def _target_integrals(
        self,
        rates: npt.NDArray[np.float64],
        lower: float,
        upper: float,
        desired: npt.NDArray[np.float64],
        weights: npt.NDArray[np.float64],
        *,
        moments: npt.NDArray[np.complex128],
    ) -> tuple[npt.NDArray[np.complex128], float]:
        if (
            self._rolloff == 0
            or upper <= (1 - self._rolloff) / self._sps
            or lower >= (1 + self._rolloff) / self._sps
        ):
            return super()._target_integrals(
                rates, lower, upper, desired, weights, moments=moments
            )
        # sqrt((1+cos(x))/2) = cos(x/2) for 0 <= x <= pi.
        offset, amplitude = (0.0, 1.0) if self._root else (0.5, 0.5)
        rate = np.pi * self._sps / ((4 if self._root else 2) * self._rolloff)
        width = upper - lower
        # Integrate in local coordinates so tiny rolloffs do not introduce
        # very large, nearly cancelling absolute phases at the transition edge.
        cosine_moments = (
            np.exp(1j * rates * lower)
            * (
                _exponential_moments(rates + rate, 0, width)[0]
                + _exponential_moments(rates - rate, 0, width)[0]
            )
            / 2
        )
        cosine, double_cosine = _exponential_moments(
            np.array([rate, 2 * rate]), 0, width
        )[0].real
        energy = (
            offset**2 * width
            + 2 * offset * amplitude * cosine
            + amplitude**2 * (width + double_cosine) / 2
        )
        return offset * moments[0] + amplitude * cosine_moments, float(energy)

    def plot(
        self,
        ax: "Axes | None" = None,
        *,
        fs: _PlotRate = _UNSET,
        zero_phase: bool = False,
        desired_line: str | None = "g",
        plot_db: bool = False,
        plot_range: bool = False,
        **kwargs,  # noqa: ANN003
    ) -> None:
        r"""
        Plot the curved target; plotting samples do not enter the objective.

        Parameters
        ----------
        ax : :class:`~matplotlib.axes.Axes`, optional
            Destination axes. Defaults to the current axes.
        fs : :class:`float`, optional
            Omit to use the specification rate; pass None for local Nyquist units
            or a positive sample rate for a physical frequency axis.
        zero_phase : :class:`bool`, default: False
            Retain signed desired amplitudes instead of taking absolute values.
        desired_line : :class:`str` or :obj:`None`, default: 'g'
            Matplotlib line format for the target; None omits the line.
        plot_db : :class:`bool`, default: False
            Plot desired amplitudes as :math:`20\log_{10}\left|D\left(f\right)\right|`.
        plot_range : :class:`bool`, default: False
            Shade bands with nonzero objective weights.
        **kwargs : :class:`dict`
            Additional keyword arguments passed to :meth:`~matplotlib.axes.Axes.plot`.
        """
        ax = _plot_axes(ax)
        nyquist = _plot_nyquist(ax, fs, self.fs)
        for (lower, upper), desired in zip(
            self._bound_pairs, self._desired_values_pairs, strict=True
        ):
            if desired_line is not None:
                frequencies = np.linspace(lower, upper, 200)
                values = (
                    np.full_like(frequencies, desired[0])
                    if desired[0] == desired[1]
                    else np.array([self._function(f) for f in frequencies])
                )
                ax.plot(
                    frequencies * nyquist,
                    _plot_mag(values, zero_phase, plot_db),
                    desired_line,
                    **kwargs,
                )
            if plot_range:
                ax.axvspan(
                    lower * nyquist,
                    upper * nyquist,
                    color="k",
                    alpha=0.1,
                )


class RootRaisedCosineQuadraticObjective(RaisedCosineQuadraticObjective):
    r"""
    Analytically integrate squared error against a root-raised-cosine amplitude.

    Parameters follow :class:`RaisedCosineQuadraticObjective`.
    The desired amplitude is the nonnegative square root of the raised
    cosine, with unit weights on :math:`\left[0,1\right]`. On the transition interval it is
    :math:`D\left(f\right)=\cos\left(\frac{\pi s\left(f-l\right)}{4\alpha}\right)`, where
    :math:`l=\frac{1-\alpha}{s}`. No sampling or interpolation is required.

    Parameters
    ----------
    rolloff : :class:`float`
        Excess bandwidth in :math:`\left[0,1\right]`. Zero gives a rectangular target.
    sps : :class:`int`, default: 2
        Positive samples per symbol. Transition endpoints are
        :math:`\frac{1-\alpha}{s}` and :math:`\frac{1+\alpha}{s}`, where :math:`\alpha` is ``rolloff`` and :math:`s` is ``sps``.
    fs : :class:`float`, optional
        Local sample rate. Frequency inputs are in Hz when supplied and normalized
        to local Nyquist otherwise. See :doc:`/frequency-units`.
    """

    def __init__(
        self,
        rolloff: float,
        sps: int = 2,
        *,
        fs: float | None = None,
    ) -> None:
        _nyquist(fs)
        self._initialize_cosine(rolloff, sps, root=True)
        self._fs = fs

    def to_constraint(self, bound: float) -> "RootRaisedCosineQuadraticConstraint":
        """
        Bound the integrated squared root-raised-cosine error.

        Parameters
        ----------
        bound : :class:`float`
            Finite nonnegative upper bound on the integral.
        """
        from fird.constraint import RootRaisedCosineQuadraticConstraint  # noqa: PLC0415

        return RootRaisedCosineQuadraticConstraint._from_objective(self, bound)


class PiecewiseLinearObjective(_BandTarget, LinearObjective):
    r"""
    Minimize sampled weighted peak error against piecewise-linear targets.

    Parameters
    ----------
    bounds : :class:`~collections.abc.Sequence` of :class:`float`
        Band endpoint pairs in the units of ``fs``, for example (normalized)
        ``[0, 0.3, 0.5, 1]``. Gaps between bands contribute no error.
    desired_values : :class:`~collections.abc.Sequence` of :class:`float`
        One gain-normalized signed zero-phase amplitude target per endpoint,
        with the same length as ``bounds``. Targets interpolate linearly
        within each band. Repeat endpoint targets for a constant band target.
    weights : :class:`~collections.abc.Sequence` of :class:`float`, optional
        One nonnegative amplitude-error weight per band; defaults to one.
        Larger weights penalize the corresponding band's error more strongly.
        Zero gives that band's samples no error penalty.
    points : :class:`int` or :class:`~collections.abc.Sequence` of :class:`int`, optional
        Equally spaced samples per band, including endpoints; defaults to
        100. An integer applies to every band; a sequence supplies one count
        per band. Use at least two samples per band.
    fs : :class:`float`, optional
        Local sample rate. Frequency inputs are in Hz when supplied and normalized
        to local Nyquist otherwise. See :doc:`/frequency-units`.

    See Also
    --------
    LinearObjective : Explicit frequency grids and signed-amplitude convention.
    FunctionLinearObjective : Sample a callable target and weight.
    PiecewiseQuadraticObjective : Integrate weighted squared error analytically.
    fird.constraint.PiecewiseLinearConstraint : Impose fixed band tolerances.

    Notes
    -----
    Minimizes :math:`\max_i W_i\left|H_R\left(f_i\right)-D_i\right|`.
    Weights multiply amplitude error. The cost is in weighted amplitude units,
    and no bounds are guaranteed between samples. Touching bands retain both
    endpoint specifications. Plotting draws each band's target separately.

    Conversion with :meth:`to_constraint` turns a
    weighted peak-error bound into sampled deviations by dividing the bound
    by each weight. Conversion requires finite, strictly positive weights.

    Examples
    --------
    Weight stopband amplitude error ten times as strongly as passband error:

    >>> error = PiecewiseLinearObjective(
    ...     [0, 0.3, 0.5, 1], [1, 1, 0, 0], [1, 10], points=[201, 301]
    ... )
    """

    def _error_weights(
        self, grid: np.ndarray, delays: np.ndarray | None
    ) -> npt.ArrayLike:
        if np.array_equal(grid, self._frequencies):
            return self._weight_points
        return self._band_weights(grid)

    def __init__(
        self,
        bounds: Sequence[float],
        desired_values: Sequence[float],
        weights: Sequence[float] | None = None,
        points: Sequence[int] | int | None = None,
        *,
        fs: float | None = None,
    ) -> None:
        self._bound_pairs = _linear_band_pairs(bounds, fs)
        number_of_bands = len(self._bound_pairs)
        targets = _real_array(desired_values, "desired_values")
        if targets.shape != (len(bounds),):
            raise ValueError(
                f"Length of bounds ({len(bounds)}) requires one desired value per endpoint"
            )
        if weights is None:
            self._weights = [1] * number_of_bands
        else:
            if len(weights) != number_of_bands:
                raise ValueError(
                    f"Length of weights ({len(weights)}) must be the same as number of bands ({number_of_bands})"
                )
            self._weights = tuple(weights)
        self._points = _band_point_counts(points, number_of_bands)

        self._desired_values_pairs = targets.reshape(number_of_bands, 2).copy()
        super().__init__(*self._generate_values())
        self._fs = fs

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

    def to_constraint(self, bound: float) -> "PiecewiseLinearConstraint":
        """
        Convert a peak-error bound to one deviation per band.

        Parameters
        ----------
        bound : :class:`float`
            Finite nonnegative error bound, divided by each positive band weight.

        Returns
        -------
        :class:`~fird.constraint.PiecewiseLinearConstraint`
            Limits on the same bands and sample grids.
        """
        from fird.constraint import PiecewiseLinearConstraint  # noqa: PLC0415

        self._check_constraint_bound(bound)
        converted = PiecewiseLinearConstraint(
            self._bound_pairs.ravel(),
            self._desired_values_pairs.ravel(),
            bound / np.asarray(self._weights, dtype=float),
            self._points,
        )
        self._copy_response_to(converted)
        return converted


class PiecewiseFunctionObjective(LinearObjective):
    """
    Minimize sampled peak signed-amplitude error with bandwise functions.

    Parameters
    ----------
    bounds : :class:`~collections.abc.Sequence` of :class:`float`
        Ordered nonoverlapping band endpoint pairs from DC to Nyquist.
    functions : :class:`~collections.abc.Callable` or :class:`~collections.abc.Sequence` of :class:`~collections.abc.Callable`
        One callable shared by all bands or one per band. Each receives a
        scalar frequency in the units of ``fs`` and returns a target or
        ``(target, weight)``. Weights are nonnegative and default to one.
    sample_number : :class:`int` or :class:`~collections.abc.Sequence` of :class:`int`, default: 100
        Sample count including both endpoints, shared or per band. Use at
        least two samples per band.
    fs : :class:`float`, optional
        Local sample rate in Hz. Omit for frequencies normalized to Nyquist.

    Notes
    -----
    As in :class:`LinearObjective`, weights multiply amplitude error. The
    functions are evaluated only at construction. Plotting and conversion
    retain both samples at shared edges and leave gaps unspecified. Conversion
    to :class:`~fird.constraint.PiecewiseFunctionConstraint` requires strictly
    positive weights.
    """

    def __init__(
        self,
        bounds: Sequence[float],
        functions: ResponseFunction | Sequence[ResponseFunction],
        sample_number: Sequence[int] | int = 100,
        *,
        fs: float | None = None,
    ) -> None:
        super().__init__(*self._sample_functions(bounds, functions, sample_number, fs))
        self._fs = fs

    @classmethod
    def _from_samples(cls, source: "LinearConstraint") -> "PiecewiseFunctionObjective":
        objective = cls.__new__(cls)
        LinearObjective.__init__(
            objective,
            source._frequencies,
            source._desired_value_points,
            source._largest_deviation() / source._deviation_points,
        )
        objective._points = source._points
        objective._bound_pairs = source._bound_pairs.copy()
        source._copy_response_to(objective)
        return objective

    def to_constraint(self, bound: float) -> "PiecewiseFunctionConstraint":
        """
        Convert the stored samples to limits without resampling the target.

        Parameters
        ----------
        bound : :class:`float`
            Finite nonnegative error bound, divided by each positive sample weight.
        """
        from fird.constraint import PiecewiseFunctionConstraint  # noqa: PLC0415

        return PiecewiseFunctionConstraint._from_samples(self, bound)


class FunctionLinearObjective(_FunctionTarget, LinearObjective):
    """
    Minimize sampled weighted peak error using a callable band specification.

    Parameters
    ----------
    bounds : :class:`~collections.abc.Sequence` of :class:`float`
        Band endpoint pairs in the units of ``fs``. Gaps contribute no error.
    function : :class:`~collections.abc.Callable`
        Shared callable receiving a scalar frequency in the units of ``fs`` and returning
        a tuple ``(desired, weight)``. A scalar return value specifies the
        target with weight one. Targets are gain-normalized signed zero-phase
        amplitudes; nonnegative weights multiply amplitude error. A zero
        weight gives the corresponding sample no error penalty.
    points : :class:`int` or :class:`~collections.abc.Sequence` of :class:`int`, optional
        Equally spaced samples per band, including endpoints; defaults to
        100. An integer applies to every band; a sequence supplies one count
        per band. Use at least two samples per band.
    fs : :class:`float`, optional
        Local sample rate. Frequency inputs are in Hz when supplied and normalized
        to local Nyquist otherwise. See :doc:`/frequency-units`.

    See Also
    --------
    LinearObjective : Error criterion and conversion to amplitude constraints.
    PiecewiseLinearObjective : Specify targets at band endpoints.
    FunctionQuadraticObjective : Integrate an interpolated callable specification.

    Notes
    -----
    The callable is sampled at construction. Optimization and conversion to
    a constraint use these stored samples, whereas plotting evaluates the
    target again on the same grids. Use a deterministic callable for
    consistent plots. Limits apply only at sampled frequencies, and touching
    bands keep both endpoint specifications. Constraint conversion requires
    finite, strictly positive weights.

    Examples
    --------
    >>> error = FunctionLinearObjective([0, 0.3], lambda f: (1 - f**2, 2), points=301)
    """

    def _error_weights(
        self, grid: np.ndarray, delays: np.ndarray | None
    ) -> npt.ArrayLike:
        if np.array_equal(grid, self._frequencies):
            return self._weight_points
        values = (self._function(f * self._function_nyquist) for f in grid)
        return np.array([v[1] if isinstance(v, tuple) else 1 for v in values])

    def __init__(
        self,
        bounds: Sequence[float],
        function: Callable[[float], tuple[float, float]] | Callable[[float], float],
        points: Sequence[int] | int | None = None,
        *,
        fs: float | None = None,
    ) -> None:
        self._bound_pairs = _linear_band_pairs(bounds, fs)
        number_of_bands = len(self._bound_pairs)
        self._points = _band_point_counts(points, number_of_bands)
        self._function = function
        self._function_nyquist = _nyquist(fs)
        super().__init__(*self._generate_values())
        self._fs = fs

    def _plot_targets(self, band: slice) -> np.ndarray:
        return self._callable_amplitudes(self._frequencies[band])

    def to_constraint(self, bound: float) -> "LinearConstraint":
        """
        Limit the sampled error without evaluating the callable again.

        Parameters
        ----------
        bound : :class:`float`
            Finite nonnegative error bound, divided by each positive weight.
        """
        from fird.constraint import PiecewiseFunctionConstraint  # noqa: PLC0415

        return PiecewiseFunctionConstraint._from_samples(self, bound)


class RaisedCosineLinearObjective(FunctionLinearObjective):
    r"""
    Minimize sampled peak amplitude error against a raised-cosine target.

    Parameters
    ----------
    rolloff : :class:`float`
        Excess bandwidth in :math:`\left[0,1\right]`. Zero gives a rectangular
        target, with value one at the band edge.
    sps : :class:`int`, default: 2
        Positive samples per symbol. The transition endpoints are
        :math:`\frac{1-\alpha}{s}` and :math:`\frac{1+\alpha}{s}`, where
        :math:`\alpha` is ``rolloff`` and :math:`s` is ``sps``.
    points : :class:`int`, default: 1000
        Equally spaced frequency samples over the full Nyquist interval,
        including both endpoints. Use at least two samples.
    fs : :class:`float`, optional
        Local sample rate. Frequency inputs are in Hz when supplied and normalized
        to local Nyquist otherwise. See :doc:`/frequency-units`.

    See Also
    --------
    RootRaisedCosineLinearObjective : Use the nonnegative square-root target.
    RaisedCosineQuadraticObjective : Integrate squared error without sampling.

    Notes
    -----
    Uses unit amplitude-error weights on :math:`\left[0,1\right]`.
    For positive rolloff, the target is one below the transition and zero
    above it. Within the transition, with :math:`l=\frac{1-\alpha}{s}`,

    .. math::

       D\left(f\right)=\frac{1+\cos\left(\frac{\pi s}{2\alpha}
       \left(f-l\right)\right)}{2}.

    The signed-amplitude minimax criterion follows :class:`LinearObjective`.
    Sampling stops at Nyquist even if the transition extends above it.
    Transition endpoints need not lie on the uniform grid. Increase ``points``
    and check a separate dense grid for peaks between samples.

    Examples
    --------
    >>> error = RaisedCosineLinearObjective(0.25, sps=4, points=2001)
    """

    def __init__(
        self,
        rolloff: float,
        sps: int = 2,
        points: int = 1000,
        *,
        fs: float | None = None,
    ) -> None:
        _nyquist(fs)
        super().__init__([0, 1], _cosine_target(rolloff, sps, root=False), points)
        self._fs = fs
        self._rolloff = rolloff
        self._sps = sps

    def to_constraint(self, bound: float) -> "RaisedCosineLinearConstraint":
        """
        Bound the raised-cosine error on the same uniform grid.

        Parameters
        ----------
        bound : :class:`float`
            Finite nonnegative absolute amplitude tolerance.
        """
        from fird.constraint import RaisedCosineLinearConstraint  # noqa: PLC0415

        return RaisedCosineLinearConstraint(
            self._rolloff, bound, self._sps, len(self._frequencies), fs=self.fs
        )


class RootRaisedCosineLinearObjective(FunctionLinearObjective):
    r"""
    Minimize sampled peak error against a root-raised-cosine amplitude.

    Parameters
    ----------
    rolloff : :class:`float`
        Excess bandwidth in :math:`\left[0,1\right]`. Zero gives a rectangular
        target, with value one at the band edge.
    sps : :class:`int`, default: 2
        Positive samples per symbol. Transition endpoints are
        :math:`\frac{1-\alpha}{s}` and :math:`\frac{1+\alpha}{s}`, where
        :math:`\alpha` is ``rolloff`` and :math:`s` is ``sps``.
    points : :class:`int`, default: 1000
        Equally spaced samples over the full Nyquist interval, including both
        endpoints. Use at least two samples.
    fs : :class:`float`, optional
        Local sample rate. Frequency inputs are in Hz when supplied and normalized
        to local Nyquist otherwise. See :doc:`/frequency-units`.

    See Also
    --------
    RaisedCosineLinearObjective : Define the raised-cosine amplitude target.
    RootRaisedCosineQuadraticObjective : Integrate squared error analytically.

    Notes
    -----
    The desired amplitude is :math:`\sqrt{D_{\mathrm{RC}}\left(f\right)}`,
    the nonnegative square root of the target in
    :class:`RaisedCosineLinearObjective`. Weights are one throughout
    :math:`\left[0,1\right]`. This minimizes signed-amplitude error at sampled
    frequencies, with the conventions of :class:`LinearObjective`.
    It does not minimize squared error in power. Transition endpoints need
    not lie on the grid, and there is no guarantee between sampled points.

    Examples
    --------
    >>> error = RootRaisedCosineLinearObjective(0.25, sps=4, points=2001)
    """

    def __init__(
        self,
        rolloff: float,
        sps: int = 2,
        points: int = 1000,
        *,
        fs: float | None = None,
    ) -> None:
        _nyquist(fs)
        super().__init__([0, 1], _cosine_target(rolloff, sps, root=True), points)
        self._fs = fs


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
        symmetry: _FIRSymmetry = Symmetry.EVEN,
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

    Parameters
    ----------
    count_mode : {"combined", "separate"}, default: "combined"
        Count a complex tap once if either component is nonzero, or count its
        nonzero real and imaginary components separately. Both modes give the
        same count for real taps.
    """

    _need_Linf = True
    _supports_adaptive_gain = True
    _supports_complex_response = True

    def __init__(self, *, count_mode: _CountMode = "combined") -> None:
        _validate_count_mode(count_mode)
        self.count_mode = count_mode

    def expression(
        self,
        problem: pyo.ConcreteModel,
        coefficients: pyo.Var,
        *,
        odd_order: bool = True,
        fractional_bits: int | None = None,
        symmetry: _FIRSymmetry = Symmetry.EVEN,
        cascade_filter: npt.ArrayLike | None = None,
        period: int = 1,
        gain: float = 1,
        Linf_coefficients: pyo.Var | None = None,
        L1_coefficients: pyo.Var | None = None,
    ) -> NumericValue:
        return _fir_nonzero_count(
            problem, coefficients, Linf_coefficients, self.count_mode, fractional_bits
        )

    def to_constraint(self, bound: int) -> "Constraint":
        """
        Convert objective to the corresponding constraint.

        Parameters
        ----------
        bound : :class:`int`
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

        return MaxNonzeroCoefficientsConstraint(bound, count_mode=self.count_mode)


class L1CoefficientsObjective(Objective):
    r"""
    Minimize a sum of absolute coefficients in physical units.

    Minimize :math:`\left\lVert c\right\rVert_1=\sum_i\left|c_i\right|`.

    Parameters
    ----------
    whole_filter : :class:`bool`, default: True
        If False, count each independent coefficient once. By default, count
        every tap in the full impulse response: symmetry pairs count twice
        and the center tap of an even-order filter counts once. Inserted
        zeros from ``period`` and any cascade filter do not contribute.

    Notes
    -----
    The sum includes the designer's gain and uses physical coefficient
    values, including for fixed-point designs.
    """

    _supports_complex_response = True
    _need_L1 = True
    _supports_adaptive_gain = True

    def __init__(self, *, whole_filter: bool = True) -> None:
        if not isinstance(whole_filter, bool):
            raise TypeError("whole_filter must be a bool")
        self.whole_filter = whole_filter

    def expression(
        self,
        problem: pyo.ConcreteModel,
        coefficients: pyo.Var,
        *,
        odd_order: bool = True,
        fractional_bits: int | None = None,
        symmetry: _FIRSymmetry = Symmetry.EVEN,
        cascade_filter: npt.ArrayLike | None = None,
        period: int = 1,
        gain: float = 1,
        Linf_coefficients: pyo.Var | None = None,
        L1_coefficients: pyo.Var | None = None,
    ) -> NumericValue:
        return _fir_coefficient_l1(
            problem,
            L1_coefficients,
            whole_filter=self.whole_filter,
            odd_order=odd_order,
            fractional_bits=fractional_bits,
        )

    def to_constraint(self, bound: float) -> "Constraint":
        """
        Return an L1 bound preserving the coefficient-counting convention.

        Parameters
        ----------
        bound : :class:`float`
            Upper bound on the sum of absolute coefficients in physical units.

        Returns
        -------
        fird.constraint.:class:`~fird.constraint.L1CoefficientsConstraint`
            Constraint with the same coefficient-counting convention.
        """
        from fird.constraint import L1CoefficientsConstraint  # noqa: PLC0415 -- conversion avoids an import cycle

        return L1CoefficientsConstraint(bound, whole_filter=self.whole_filter)


class L2CoefficientsObjective(Objective):
    r"""
    Minimize squared L2 coefficient norm in physical units.

    The cost is :math:`\left\lVert h\right\rVert_2^2=\sum_i\left|h_i\right|^2`.
    For complex taps each term is :math:`a_i^2+b_i^2`.

    Parameters
    ----------
    whole_filter : :class:`bool`, default: True
        Count symmetry pairs twice and an unpaired center once by default.
        If False, count each independent coefficient once. Inserted zeros and
        cascade filters do not contribute.

    Notes
    -----
    The expression and reported objective are squared norms, including in
    compound and minimax objectives. Minimizing this energy alone gives the
    same solution as minimizing the L2 norm. Bounds passed to
    :meth:`to_constraint` are L2 radii, rather than squared energies.
    Physical coefficients retain gain and fixed-point scaling. Real, complex,
    symmetric, unsymmetric, continuous, and fixed-point taps are supported.
    Magnitude-only designs use the gain-scaled lag-zero autocorrelation.
    """

    _supports_complex_response = True
    _supports_adaptive_gain = True

    def __init__(self, *, whole_filter: bool = True) -> None:
        if not isinstance(whole_filter, bool):
            raise TypeError("whole_filter must be a bool")
        self.whole_filter = whole_filter

    def expression(
        self,
        problem: pyo.ConcreteModel,
        coefficients: pyo.Var,
        **kwargs: object,
    ) -> NumericValue:
        """
        Build the squared physical coefficient norm.

        Parameters
        ----------
        problem : :class:`~pyomo.core.base.PyomoModel.ConcreteModel`
            Model supplying coefficient components and symmetry context.
        coefficients : :class:`~pyomo.core.base.var.Var`
            Independent native coefficient variables.
        **kwargs : :class:`object`
            Designer context described by :meth:`Objective.expression`.

        Returns
        -------
        :class:`~pyomo.core.expr.numeric_expr.NumericValue`
            Squared L2 norm in physical coefficient units.
        """
        return _fir_coefficient_energy(
            problem, coefficients, whole_filter=self.whole_filter, **kwargs
        )

    def to_constraint(self, bound: float) -> "Constraint":
        """
        Bound the L2 norm using the same tap-counting convention.

        Parameters
        ----------
        bound : :class:`float`
            Finite nonnegative L2 radius in physical coefficient units.
            The corresponding energy limit is its square.

        Returns
        -------
        :class:`~fird.constraint.L2CoefficientsConstraint`
            L2 bound preserving the counting convention.
        """
        from fird.constraint import L2CoefficientsConstraint  # noqa: PLC0415 -- conversion avoids an import cycle

        return L2CoefficientsConstraint(bound, whole_filter=self.whole_filter)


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
    With ``sharing=SharingConfig(...)``, multiplier cost uses the selected
    sharing model of :class:`~fird.objective.SharingObjective`;
    the structural-adder count and register formula are retained.

    Registers number :math:`R=qN`, where :math:`q` is ``period`` and :math:`N`
    is the effective order from :class:`~fird.objective.FilterOrderObjective`.
    The weighted cost is :math:`w_AA+w_RR`. These are word counts, independent
    of word width; pipeline registers and cascade hardware are excluded.

    Parameters
    ----------
    adder_weight, register_weight : :class:`float`, default: 1
        Finite nonnegative costs; at least one must be positive. Zero register
        weight omits order variables and their constraints. Zero adder weight
        omits CSD variables and permits continuous coefficients.
    sharing : :class:`~fird.sharing.SharingConfig`, optional
        Select sharing approach, candidate spaces, and multiplier depth.
        None uses independent CSD costs. Applies when adder weight is positive.

    Warns
    -----
    UserWarning
        With zero adder weight, this minimizes a positive multiple of filter
        order. Use :class:`~fird.objective.FilterOrderObjective` for that purpose.

    Notes
    -----
    Positive adder weight requires fixed-point precision. Independent CSD
    multipliers require finite :class:`~fird.bound.Bound` endpoints on unfixed
    coefficients. Sharing models infer missing endpoints as described by
    :class:`~fird.objective.SharingObjective` and warn by default.
    :class:`~fird.constraint.ComplexityConstraint` limits the same cost.
    """

    _need_Linf = True
    _supports_adaptive_gain = True

    def __init__(
        self,
        *,
        adder_weight: float = 1,
        register_weight: float = 1,
        sharing: SharingConfig | None = None,
    ) -> None:
        self.adder_weight, self.register_weight = _complexity_weights(
            adder_weight, register_weight
        )
        if sharing is not None and not isinstance(sharing, SharingConfig):
            raise TypeError("sharing must be a SharingConfig or None")
        self.sharing = sharing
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
        symmetry: _FIRSymmetry = Symmetry.EVEN,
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
            sharing=self.sharing,
        )

    def to_constraint(self, bound: float) -> "Constraint":
        """
        Return a weighted hardware-cost limit with the same weights.

        Parameters
        ----------
        bound : :class:`float`
            Finite nonnegative upper bound on the weighted hardware cost.
        """
        from fird.constraint import ComplexityConstraint  # noqa: PLC0415 -- conversion avoids an import cycle

        return ComplexityConstraint(
            bound,
            adder_weight=self.adder_weight,
            register_weight=self.register_weight,
            sharing=self.sharing,
        )


class SharingObjective(Objective):
    """
    Minimize shared multiplier adders and structural FIR additions.

    Parameters
    ----------
    config : :class:`~fird.sharing.SharingConfig`, optional
        Immutable approach, candidate-space, and depth settings. Defaults to
        ``SharingConfig()`` (topologically ordered adder graphs). See the sharing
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

    def __init__(self, *, config: SharingConfig | None = None) -> None:
        if config is not None and not isinstance(config, SharingConfig):
            raise TypeError("config must be a SharingConfig or None")
        self.config = SharingConfig() if config is None else config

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
        r"""
        Build this objective cost and its auxiliary model components.

        Parameters
        ----------
        problem : :class:`~pyomo.core.base.PyomoModel.ConcreteModel`
            Model with a ``constraints`` ConstraintList. Auxiliary variables,
            expressions, and constraints are added here as needed.
        coefficients : :class:`~pyomo.core.base.var.Var`
            Coefficient variables.
        odd_order : :class:`bool`, default: True
            If the filter order is odd or even.
        fractional_bits : :class:`int`, optional
            Number of fractional bits for fixed-point coefficients.
            If not provided, continuous (floating-point) coefficients are used.
        Linf_coefficients : :class:`~pyomo.core.base.var.Var`, optional
            Binary variables saying if a coefficient is non-zero or not.
        **kwargs : :class:`object`
            Additional designer context, following :meth:`Objective.expression`.

        Returns
        -------
        :class:`~pyomo.core.expr.numeric_expr.NumericValue` or :class:`float`
            Scalar cost, in the units described by :class:`SharingObjective`.
        """
        return _fir_sharing_adders(
            problem,
            coefficients,
            Linf_coefficients,
            odd_order=odd_order,
            fractional_bits=fractional_bits,
            config=self.config,
        )

    def to_constraint(self, bound: int) -> "SharingConstraint":
        """
        Return an adder budget with identical graph-search settings.

        Parameters
        ----------
        bound : :class:`int`
            Nonnegative upper bound on multiplier and structural adders.
        """
        from fird.constraint import SharingConstraint  # noqa: PLC0415 -- avoids an import cycle

        return SharingConstraint(bound, config=self.config)


class HammingDistanceObjective(Objective):
    r"""
    Minimize the number of bit changes between successive real FIR coefficients.

    The designer must specify :math:`F` fractional bits. Each word has one
    sign bit and represents a tap in :math:`[-1, 1-2^{-F}]`. Existing
    coefficient bounds fix bits common to every feasible word. The count
    excludes the last-to-first transition. See :ref:`ref-gustafsson2002-hamming`,
    equations (6)--(8).

    Parameters
    ----------
    whole_filter : :class:`bool`, optional
        Count all causal taps (default). If false, traverse independent
        stored coefficients once in their native order.
    """

    _supports_complex_response = True
    _supports_adaptive_gain = True

    def __init__(self, *, whole_filter: bool = True) -> None:
        if not isinstance(whole_filter, bool):
            raise TypeError("whole_filter must be a bool")
        self.whole_filter = whole_filter

    def expression(
        self,
        problem: pyo.ConcreteModel,
        coefficients: pyo.Var,
        *,
        fractional_bits: int | None = None,
        **kwargs: object,
    ) -> NumericValue | float:
        """
        Build the coefficient switching cost.

        Parameters
        ----------
        problem : :class:`~pyomo.core.base.PyomoModel.ConcreteModel`
            FIR design model.
        coefficients : :class:`~pyomo.core.base.var.Var`
            Independent integer tap variables.
        fractional_bits : :class:`int`, optional
            Fixed-point precision supplied by the designer.
        **kwargs : :class:`object`
            Additional designer context.

        Returns
        -------
        :class:`~pyomo.core.expr.numeric_expr.NumericValue` or :class:`float`
            Total bit changes.
        """
        return _hamming_distance(
            problem, coefficients, fractional_bits, self.whole_filter
        )

    def to_constraint(self, bound: int) -> "Constraint":
        from fird.constraint import HammingDistanceConstraint  # noqa: PLC0415 -- avoid import cycle

        return HammingDistanceConstraint(bound, whole_filter=self.whole_filter)


class SPTTermObjective(Objective):
    r"""
    Minimize nonzero signed-power-of-two digits of independent FIR coefficients.

    Requires fixed-point precision and finite bounds on each selected unfixed component.
    For coefficient :math:`c_i` with :math:`F` fractional bits, use

    .. math::

        c_i=2^{-F}\sum_{b=0}^{B_i-1}2^b\left(p_{i,b}-n_{i,b}\right),\qquad
        p_{i,b},n_{i,b}\in\left\{0,1\right\}.

    With :math:`a_{i,b}=p_{i,b}+n_{i,b}`, the CSD constraints are
    :math:`a_{i,b}\leq1` and :math:`a_{i,b}+a_{i,b+1}\leq1`.
    The objective minimizes :math:`\sum_{i,b}a_{i,b}`.
    Bounds determine the digit widths, including a possible carry digit.
    Counts use actual coefficients including gain; symmetry copies count once.

    Parameters
    ----------
    component : {"both", "real", "imag"}, default: "both"
        Select component digit counts for complex taps. Both sums the real
        and imaginary counts; for real taps it selects the real component.
        These counts are not a complex multiplier hardware-cost model.
    """

    _supports_adaptive_gain = True
    _supports_complex_response = True

    def __init__(self, *, component: Literal["both", "real", "imag"] = "both") -> None:
        self.component = _spt_component(component)

    def expression(
        self,
        problem: pyo.ConcreteModel,
        coefficients: pyo.Var,
        *,
        fractional_bits: int | None = None,
        **kwargs: object,
    ) -> NumericValue:
        r"""
        Build this objective cost and its auxiliary model components.

        Parameters
        ----------
        problem : :class:`~pyomo.core.base.PyomoModel.ConcreteModel`
            Model with a ``constraints`` ConstraintList. Auxiliary variables,
            expressions, and constraints are added here as needed.
        coefficients : :class:`~pyomo.core.base.var.Var`
            Coefficient variables.
        fractional_bits : :class:`int`, optional
            Number of fractional bits for fixed-point coefficients.
            If not provided, continuous (floating-point) coefficients are used.
        **kwargs : :class:`object`
            Additional designer context, following :meth:`Objective.expression`.

        Returns
        -------
        :class:`~pyomo.core.expr.numeric_expr.NumericValue` or :class:`float`
            Scalar cost, in the units described by :class:`SPTTermObjective`.
        """
        terms = _spt_terms(
            problem,
            _fir_spt_entries(problem, coefficients, fractional_bits, self.component),
        )
        return pyo.quicksum(terms)

    def to_constraint(self, bound: int) -> "Constraint":
        from fird.constraint import SPTTermConstraint  # noqa: PLC0415 -- conversion avoids an import cycle

        return SPTTermConstraint(bound, component=self.component)


class CICDroopLinearObjective(PiecewiseLinearObjective):
    """
    Minimize sampled peak CIC compensation error.

    Parameters
    ----------
    decimation : :class:`int`
        CIC decimation factor.
    stages : :class:`int`
        Number of cascaded integrator-comb stages.
    differential_delay : :class:`int`, optional
        Comb differential delay at the output rate, default one.
    passband, stopband : :class:`tuple` of :class:`float`, optional
        Band endpoints normalized to output Nyquist. Omitted bands are ignored.
    stopband_response : {"compensator", "cascade"}, optional
        Apply the stopband specification to the compensator alone (default)
        or the combined CIC and compensator. The passband always targets
        unity for the DC-normalized, delay-removed cascade.
    passband_weight, stopband_weight : :class:`float`, optional
        Nonnegative weights, default one and zero respectively. A zero weight
        ignores a band and does not impose a bound.
    points : :class:`int`, optional
        Number of equally spaced samples per band, including endpoints.
    fs : :class:`float`, optional
        Local sample rate. Frequency inputs are in Hz when supplied and normalized
        to local Nyquist otherwise. See :doc:`/frequency-units`.
    """

    def __init__(
        self,
        decimation: int,
        stages: int,
        *,
        differential_delay: int = 1,
        passband: tuple[float, float] | None = None,
        stopband: tuple[float, float] | None = None,
        stopband_response: Literal["compensator", "cascade"] = "compensator",
        passband_weight: float = 1,
        stopband_weight: float = 0,
        points: int = 1000,
        fs: float | None = None,
    ) -> None:
        bands = _cic_bands(
            decimation,
            stages,
            differential_delay,
            passband=passband,
            stopband=stopband,
            stopband_response=stopband_response,
            pass_value=passband_weight,
            stop_value=stopband_weight,
            fs=fs,
            objective=True,
        )
        _check_cic_points(points)
        bands = [band for band in bands if band[2] != 0]
        edges, targets, values = zip(*bands, strict=True)
        super().__init__(np.ravel(edges), np.repeat(targets, 2), values, points)
        _configure_sampled_cic(
            self, decimation, stages, differential_delay, stopband_response
        )
        self._fs = fs


class _CICQuadraticMetric(PiecewiseQuadraticObjective):
    def __init__(
        self,
        bands: Sequence[tuple[tuple[float, float], int, float]],
        response: Callable[[np.ndarray | float], np.ndarray | float],
        stopband_response: Literal["compensator", "cascade"],
        fs: float | None,
    ) -> None:
        edges, targets, weights = zip(*bands, strict=True)
        self._cic_response = response
        self._cascade_stopband = stopband_response == "cascade"
        # Band validation already normalized the edges to output Nyquist.
        super().__init__(np.ravel(edges), targets, weights)
        self._fs = fs

    def _band_moments(
        self,
        rates: np.ndarray,
        lower: float,
        upper: float,
        desired: np.ndarray,
        weights: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        if desired[0] == 0 and not self._cascade_stopband:
            return super()._band_moments(rates, lower, upper, desired, weights)

        def integrand(f: float) -> np.ndarray:
            cic = self._cic_response(f)
            kernel = np.exp(1j * rates * f) * cic
            return np.stack((kernel * cic, kernel))

        gram, cross = _quad_vec(integrand, lower, upper)[0] * weights[0]
        return (
            gram.real,
            cross * desired[0],
            (upper - lower) * weights[0] * desired[0] ** 2,
        )


class CICDroopQuadraticObjective(_CICQuadraticMetric):
    """
    Minimize integrated squared CIC compensation error.

    Parameters
    ----------
    decimation : :class:`int`
        CIC decimation factor.
    stages : :class:`int`
        Number of cascaded integrator-comb stages.
    differential_delay : :class:`int`, optional
        Comb differential delay at the output rate, default one.
    passband, stopband : :class:`tuple` of :class:`float`, optional
        Band endpoints normalized to output Nyquist. Omitted bands are ignored.
    stopband_response : {"compensator", "cascade"}, optional
        Apply the stopband specification to the compensator alone (default)
        or the combined CIC and compensator. The passband always targets
        unity for the DC-normalized, delay-removed cascade.
    passband_weight, stopband_weight : :class:`float`, optional
        Nonnegative weights, default one and zero respectively. A zero weight
        ignores a band and does not impose a bound.
    fs : :class:`float`, optional
        Local sample rate. Frequency inputs are in Hz when supplied and normalized
        to local Nyquist otherwise. See :doc:`/frequency-units`.
    """

    def __init__(
        self,
        decimation: int,
        stages: int,
        *,
        differential_delay: int = 1,
        passband: tuple[float, float] | None = None,
        stopband: tuple[float, float] | None = None,
        stopband_response: Literal["compensator", "cascade"] = "compensator",
        passband_weight: float = 1,
        stopband_weight: float = 0,
        fs: float | None = None,
    ) -> None:
        bands = _cic_bands(
            decimation,
            stages,
            differential_delay,
            passband=passband,
            stopband=stopband,
            stopband_response=stopband_response,
            pass_value=passband_weight,
            stop_value=stopband_weight,
            fs=fs,
            objective=True,
        )
        response = _partial(_cic_response, decimation, stages, differential_delay)
        super().__init__(bands, response, stopband_response, fs)


class StepResponseObjective(Objective):
    r"""
    Minimize the maximum weighted absolute unit-step tracking error.

    Parameters
    ----------
    samples : 1D :obj:`~numpy.typing.ArrayLike`
        Nonnegative integer output samples, in causal order of the realized
        response (including period and any real cascade).
    desired_values : :obj:`~numpy.typing.ArrayLike`
        Finite desired step amplitudes broadcasting to the samples.
    weights : :obj:`~numpy.typing.ArrayLike`, default: 1
        Finite positive amplitude-error weights broadcasting to the samples.

    Notes
    -----
    For real FIR taps and a fixed gain :math:`g`, minimize
    :math:`\max_i w_i\left|\frac{s_{k_i}}{g}-d_i\right|`, where
    :math:`s_k` is the cumulative sum of the realized impulse response.
    """

    _supports_complex_response = True  # Unsymmetric real FIRs also use this path.

    def __init__(
        self,
        samples: npt.ArrayLike,
        desired_values: npt.ArrayLike,
        weights: npt.ArrayLike = 1,
    ) -> None:
        self.samples = _step_indices(samples)
        self.desired_values = _step_values(desired_values, self.samples)
        self.weights = _step_values(weights, self.samples)
        if np.any(self.weights <= 0):
            raise ValueError("step weights must be positive")

    def expression(
        self, problem: pyo.ConcreteModel, coefficients: pyo.Var, **kwargs: object
    ) -> NumericValue:
        """
        Build a linear peak-error epigraph.

        Parameters
        ----------
        problem : :class:`~pyomo.core.base.PyomoModel.ConcreteModel`
            Model containing the realized tap expressions.
        coefficients : :class:`~pyomo.core.base.var.Var`
            Independent FIR variables underlying the realized taps.
        **kwargs : :class:`object`
            Additional designer context.

        Returns
        -------
        :class:`~pyomo.core.expr.numeric_expr.NumericValue`
            Peak weighted amplitude error.
        """
        peak = _error_epigraph(problem, "step_error", pyo.NonNegativeReals)
        for step, target, weight in zip(
            _step_response(problem, self.samples),
            self.desired_values,
            self.weights,
            strict=True,
        ):
            error = weight * (step - target)
            problem.constraints.add(peak >= error)
            problem.constraints.add(peak >= -error)
        return peak

    def to_constraint(self, bound: float) -> "StepResponseConstraint":
        """
        Convert a peak error tolerance to pointwise step bounds.

        Parameters
        ----------
        bound : :class:`float`
            Finite nonnegative bound on the weighted peak error.

        Returns
        -------
        :class:`~fird.constraint.StepResponseConstraint`
            Equivalent sampled step envelope.
        """
        from fird.constraint import StepResponseConstraint  # noqa: PLC0415

        if not np.isfinite(bound) or bound < 0:
            raise ValueError("bound must be finite and nonnegative")
        radius = bound / self.weights
        return StepResponseConstraint(
            self.samples,
            lower=self.desired_values - radius,
            upper=self.desired_values + radius,
        )

    def plot(self, ax: "Axes | None" = None, **kwargs: object) -> None:
        """
        Mark desired step amplitudes at design samples.

        Parameters
        ----------
        ax : :class:`~matplotlib.axes.Axes`, optional
            Destination axes. Defaults to the current axes.
        **kwargs : :class:`object`
            Matplotlib line properties.
        """
        _plot_axes(ax).plot(self.samples, self.desired_values, ".", **kwargs)
