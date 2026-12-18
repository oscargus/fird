from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from copy import deepcopy as _deepcopy
from functools import partial as _partial
from numbers import Integral, Real
from typing import TYPE_CHECKING, Literal, TypeVar

import numpy as np
import numpy.typing as npt
import pyomo.environ as pyo

from fird._adder_graph import _fir_sharing_adders
from fird._cascade import _require_fir_cascade
from fird._cic import (
    _check_cic_points,
    _cic_bands,
    _cic_response,
    _configure_sampled_cic,
)
from fird._complexity import (
    _complexity_bound,
    _complexity_weights,
    _CountMode,
    _fir_complexity,
)
from fird._frequency import _UNSET, _FrequencySpec, _nyquist, _PlotRate
from fird._group_delay import _delay_limit, _GroupDelaySpec
from fird._magnitude import (
    _MagnitudeSpecification,
    _piecewise_magnitude_samples,
    _power_rows,
)
from fird._plot import _plot_axes, _plot_nyquist
from fird._response import (
    _complex_parts,
    _DelayTarget,
    _DerivativeTarget,
    _diagonal_quadratic,
    _differentiator_samples,
    _FIRPeakErrorSpecification,
    _fractional_delay_samples,
    _sampled_fir_basis,
)
from fird._specification import (
    ResponseFunction,
    _band_point_counts,
    _BandTarget,
    _FunctionTarget,
    _linear_band_pairs,
    _real_array,
    _SampledAmplitudeTarget,
)
from fird._spt import _fir_spt_entries, _spt_component, _spt_limits, _term_limit
from fird._step import _step_indices, _step_response, _step_values
from fird.sharing import SharingConfig
from fird.symmetry import Symmetry, _amplitude_symmetry, _FIRSymmetry
from fird.util import _plot_mag

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from fird.objective import (
        ChromaticDispersionObjective,
        HammingDistanceObjective,
        L1CoefficientsObjective,
        L2CoefficientsObjective,
        LinearObjective,
        Objective,
        PiecewiseFunctionObjective,
        PiecewiseLinearObjective,
        PiecewiseLinearPowerLeastSquaresObjective,
        PiecewiseQuadraticObjective,
        PowerLeastSquaresObjective,
        RaisedCosineLeastSquaresObjective,
        RaisedCosineLinearObjective,
        RaisedCosineQuadraticObjective,
        ResponseLeastSquaresObjective,
        RootRaisedCosineQuadraticObjective,
        SharingObjective,
    )

    _SquaredErrorObjective = (
        PiecewiseQuadraticObjective
        | PowerLeastSquaresObjective
        | ResponseLeastSquaresObjective
        | ChromaticDispersionObjective
    )


class Constraint(_FrequencySpec, ABC):
    """
    Abstract base class for FIR filter design constraint.
    """

    _need_Linf: bool = False
    _need_L1: bool = False
    _supports_complex_response: bool = False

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
        symmetry: _FIRSymmetry = Symmetry.EVEN,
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
        """

    def to_objective(
        self,
    ) -> "Objective":
        """
        Convert constraint to objective.

        Returns
        -------
        :class:`~fird.objective.Objective`

        Raises
        ------
        TypeError
           Not all constraints can be converted to objectives.
        """
        raise TypeError(f"Cannot convert {type(self).__name__} to Objective")


class GroupDelayBoundsConstraint(_GroupDelaySpec, Constraint):
    """
    Bound sampled group delay in output samples.

    Parameters
    ----------
    frequencies : 1D :obj:`~numpy.typing.ArrayLike`
        Nonempty design grid in the units of ``fs``, including negative frequencies if needed.
    lower, upper : :obj:`~numpy.typing.ArrayLike`
        Finite lower and upper delays in samples, broadcast to the grid.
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
    Ordinary and total constraints include the known cascade. Use
    ``designed_constraints`` to bound the FIR alone. See :ref:`fir-group-delay`.
    """

    def __init__(
        self,
        frequencies: npt.ArrayLike,
        lower: npt.ArrayLike,
        upper: npt.ArrayLike,
        *,
        min_magnitude: float = 0.01,
        free_offset: bool = False,
        reference_frequency: float | None = None,
        fs: float | None = None,
    ) -> None:
        super().__init__(
            frequencies, min_magnitude, free_offset, reference_frequency, fs=fs
        )
        self.lower = self._values(lower, "lower")
        self.upper = self._values(upper, "upper")
        if np.any(self.lower > self.upper):
            raise ValueError("lower delay must not exceed upper delay")

    def add_to_problem(
        self, problem: pyo.ConcreteModel, coefficients: pyo.Var, **kwargs: object
    ) -> None:
        # Docstring inherited.
        self._bind(problem, self.lower, self.upper)

    def to_objective(self) -> "Objective":
        """Minimize delay error about interval midpoints with relative tolerances."""
        from fird.objective import GroupDelayMinimaxObjective  # noqa: PLC0415

        radius = self.upper / 2 - self.lower / 2
        if radius.max() > 0 and np.any(radius == 0):
            raise ValueError(
                "keep exact delays as separate constraints when converting mixed tolerances"
            )
        weights = radius.max() / radius if radius.max() > 0 else 1
        return GroupDelayMinimaxObjective(
            self.frequencies * _nyquist(self.fs),
            self.lower / 2 + self.upper / 2,
            weights,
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
        grid = self.frequencies * nyquist
        (line,) = ax.plot(grid, self.lower, ".", **kwargs)
        upper_style = {**kwargs, "label": "_nolegend_"}
        if "c" not in upper_style:
            upper_style.setdefault("color", line.get_color())
        ax.plot(grid, self.upper, ".", **upper_style)


class GroupDelayRippleConstraint(GroupDelayBoundsConstraint):
    """
    Limit peak-to-peak delay ripple after subtracting a specified profile.

    Parameters
    ----------
    frequencies : 1D :obj:`~numpy.typing.ArrayLike`
        Nonempty design grid in the units of ``fs``, including negative frequencies if needed.
    max_peak_to_peak : :class:`float`
        Maximum difference between any two sampled delay residuals, in samples.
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
    The absolute latency is free. The plotted envelope shows half the allowed
    peak-to-peak variation on either side of the profile before fitting the offset.
    """

    def __init__(
        self,
        frequencies: npt.ArrayLike,
        max_peak_to_peak: float,
        *,
        desired_delay: npt.ArrayLike = 0,
        min_magnitude: float = 0.01,
        fs: float | None = None,
    ) -> None:
        self.max_peak_to_peak = _delay_limit(max_peak_to_peak, "max_peak_to_peak")
        profile = _real_array(desired_delay, "desired_delay")
        super().__init__(
            frequencies,
            profile - self.max_peak_to_peak / 2,
            profile + self.max_peak_to_peak / 2,
            min_magnitude=min_magnitude,
            free_offset=True,
            fs=fs,
        )
        self.desired_delay = self._values(profile, "desired_delay")

    def to_objective(self) -> "Objective":
        """Minimize the peak-to-peak residual in the same units as the bound."""
        from fird.objective import GroupDelayRippleObjective  # noqa: PLC0415

        return GroupDelayRippleObjective(
            self.frequencies * _nyquist(self.fs),
            self.desired_delay,
            min_magnitude=self.min_magnitude,
            fs=self.fs,
        )


class MagnitudeBoundsConstraint(_MagnitudeSpecification, Constraint):
    r"""
    Bound sampled magnitude without imposing a desired phase.

    Parameters
    ----------
    frequencies : 1D :obj:`~numpy.typing.ArrayLike`
        Finite frequencies in the units of ``fs``; normalized range :math:`\left[-1,1\right]`.
    lower : :obj:`~numpy.typing.ArrayLike` or :class:`~collections.abc.Callable`, default: 0
        Finite nonnegative lower magnitudes broadcasting to the grid.
    upper : :obj:`~numpy.typing.ArrayLike` or :class:`~collections.abc.Callable`
        Finite nonnegative upper magnitudes, no smaller than lower magnitudes.
        Callables receive the frequency array.
    fs : :class:`float`, optional
        Local sample rate. Frequency inputs are in Hz when supplied and normalized
        to local Nyquist otherwise. See :doc:`/frequency-units`.

    Notes
    -----
    Imposes :math:`L_i\leq\left|\frac{H\left(f_i\right)}{g}\right|\leq U_i` at supplied points only.
    In a magnitude phase mode this bounds autocorrelation power; see
    :ref:`ref-wu1998`, equations (1.3) and (1.6). With ordinary FIR taps and
    fixed gain it bounds squared complex magnitude directly. A positive lower
    magnitude is generally nonconvex in the taps.
    """

    _supports_complex_response = True

    def plot(
        self,
        ax: "Axes | None" = None,
        *,
        fs: _PlotRate = _UNSET,
        plot_db: bool = False,
        **kwargs: object,
    ) -> None:
        r"""
        Plot lower and upper magnitude limits at design samples.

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
        for values, color, label in (
            (self.lower, "b", "Lower magnitude"),
            (self.upper, "r", "Upper magnitude"),
        ):
            options = {"label": label, **kwargs}
            if "c" not in options:
                options.setdefault("color", color)
            self._plot_curve(ax, _plot_mag(values, False, plot_db), nyquist, options)

    def __init__(
        self,
        frequencies: npt.ArrayLike,
        *,
        lower: npt.ArrayLike | Callable = 0,
        upper: npt.ArrayLike | Callable,
        fs: float | None = None,
    ) -> None:
        super().__init__(frequencies, 0, fs=fs)
        self.lower = self._values(lower, "lower")
        self.upper = self._values(upper, "upper")
        if np.any(self.lower > self.upper):
            raise ValueError("lower magnitude must not exceed upper magnitude")
        for limit in (self.lower, self.upper):
            with np.errstate(over="ignore", under="ignore"):
                power = np.square(limit)
            if not np.all(np.isfinite(power)) or np.any((limit > 0) & (power == 0)):
                raise ValueError("squared magnitude bounds must be representable")

    def add_to_problem(
        self, problem: pyo.ConcreteModel, coefficients: pyo.Var, **kwargs: object
    ) -> None:
        """
        Bound sampled power in an autocorrelation or direct-tap FIR model.

        Parameters
        ----------
        problem : :class:`~pyomo.core.base.PyomoModel.ConcreteModel`
            Magnitude or direct-tap FIR optimization model.
        coefficients : :class:`~pyomo.core.base.var.Var`
            Autocorrelation or tap variables.
        **kwargs : :class:`object`
            Additional designer context.
        """
        direct_taps = hasattr(problem, "_fir_response")
        if direct_taps:
            components, basis = _sampled_fir_basis(problem, self.frequencies)
            powers = [
                real**2 + imag**2
                for real, imag in (_complex_parts(row, components) for row in basis)
            ]
        else:
            powers = _power_rows(problem, self.frequencies)
        for power, lower, upper in zip(powers, self.lower, self.upper, strict=True):
            if not lower and direct_taps:
                problem.constraints.add((None, power, float(upper**2)))
                continue
            problem.constraints.add(
                pyo.inequality(float(lower**2), power, float(upper**2))
            )


class PiecewiseLinearMagnitudeBoundsConstraint(MagnitudeBoundsConstraint):
    r"""
    Specify lower and upper magnitude masks at band endpoints.

    Parameters
    ----------
    bounds : :class:`~collections.abc.Sequence` of :class:`float`
        Ordered nonoverlapping band endpoint pairs; normalized range :math:`\left[-1,1\right]`. Gaps are unspecified.
    lower : :obj:`~numpy.typing.ArrayLike`, default: 0
        Nonnegative lower magnitudes at endpoints, or a scalar. Interpolation
        is in amplitude before conversion to power constraints.
    upper : :obj:`~numpy.typing.ArrayLike`
        Nonnegative upper magnitudes at endpoints, or a scalar; at least lower.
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
        *,
        lower: npt.ArrayLike = 0,
        upper: npt.ArrayLike,
        points: Sequence[int] | int | None = None,
        fs: float | None = None,
    ) -> None:
        bounds = _real_array(bounds, "bounds") / _nyquist(fs)
        frequencies, lows, _, self._plot_counts = _piecewise_magnitude_samples(
            bounds, lower, None, points
        )
        _, highs, _, _ = _piecewise_magnitude_samples(bounds, upper, None, points)
        super().__init__(frequencies, lower=lows, upper=highs)
        self._fs = fs

    @classmethod
    def _from_samples(
        cls,
        frequencies: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        counts: np.ndarray,
        fs: float | None,
    ) -> "PiecewiseLinearMagnitudeBoundsConstraint":
        # Clipping the lower mask at zero can introduce a kink inside a band.
        # Interpolating just the clipped endpoints would change the constraints.
        mask = cls.__new__(cls)
        MagnitudeBoundsConstraint.__init__(mask, frequencies, lower=lower, upper=upper)
        mask._plot_counts = counts.copy()
        mask._fs = fs
        return mask


class ResponseErrorConstraint(_FIRPeakErrorSpecification, Constraint):
    r"""
    Bound sampled weighted complex FIR response error in amplitude units.

    Parameters
    ----------
    frequencies : 1D :obj:`~numpy.typing.ArrayLike`
        Sample frequencies in the units of ``fs``; normalized range :math:`\left[-1,1\right]`.
    desired_values : :obj:`~numpy.typing.ArrayLike` or :class:`~collections.abc.Callable`
        Complex full-response target broadcasting to the frequency grid.
        A callable receives the grid.
    error_bounds : :obj:`~numpy.typing.ArrayLike`
        Finite nonnegative weighted amplitude bounds broadcasting to the grid.
    weights : :obj:`~numpy.typing.ArrayLike`, default: 1
        Strictly positive amplitude-error weights.
    method : {"quadratic", "linear"}, default: "quadratic"
        Exact circular bounds or a conservative inscribed polygon.
    projection_count : :class:`int`, default: 16
        Number of polygon sides, at least four.
    fs : :class:`float`, optional
        Local sample rate. Frequency inputs are in Hz when supplied and normalized
        to local Nyquist otherwise. See :doc:`/frequency-units`.
    """

    def __init__(
        self,
        frequencies: npt.ArrayLike,
        desired_values: npt.ArrayLike | Callable,
        error_bounds: npt.ArrayLike,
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
        self.error_bounds = self._values(error_bounds, "error_bounds", float)
        if np.any(self.error_bounds < 0):
            raise ValueError("error_bounds must be nonnegative")

    def plot(
        self,
        ax: "Axes | None" = None,
        *,
        fs: _PlotRate = _UNSET,
        component: Literal[
            "real", "imag", "magnitude", "phase", "magnitude_bounds"
        ] = "magnitude",
        **kwargs: object,
    ) -> None:
        r"""
        Plot a target component or the magnitude limits implied by the error bound.

        Parameters
        ----------
        ax : :class:`~matplotlib.axes.Axes`, optional
            Destination axes. Defaults to the current axes.
        fs : :class:`float`, optional
            Omit to use the specification rate; pass None for local Nyquist units
            or a positive sample rate for a physical frequency axis.
        component : {"real", "imag", "magnitude", "phase", "magnitude_bounds"}
            Plot the real part, imaginary part, magnitude (default), or phase
            in radians of the target. "magnitude_bounds" instead plots the
            minimum and maximum magnitudes of each sampled error disk. These
            also bound the inscribed polygon when the linear method is used.
        **kwargs : :class:`dict`
            Additional `Matplotlib line properties
            <https://matplotlib.org/stable/api/_as_gen/matplotlib.lines.Line2D.html>`_.
        """
        ax = _plot_axes(ax)
        if component != "magnitude_bounds":
            super().plot(ax, fs=fs, component=component, **kwargs)
            return
        nyquist = _plot_nyquist(ax, fs, self.fs)
        magnitude = np.abs(self._target_values())
        radius = self.error_bounds / self.weights
        frequencies = self.frequencies * nyquist
        (lower,) = ax.plot(
            frequencies, np.maximum(0, magnitude - radius), ".", **kwargs
        )
        upper_style = {**kwargs, "label": "_nolegend_"}
        if "c" not in upper_style:
            upper_style.setdefault("color", lower.get_color())
        ax.plot(frequencies, magnitude + radius, ".", **upper_style)

    def plot_region(
        self, index: int, *, ax: "Axes | None" = None, **kwargs: object
    ) -> None:
        r"""
        Draw the feasible normalized response at one sample in the complex plane.

        Parameters
        ----------
        index : :class:`int`
            Position in the supplied frequency grid.
        ax : :class:`~matplotlib.axes.Axes`, optional
            Destination axes. Defaults to the current axes.
        **kwargs : :class:`dict`
            Additional `Matplotlib line properties
            <https://matplotlib.org/stable/api/_as_gen/matplotlib.lines.Line2D.html>`_.
        """
        ax = _plot_axes(ax)
        radius = self.error_bounds[index] / self.weights[index]
        if self.method == "linear":
            angles = (
                (2 * np.arange(self.projection_count + 1) + 1)
                * np.pi
                / self.projection_count
            )
        else:
            angles = np.linspace(0, 2 * np.pi, 257)
        boundary = self._target_values()[index] + radius * np.exp(1j * angles)
        if radius == 0:
            kwargs.setdefault("marker", ".")
        ax.plot(boundary.real, boundary.imag, **kwargs)
        ax.set_aspect("equal", adjustable="datalim")

    def add_to_problem(
        self, problem: pyo.ConcreteModel, coefficients: pyo.Var, **kwargs: object
    ) -> None:
        r"""
        Add this constraint and its auxiliary components to the model.

        Parameters
        ----------
        problem : :class:`~pyomo.core.base.PyomoModel.ConcreteModel`
            Model to add constraints to, with a ``constraints`` ConstraintList.
        coefficients : :class:`~pyomo.core.base.var.Var`
            Coefficient variables.
        **kwargs : :class:`object`
            Additional designer context, following :meth:`Constraint.add_to_problem`.
        """
        self._add_peak_bounds(problem, self.error_bounds)

    def _minimax_weights(self) -> np.ndarray:
        largest = self.error_bounds.max()
        if largest == 0:
            return self.weights.copy()
        if np.any(self.error_bounds == 0):
            raise ValueError(
                "Cannot convert mixed zero and positive error bounds; "
                "keep zero-bound equalities as separate constraints"
            )
        # Combine exponents separately: largest / bound can overflow even
        # when multiplying that ratio by the sample weight gives a finite value.
        weight, weight_exp = np.frexp(self.weights)
        bound, bound_exp = np.frexp(self.error_bounds)
        scale, scale_exp = np.frexp(largest)
        with np.errstate(over="ignore"):
            return np.ldexp(
                weight * (scale / bound), weight_exp + scale_exp - bound_exp
            )

    def to_objective(self) -> "Objective":
        """Return a minimax objective preserving the relative error tolerances."""
        from fird.objective import ResponseMinimaxObjective  # noqa: PLC0415 -- avoids an import cycle

        return ResponseMinimaxObjective(
            self.frequencies * _nyquist(self.fs),
            _deepcopy(self.desired_values),
            self._minimax_weights(),
            method=self.method,
            projection_count=self.projection_count,
            fs=self.fs,
        )


class FractionalDelayConstraint(_DelayTarget, ResponseErrorConstraint):
    r"""
    Bound sampled error to a causal fractional-delay response.

    The constraint samples the ideal complex response on a uniform frequency
    grid and bounds the weighted circular error at every sample.

    Parameters
    ----------
    frequency_range : 1D :obj:`~numpy.typing.ArrayLike`
        Increasing frequency endpoints in the units of ``fs``; normalized range
        :math:`\left[-1,1\right]`.
    delay : :class:`float`
        Total causal delay in samples. This may be non-integer.
    error_bound : :obj:`~numpy.typing.ArrayLike`
        Nonnegative weighted amplitude-error bound, broadcast to the sample grid.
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
    :class:`~fird.objective.FractionalDelayObjective`
        Minimize the same sampled response error.

    Notes
    -----
    The target is :math:`D(f)=\exp\left[-j\pi f\tau\right]`. For an order
    :math:`N` centered FIR with fractional offset :math:`\mu`, pass
    ``delay=N / 2 + mu``. The constraint is sampled; check a separate dense
    grid for violations between samples.

    Examples
    --------
    ``FractionalDelayConstraint((-0.9, 0.9), 10.25, 0.02, points=181)``
    """

    def __init__(
        self,
        frequency_range: npt.ArrayLike,
        delay: float,
        error_bound: npt.ArrayLike,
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
            error_bound,
            weights,
            method=method,
            projection_count=projection_count,
        )
        self.frequency_range = frequencies[[0, -1]].copy()
        self.delay = float(delay)
        self.points = int(points)
        self._fs = fs

    def to_objective(self) -> "Objective":
        """Return a matching :class:`~fird.objective.FractionalDelayObjective`."""
        from fird.objective import FractionalDelayObjective  # noqa: PLC0415

        return FractionalDelayObjective(
            self.frequency_range * _nyquist(self.fs),
            self.delay,
            points=self.points,
            weights=self._minimax_weights(),
            method=self.method,
            projection_count=self.projection_count,
            fs=self.fs,
        )


class DifferentiatorConstraint(_DerivativeTarget, ResponseErrorConstraint):
    r"""
    Bound sampled error to a delayed differentiator response.

    The constraint samples the ideal complex response on a uniform frequency
    grid and bounds the weighted circular error at every sample.

    Parameters
    ----------
    frequency_range : 1D :obj:`~numpy.typing.ArrayLike`
        Increasing frequency endpoints in the units of ``fs``; normalized range
        :math:`\left[-1,1\right]`.
    delay : :class:`float`
        Total causal delay in samples. This may be non-integer.
    error_bound : :obj:`~numpy.typing.ArrayLike`
        Nonnegative weighted amplitude-error bound, broadcast to the sample grid.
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
    :class:`~fird.objective.DifferentiatorObjective`
        Minimize the same sampled response error.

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
        error_bound: npt.ArrayLike,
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
            error_bound,
            weights,
            method=method,
            projection_count=projection_count,
        )
        self.frequency_range = frequencies[[0, -1]].copy()
        self.order = float(order)
        self.delay = float(delay)
        self.points = int(points)
        self._fs = fs

    def to_objective(self) -> "Objective":
        """Return a matching :class:`~fird.objective.DifferentiatorObjective`."""
        from fird.objective import DifferentiatorObjective  # noqa: PLC0415

        return DifferentiatorObjective(
            self.frequency_range * _nyquist(self.fs),
            self.delay,
            order=self.order,
            points=self.points,
            weights=self._minimax_weights(),
            method=self.method,
            projection_count=self.projection_count,
            fs=self.fs,
        )


_SquaredBound = TypeVar("_SquaredBound", bound="_SquaredErrorConstraint")


class _SquaredErrorConstraint(Constraint):
    _objective: "_SquaredErrorObjective"

    @staticmethod
    def _checked_bound(bound: float) -> float:
        if not np.isfinite(bound) or bound < 0:
            raise ValueError("bound must be finite and nonnegative")
        return float(bound)

    @classmethod
    def _from_objective(
        cls: type[_SquaredBound],
        objective: "_SquaredErrorObjective",
        bound: float,
        *,
        memo: dict[int, object] | None = None,
    ) -> _SquaredBound:
        constraint = cls.__new__(cls)
        constraint.bound = cls._checked_bound(bound)
        constraint._objective = _deepcopy(objective, memo)
        constraint._fs = objective.fs
        return constraint

    def target_response(self, frequencies: npt.ArrayLike) -> np.ndarray:
        """
        Return the desired response, not the aggregate error bound.

        Parameters
        ----------
        frequencies : 1D :obj:`~numpy.typing.ArrayLike`
            Frequencies normalized to Nyquist.

        Returns
        -------
        :class:`numpy.ndarray`
            Desired response in the supplied frequency order.
        """
        return self._objective.target_response(frequencies)

    def plot(
        self, ax: "Axes | None" = None, *, fs: _PlotRate = _UNSET, **kwargs: object
    ) -> None:
        """
        Plot the target, not the aggregate squared-error bound.

        Parameters
        ----------
        ax : :class:`~matplotlib.axes.Axes`, optional
            Destination axes. Defaults to the current axes.
        fs : :class:`float`, optional
            Omit to use the specification rate, or pass None for local Nyquist units.
        **kwargs : :class:`dict`
            Plot options forwarded to the corresponding least-squares objective.
        """
        ax = _plot_axes(ax)
        self._objective.plot(ax, fs=fs, **kwargs)


class PowerLeastSquaresConstraint(_SquaredErrorConstraint):
    r"""
    Bound the weighted sum of squared power-response errors.

    Parameters
    ----------
    frequencies : 1D :obj:`~numpy.typing.ArrayLike`
        Frequencies in the units of ``fs``; normalized range :math:`\left[-1,1\right]`.
    desired_values : :obj:`~numpy.typing.ArrayLike` or :class:`~collections.abc.Callable`
        Nonnegative desired powers broadcasting to the grid, or a callable
        receiving the frequency array. Supply power, not amplitude.
    bound : :class:`float`
        Finite nonnegative upper bound on the sum over all samples.
    weights : :obj:`~numpy.typing.ArrayLike` or :class:`~collections.abc.Callable`, default: 1
        Positive error weights broadcasting to the grid, or a callable
        receiving the frequency array.
    fs : :class:`float`, optional
        Local sample rate in Hz. Omit for frequencies normalized to Nyquist.

    Notes
    -----
    In a magnitude phase mode, impose
    :math:`\sum_i W_i\left(\left|\frac{H(f_i)}{g}\right|^2-P_i\right)^2\leq B`.
    This is a quadratic inequality in the normalized autocorrelations, not
    a pointwise magnitude mask. See :class:`~fird.objective.PowerLeastSquaresObjective`.
    """

    _objective: "PowerLeastSquaresObjective"

    def __init__(
        self,
        frequencies: npt.ArrayLike,
        desired_values: npt.ArrayLike | Callable,
        bound: float,
        weights: npt.ArrayLike | Callable = 1,
        *,
        fs: float | None = None,
    ) -> None:
        from fird.objective import PowerLeastSquaresObjective  # noqa: PLC0415

        self.bound = self._checked_bound(bound)
        self._objective = PowerLeastSquaresObjective(
            frequencies, desired_values, weights, fs=fs
        )
        self._fs = fs

    def add_to_problem(
        self, problem: pyo.ConcreteModel, coefficients: pyo.Var, **kwargs: object
    ) -> None:
        """
        Limit the sampled power error in an autocorrelation model.

        Parameters
        ----------
        problem : :class:`~pyomo.core.base.PyomoModel.ConcreteModel`
            Magnitude model with normalized autocorrelation variables.
        coefficients : :class:`~pyomo.core.base.var.Var`
            Autocorrelation variables.
        **kwargs : :class:`object`
            Additional designer context.
        """
        error = self._objective.expression(problem, coefficients, **kwargs)
        problem.constraints.add(error <= self.bound)

    def to_objective(self) -> "PowerLeastSquaresObjective":
        """Return an independent objective with the same power samples and weights."""
        return _deepcopy(self._objective, self._objective._callable_memo())


class PiecewiseLinearPowerLeastSquaresConstraint(PowerLeastSquaresConstraint):
    """
    Limit the sum of squared power errors across linearly interpolated bands.

    Parameters
    ----------
    bounds : :class:`~collections.abc.Sequence` of :class:`float`
        Ordered nonoverlapping band endpoint pairs in the units of ``fs``.
    desired_values : :obj:`~numpy.typing.ArrayLike`
        Nonnegative powers at each endpoint or a scalar for all endpoints.
    bound : :class:`float`
        Finite nonnegative limit shared by the sum over all bands.
    weights : :obj:`~numpy.typing.ArrayLike`, optional
        Positive weight per band, defaulting to one.
    points : :class:`int` or :class:`~collections.abc.Sequence` of :class:`int`, optional
        Sample counts including endpoints, shared or per band. Default 100.
    fs : :class:`float`, optional
        Local sample rate in Hz. Omit for frequencies normalized to Nyquist.

    Notes
    -----
    Interpolation is in power. Gaps contribute no error and shared endpoints
    contribute twice, as in :class:`~fird.objective.PiecewiseLinearPowerLeastSquaresObjective`.
    Requires a magnitude phase mode.
    """

    _objective: "PiecewiseLinearPowerLeastSquaresObjective"

    def __init__(
        self,
        bounds: Sequence[float],
        desired_values: npt.ArrayLike,
        bound: float,
        weights: npt.ArrayLike | None = None,
        points: Sequence[int] | int | None = None,
        *,
        fs: float | None = None,
    ) -> None:
        from fird.objective import PiecewiseLinearPowerLeastSquaresObjective  # noqa: PLC0415

        self.bound = self._checked_bound(bound)
        self._objective = PiecewiseLinearPowerLeastSquaresObjective(
            bounds, desired_values, weights, points, fs=fs
        )
        self._fs = fs

    def to_objective(self) -> "PiecewiseLinearPowerLeastSquaresObjective":
        """Return an independent objective preserving all power bands and samples."""
        return _deepcopy(self._objective)


class ResponseLeastSquaresConstraint(_SquaredErrorConstraint):
    r"""
    Bound the sampled sum of weighted squared complex FIR response errors.

    Parameters
    ----------
    frequencies : 1D :obj:`~numpy.typing.ArrayLike`
        Sample frequencies in the units of ``fs``; normalized range :math:`\left[-1,1\right]`.
    desired_values : :obj:`~numpy.typing.ArrayLike` or :class:`~collections.abc.Callable`
        Complex full-response target, as for :class:`~fird.objective.ResponseLeastSquaresObjective`.
    bound : :class:`float`
        Finite nonnegative bound in squared-error units.
    weights : :obj:`~numpy.typing.ArrayLike`, default: 1
        Strictly positive energy weights, entering the sum once.
    fs : :class:`float`, optional
        Local sample rate. Frequency inputs are in Hz when supplied and normalized
        to local Nyquist otherwise. See :doc:`/frequency-units`.
    """

    _supports_complex_response = True
    _objective: "ResponseLeastSquaresObjective | ChromaticDispersionObjective"

    def __init__(
        self,
        frequencies: npt.ArrayLike,
        desired_values: npt.ArrayLike | Callable,
        bound: float,
        weights: npt.ArrayLike = 1,
        *,
        fs: float | None = None,
    ) -> None:
        from fird.objective import ResponseLeastSquaresObjective  # noqa: PLC0415 -- avoids an import cycle

        self.bound = self._checked_bound(bound)
        self._objective = ResponseLeastSquaresObjective(
            frequencies,
            desired_values,
            weights,
            fs=fs,
        )
        self._fs = fs

    def add_to_problem(
        self, problem: pyo.ConcreteModel, coefficients: pyo.Var, **kwargs: object
    ) -> None:
        r"""
        Add this constraint and its auxiliary components to the model.

        Parameters
        ----------
        problem : :class:`~pyomo.core.base.PyomoModel.ConcreteModel`
            Model to add constraints to, with a ``constraints`` ConstraintList.
        coefficients : :class:`~pyomo.core.base.var.Var`
            Coefficient variables.
        **kwargs : :class:`object`
            Additional designer context, following :meth:`Constraint.add_to_problem`.
        """
        problem.constraints.add(
            pyo.inequality(
                None,
                _diagonal_quadratic(
                    problem, self._objective.expression(problem, coefficients, **kwargs)
                ),
                self.bound,
            )
        )

    def to_objective(self) -> "Objective":
        """Return an independent least-squares objective with the same metric."""
        return _deepcopy(self._objective)


class RaisedCosineLeastSquaresConstraint(ResponseLeastSquaresConstraint):
    r"""
    Bound the sampled weighted squared error against a delayed raised cosine.

    The bound applies to the sum over design frequencies, not to each sample
    separately. The target and cascade conventions match
    :class:`~fird.objective.RaisedCosineLeastSquaresObjective`.

    Parameters
    ----------
    rolloff : :class:`float`
        Excess bandwidth in :math:`\left[0,1\right]`.
    frequencies : 1D :obj:`~numpy.typing.ArrayLike`
        Design frequencies in the units of ``fs``; normalized range :math:`\left[-1,1\right]`.
    bound : :class:`float`
        Finite nonnegative upper bound in squared-error units.
    sps : :class:`int`, default: 2
        Positive samples per symbol.
    delay : :class:`float`, default: 0
        Desired group delay in fast-clock samples, including any cascade.
    amplitude : :class:`float`, default: 1
        Desired passband amplitude.
    weights : :obj:`~numpy.typing.ArrayLike`, default: 1
        Positive squared-error weights broadcasting to the design grid.
    fs : :class:`float`, optional
        Local sample rate. Frequency inputs are in Hz when supplied and normalized
        to local Nyquist otherwise. See :doc:`/frequency-units`.
    """

    _objective: "RaisedCosineLeastSquaresObjective"

    def __init__(
        self,
        rolloff: float,
        frequencies: npt.ArrayLike,
        bound: float,
        *,
        sps: int = 2,
        delay: float = 0,
        amplitude: float = 1,
        weights: npt.ArrayLike = 1,
        fs: float | None = None,
    ) -> None:
        from fird.objective import RaisedCosineLeastSquaresObjective  # noqa: PLC0415

        self.bound = self._checked_bound(bound)
        self._objective = RaisedCosineLeastSquaresObjective(
            rolloff,
            frequencies,
            sps=sps,
            delay=delay,
            amplitude=amplitude,
            weights=weights,
            fs=fs,
        )
        self._fs = fs

    def to_objective(self) -> "RaisedCosineLeastSquaresObjective":
        """Return an independent raised-cosine objective with the same metric."""
        return _deepcopy(self._objective)


class ChromaticDispersionConstraint(ResponseLeastSquaresConstraint):
    r"""
    Bound the analytic chromatic-dispersion squared error, plus regularization.

    Parameters
    ----------
    dispersion : :class:`float`
        Signed dimensionless K, as for :class:`~fird.objective.ChromaticDispersionObjective`.
    bounds : :class:`tuple` of :class:`float`
        Integration frequencies in the units of ``fs``; normalized range :math:`\left[-1,1\right]`.
    bound : :class:`float`
        Finite nonnegative bound in integrated squared-error units.
    delay : :class:`float`, optional
        Target delay in samples; defaults to half the physical filter order.
    regularization : :class:`float`, default: 0
        Nonnegative normalized full-tap energy penalty, included in the bound.
    fs : :class:`float`, optional
        Local sample rate. Frequency inputs are in Hz when supplied and normalized
        to local Nyquist otherwise. See :doc:`/frequency-units`.
    """

    _objective: "ChromaticDispersionObjective"

    def target_response(
        self, frequencies: npt.ArrayLike, *, physical_order: int | None = None
    ) -> np.ndarray:
        """
        Return the desired response, not the aggregate error bound.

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
        return self._objective.target_response(
            frequencies, physical_order=physical_order
        )

    def __init__(
        self,
        dispersion: float,
        bounds: npt.ArrayLike,
        bound: float,
        *,
        delay: float | None = None,
        regularization: float = 0,
        fs: float | None = None,
    ) -> None:
        from fird.objective import ChromaticDispersionObjective  # noqa: PLC0415 -- avoids an import cycle

        self.bound = self._checked_bound(bound)
        self._objective = ChromaticDispersionObjective(
            dispersion,
            bounds,
            delay=delay,
            regularization=regularization,
            fs=fs,
        )
        self._fs = fs

    def to_objective(self) -> "Objective":
        """Return an independent analytic chromatic-dispersion objective."""
        return _deepcopy(self._objective)


class FlatnessConstraint(Constraint):
    r"""
    Set successive derivatives of the real zero-phase FIR amplitude to zero.

    Impose :math:`H_R^{\left(k\right)}\left(f_0\right)=0` for :math:`k=1,\ldots,r`, where
    ``frequency`` is :math:`f_0` and ``order`` is :math:`r`. These are exact
    linear equalities (subject to solver feasibility tolerances), with no
    error variable. The response value itself is unconstrained; use a separate
    :class:`LinearConstraint` with zero deviation to prescribe it.

    Parameters
    ----------
    frequency : :class:`float`
        Frequency in the units of ``fs``; normalized range :math:`\left[0,1\right]`.
    order : :class:`int`
        Positive highest derivative order. All lower positive orders are
        included, even when some vanish automatically by symmetry.
    fs : :class:`float`, optional
        Local sample rate. Frequency inputs are in Hz when supplied and normalized
        to local Nyquist otherwise. See :doc:`/frequency-units`.

    Notes
    -----
    Flatness refers to the signed real amplitude used by
    :class:`LinearConstraint`, not the complex frequency response or its phase.
    Supports all four linear-phase FIR types, ``period``, fixed-point
    coefficients, and fixed or adaptive gain. Common nonzero derivative and
    coefficient scale factors are removed from each homogeneous equality.
    With a cascade, specify stage or product flatness explicitly using
    :ref:`fir-constraint-scope`. This constraint cannot be converted to an
    objective; penalizing derivative residuals would be a different, soft
    specification.
    """

    __slots__ = {
        "frequency": r"Frequency normalized to Nyquist, in :math:`\left[0,1\right]`.",
        "order": "Highest derivative order constrained to zero.",
    }

    def __init__(
        self, frequency: float, order: int, *, fs: float | None = None
    ) -> None:
        self._fs = fs
        if (
            not isinstance(frequency, Real)
            or not np.isfinite(frequency)
            or not 0 <= frequency <= _nyquist(fs)
        ):
            raise ValueError("frequency must be finite and in [0, 1]")
        if isinstance(order, bool) or not isinstance(order, Integral) or order < 1:
            raise ValueError("order must be a positive integer")
        self.frequency = float(frequency) / _nyquist(fs)
        self.order = int(order)

    def add_to_problem(
        self,
        problem: pyo.ConcreteModel,
        coefficients: pyo.Var,
        *,
        odd_order: bool = True,
        symmetry: _FIRSymmetry = Symmetry.EVEN,
        cascade_filter: npt.ArrayLike | None = None,
        period: int = 1,
        **kwargs: object,
    ) -> None:
        r"""
        Add this constraint and its auxiliary components to the model.

        Parameters
        ----------
        problem : :class:`~pyomo.core.base.PyomoModel.ConcreteModel`
            Model to add constraints to, with a ``constraints`` ConstraintList.
        coefficients : :class:`~pyomo.core.base.var.Var`
            Coefficient variables.
        odd_order : :class:`bool`, default: True
            If the filter order is odd or even.
        symmetry : :class:`~fird.symmetry.Symmetry` or {"even", "odd"}, default: "even"
            Tap symmetry of the linear-phase filter.
        cascade_filter : 1D :obj:`~numpy.typing.ArrayLike`, optional
            The optional filter in cascade with the designed.
        period : :class:`int`, default: 1
            The period of the designed filter in relation to the specification.
        **kwargs : :class:`object`
            Additional designer context, following :meth:`Constraint.add_to_problem`.
        """
        if cascade_filter is not None:
            raise ValueError("FlatnessConstraint does not support cascade filters")
        symmetry = _amplitude_symmetry(symmetry)
        indices = np.asarray(list(coefficients), dtype=float)
        positions = indices + 0.5 if odd_order else indices
        largest_position = np.max(positions, initial=0)
        if largest_position == 0:
            return  # A constant response has no nonzero derivatives.
        for derivative in range(1, self.order + 1):
            # cos(x)^(k) = cos(x + k*pi/2), and likewise for sin.
            # Drop the common (pi * period * largest_position)**k factor.
            cycles = positions * period * self.frequency + derivative / 2
            if symmetry is Symmetry.EVEN:
                trig = np.cos(np.pi * cycles)
                structural_zeros = np.remainder(cycles, 1) == 0.5
            else:
                trig = np.sin(np.pi * cycles)
                structural_zeros = np.remainder(cycles, 1) == 0
            # Avoid spurious rows from roundoff in sin(n*pi) or cos((n+.5)*pi).
            trig[structural_zeros] = 0
            basis = (positions / largest_position) ** derivative * trig
            if not np.any(basis):
                continue
            problem.constraints.add(
                pyo.quicksum(
                    value * coefficient
                    for value, coefficient in zip(
                        basis, coefficients.values(), strict=True
                    )
                    if value != 0
                )
                == 0
            )


class PiecewiseQuadraticConstraint(_SquaredErrorConstraint):
    r"""
    Bound analytically integrated weighted squared FIR response error.

    Impose :math:`J\leq\mathrm{bound}`, where :math:`J` is the integral
    defined by :class:`~fird.objective.PiecewiseQuadraticObjective`. Weights enter once;
    gaps between bands are excluded. This is an integral, not a pointwise
    amplitude bound or an average.

    Parameters
    ----------
    bounds : :class:`~collections.abc.Sequence` of :class:`float`
        Ordered nonoverlapping band endpoint pairs in the units of ``fs``.
    desired_values : :class:`~collections.abc.Sequence` of :class:`float`
        One constant target per band or one value per endpoint for linear
        interpolation within each band.
    bound : :class:`float`
        Finite nonnegative upper bound on the weighted squared-error integral.
    weights : :class:`~collections.abc.Sequence` of :class:`float`, optional
        Nonnegative weights, defaulting to one. One value per band or endpoint.
    fs : :class:`float`, optional
        Local sample rate. Frequency inputs are in Hz when supplied and normalized
        to local Nyquist otherwise. See :doc:`/frequency-units`.

    Notes
    -----
    Uses the objective's analytic formulation, including gain, period,
    symmetry, and fixed-point scaling. Only constant-magnitude cascades are
    supported. Nonconstant quadratic constraints select SCIP automatically,
    giving a QCQP for continuous designs or MIQCP with integer variables.
    With adaptive gain, the squared-error bound is relative to the effective
    gain: the homogeneous quadratic error is bounded by ``bound`` times the
    gain multiplier squared. This can produce a nonconvex quadratic constraint.
    """

    _objective: "PiecewiseQuadraticObjective"

    def __init__(
        self,
        bounds: Sequence[float],
        desired_values: Sequence[float],
        bound: float,
        weights: Sequence[float] | None = None,
        *,
        fs: float | None = None,
    ) -> None:
        from fird.objective import PiecewiseQuadraticObjective  # noqa: PLC0415 -- shared formulation avoids an import cycle

        self.bound = self._checked_bound(bound)
        self._objective = PiecewiseQuadraticObjective(
            bounds, desired_values, weights, fs=fs
        )
        self._fs = fs

    def add_to_problem(
        self,
        problem: pyo.ConcreteModel,
        coefficients: pyo.Var,
        **kwargs: object,
    ) -> None:
        r"""
        Add this constraint and its auxiliary components to the model.

        Parameters
        ----------
        problem : :class:`~pyomo.core.base.PyomoModel.ConcreteModel`
            Model to add constraints to, with a ``constraints`` ConstraintList.
        coefficients : :class:`~pyomo.core.base.var.Var`
            Coefficient variables.
        **kwargs : :class:`object`
            Additional designer context, following :meth:`Constraint.add_to_problem`.
        """
        gain_scale = getattr(problem, "GainScale", 1)
        expression = self._objective.expression(
            problem, coefficients, _desired_scale=gain_scale, **kwargs
        )
        if isinstance(gain_scale, int):
            problem.constraints.add(pyo.inequality(None, expression, self.bound))
        else:
            problem.constraints.add(expression <= self.bound * gain_scale**2)

    def to_objective(self) -> "PiecewiseQuadraticObjective":
        """Return an independent objective with the same quadratic specification."""
        return _deepcopy(self._objective)


class RaisedCosineQuadraticConstraint(PiecewiseQuadraticConstraint):
    r"""
    Bound integrated squared error against a raised-cosine amplitude.

    Parameters
    ----------
    rolloff : :class:`float`
        Excess bandwidth in :math:`\left[0,1\right]`.
    bound : :class:`float`
        Finite nonnegative upper bound on the squared-error integral.
    sps : :class:`int`, default: 2
        Positive samples per symbol.
    fs : :class:`float`, optional
        Local sample rate in Hz. Omit for frequencies normalized to Nyquist.

    Notes
    -----
    Uses the analytic integral of :class:`~fird.objective.RaisedCosineQuadraticObjective`,
    not a sum over a frequency grid.
    """

    _objective: "RaisedCosineQuadraticObjective"

    def __init__(
        self, rolloff: float, bound: float, sps: int = 2, *, fs: float | None = None
    ) -> None:
        from fird.objective import RaisedCosineQuadraticObjective  # noqa: PLC0415

        self.bound = self._checked_bound(bound)
        self._objective = RaisedCosineQuadraticObjective(rolloff, sps, fs=fs)
        self._fs = fs

    def to_objective(self) -> "RaisedCosineQuadraticObjective":
        """Return the same analytic raised-cosine metric as an independent objective."""
        return _deepcopy(self._objective)


class RootRaisedCosineQuadraticConstraint(RaisedCosineQuadraticConstraint):
    r"""
    Bound integrated squared error against a root-raised-cosine amplitude.

    Parameters
    ----------
    rolloff : :class:`float`
        Excess bandwidth in :math:`\left[0,1\right]`.
    bound : :class:`float`
        Finite nonnegative upper bound on the squared-error integral.
    sps : :class:`int`, default: 2
        Positive samples per symbol.
    fs : :class:`float`, optional
        Local sample rate in Hz. Omit for frequencies normalized to Nyquist.

    Notes
    -----
    Uses the analytic integral of
    :class:`~fird.objective.RootRaisedCosineQuadraticObjective`.
    """

    _objective: "RootRaisedCosineQuadraticObjective"

    def __init__(
        self, rolloff: float, bound: float, sps: int = 2, *, fs: float | None = None
    ) -> None:
        from fird.objective import RootRaisedCosineQuadraticObjective  # noqa: PLC0415

        self.bound = self._checked_bound(bound)
        self._objective = RootRaisedCosineQuadraticObjective(rolloff, sps, fs=fs)
        self._fs = fs

    def to_objective(self) -> "RootRaisedCosineQuadraticObjective":
        """Return an independent analytic root-raised-cosine objective."""
        return _deepcopy(self._objective)


class FunctionQuadraticConstraint(PiecewiseQuadraticConstraint):
    """
    Bound integrated squared error against callable band targets.

    ``bound`` is finite and nonnegative. All other parameters, interpolation,
    and sampling controls follow :class:`~fird.objective.FunctionQuadraticObjective`.
    This bounds an integral, whereas :class:`PiecewiseFunctionConstraint`
    imposes pointwise amplitude limits at its sampled frequencies.

    Parameters
    ----------
    bounds : :class:`~collections.abc.Sequence` of :class:`float`
        Ordered nonoverlapping band endpoint pairs in the units of ``fs``.
    function : :class:`~collections.abc.Callable` or :class:`~collections.abc.Sequence` of :class:`~collections.abc.Callable`
        One shared callable or one per band, returning ``(desired, weight)``
        or a scalar target with weight one.
    bound : :class:`float`
        Finite nonnegative upper bound on the weighted squared-error integral.
    sample_number : :class:`int` or :class:`~collections.abc.Sequence` of :class:`int`, default: 100
        Samples per band including endpoints, with at least two per band.
        An integer applies to every band; a sequence supplies one per band.
    fs : :class:`float`, optional
        Local sample rate. Frequency inputs are in Hz when supplied and normalized
        to local Nyquist otherwise. See :doc:`/frequency-units`.
    """

    def __init__(
        self,
        bounds: Sequence[float],
        function: ResponseFunction | Sequence[ResponseFunction],
        bound: float,
        sample_number: Sequence[int] | int = 100,
        *,
        fs: float | None = None,
    ) -> None:
        from fird.objective import FunctionQuadraticObjective  # noqa: PLC0415 -- avoids an import cycle

        self.bound = self._checked_bound(bound)
        self._objective = FunctionQuadraticObjective(
            bounds, function, sample_number, fs=fs
        )
        self._fs = fs


class LinearConstraint(_SampledAmplitudeTarget, Constraint):
    r"""
    Bound sampled signed zero-phase amplitude.

    A linear constraint is on the form

    .. math::

        \left|H_R\left(f\right) - D\left(f\right)\right|  \leq \delta\left(f\right)

    where :math:`H_R\left(f\right)` is the gain-normalized signed zero-phase amplitude.
    For antisymmetric filters, the real amplitude is defined by removing both
    the linear phase and the factor :math:`-j` from the frequency response.
    This can be rewritten as

    .. math::

         -\delta\left(f\right) \leq H_R\left(f\right) - D\left(f\right) \leq \delta\left(f\right)

    Frequencies are normalized to Nyquist; angular frequency is :math:`\omega=\pi f`.

    The values are represented as arrays with *frequencies* :math:`= f`,
    *desired_values* :math:`= D\left(f\right)`, and *deviations* :math:`= \delta\left(f\right)`.

    Parameters
    ----------
    frequencies : 1D :obj:`~numpy.typing.ArrayLike`
        Nonempty array of frequencies to constrain.
    desired_values : 1D :obj:`~numpy.typing.ArrayLike`
        One desired signed amplitude per frequency.
    deviations : 1D :obj:`~numpy.typing.ArrayLike`
        One allowed amplitude deviation per frequency. Zero imposes equality.
    fs : :class:`float`, optional
        Local sample rate. Frequency inputs are in Hz when supplied and normalized
        to local Nyquist otherwise. See :doc:`/frequency-units`.

    See Also
    --------
    fird.constraint.PiecewiseLinearConstraint
    fird.constraint.FunctionLinearConstraint
    """

    __slots__ = ("_desired_value_points", "_deviation_points", "_frequencies")

    def __init__(
        self,
        frequencies: npt.ArrayLike,
        desired_values: npt.ArrayLike,
        deviations: npt.ArrayLike,
        *,
        fs: float | None = None,
    ) -> None:
        self._fs = fs
        self._frequencies = _real_array(frequencies, "frequencies").copy() / _nyquist(
            fs
        )
        self._desired_value_points = _real_array(
            desired_values, "desired_values"
        ).copy()
        self._deviation_points = _real_array(deviations, "deviations").copy()
        if self._frequencies.ndim != 1 or not self._frequencies.size:
            raise ValueError("frequencies must be a nonempty 1D array")
        if not (
            self._frequencies.shape
            == self._desired_value_points.shape
            == self._deviation_points.shape
        ):
            raise ValueError(
                "desired_values and deviations must have the same shape as frequencies"
            )

    def add_to_problem(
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
    ) -> None:
        # doc-string inherited
        gain_scale = getattr(problem, "GainScale", 1)
        rows = self._response_rows(
            coefficients,
            odd_order=odd_order,
            symmetry=symmetry,
            period=period,
            gain=gain,
            fractional_bits=fractional_bits,
            cascade_filter=cascade_filter,
        )
        for response, desired, deviation in zip(
            rows, self._desired_value_points, self._deviation_points, strict=True
        ):
            if isinstance(gain_scale, int):
                problem.constraints.add(
                    pyo.inequality(desired - deviation, response, desired + deviation)
                )
            else:
                # Scale both sides, including zero-target stopband tolerances.
                # Separate inequalities keep variable bounds out of ranged rows.
                problem.constraints.add(response >= (desired - deviation) * gain_scale)
                problem.constraints.add(response <= (desired + deviation) * gain_scale)

    def to_objective(self) -> "LinearObjective":
        """
        Convert positive deviations into inversely proportional error weights.

        Returns
        -------
        :class:`~fird.objective.LinearObjective`
            An objective whose largest allowed deviation has weight one.

        Raises
        ------
        ValueError
            Deviations must be finite and positive. Exact equalities must be
            kept as separate constraints.
        """
        from fird.objective import LinearObjective  # noqa: PLC0415

        converted = LinearObjective(
            self._frequencies,
            self._desired_value_points,
            self._largest_deviation() / self._deviation_points,
        )
        self._copy_response_to(converted)
        return converted

    def _largest_deviation(self) -> float:
        if not np.all(np.isfinite(self._deviation_points)) or np.any(
            self._deviation_points <= 0
        ):
            raise ValueError(
                "Conversion to an objective requires finite, positive deviations; "
                "keep zero-deviation equalities as separate constraints"
            )
        return float(np.max(self._deviation_points))

    def plot(
        self,
        ax: "Axes | None" = None,
        *,
        fs: _PlotRate = _UNSET,
        zero_phase: bool = False,
        desired_line: str | None = "g",
        deviation_line: str | None = "r",
        plot_db: bool = False,
    ) -> None:
        r"""
        Plot constraint in Matplotlib Axes.

        Parameters
        ----------
        ax : :class:`~matplotlib.axes.Axes`, optional
            Destination axes. Defaults to the current axes.
        fs : :class:`float`, optional
            Omit to use the specification rate; pass None for local Nyquist units
            or a positive sample rate for a physical frequency axis.
        zero_phase : :class:`bool`, default: False
            If plotting the zero-phase magnitude response, i.e., the magnitude
            can take on negative values, set this to True.
        desired_line : :class:`str` or :obj:`None`, default: 'g'
            Matplotlib line definition string for the desired values. Set to None to not plot desired line.
        deviation_line : :class:`str` or :obj:`None`, default: 'r'
            Matplotlib line definition string for the deviation values. Set to None to not plot deviation line.
        plot_db : :class:`bool`, optional
            If True, plot :math:`20\log_{10}\left|A\left(f\right)\right|` for constraint amplitude :math:`A\left(f\right)`.
        """
        ax = _plot_axes(ax)
        nyquist = _plot_nyquist(ax, fs, self.fs)
        grid = np.atleast_1d(self._frequencies) * nyquist
        targets = np.atleast_1d(self._desired_value_points)
        targets = targets.astype(np.result_type(targets, float), copy=False)
        deviations = np.atleast_1d(self._deviation_points)
        for band in self._band_slices():
            frequencies = grid[band]
            desired = targets[band]
            if desired_line is not None:
                ax.plot(
                    frequencies, _plot_mag(desired, zero_phase, plot_db), desired_line
                )
            if deviation_line is not None:
                deviation = deviations[band]
                if zero_phase and not plot_db:
                    lower, upper = desired - deviation, desired + deviation
                else:
                    magnitude = np.abs(desired)
                    lower = np.maximum(0, magnitude - deviation)
                    upper = magnitude + deviation
                for limit in (lower, upper):
                    ax.plot(
                        frequencies,
                        _plot_mag(limit, zero_phase, plot_db),
                        deviation_line,
                    )


class PiecewiseLinearConstraint(_BandTarget, LinearConstraint):
    r"""
    Bound sampled signed amplitude around piecewise-linear band targets.

    Parameters
    ----------
    bounds : :class:`~collections.abc.Sequence` of :class:`float`
        Band endpoint pairs in the units of ``fs``, for example (normalized)
        ``[0, 0.3, 0.5, 1]``. Gaps between bands are unspecified.
    desired_values : :class:`~collections.abc.Sequence` of :class:`float`
        One signed zero-phase amplitude target per endpoint, with the same
        length as ``bounds``. Targets are linearly interpolated in each band.
        Repeat a target at both endpoints for a constant band target.
    deviations : :class:`~collections.abc.Sequence` of :class:`float`
        One nonnegative absolute amplitude tolerance per band, constant
        throughout that band. Zero imposes equality at the sampled points.
        Targets and deviations use the designer's gain-normalized units.
    points : :class:`int` or :class:`~collections.abc.Sequence` of :class:`int`, optional
        Equally spaced samples per band, including both endpoints; defaults
        to 100. An integer applies to every band; a sequence supplies one
        count per band. Use at least two samples per band.
    fs : :class:`float`, optional
        Local sample rate. Frequency inputs are in Hz when supplied and normalized
        to local Nyquist otherwise. See :doc:`/frequency-units`.

    See Also
    --------
    PiecewiseFunctionConstraint : Sample callable targets and deviations.
    PiecewiseLinearMagnitudeBoundsConstraint : Bound magnitude without a phase target.
    PiecewiseQuadraticConstraint : Bound integrated squared response error.

    Notes
    -----
    Imposes :math:`\left|H_R\left(f_i\right)-D\left(f_i\right)\right|\leq\delta_i`, using the signed
    amplitude convention of :class:`LinearConstraint`. These are sampled
    linear inequalities; they do not guarantee limits between grid points.
    Touching bands retain both endpoint specifications. Plotting draws the
    target and tolerance envelopes separately for each band.

    Conversion with :meth:`to_objective` uses
    inverse-deviation weights and requires strictly positive deviations.
    Keep zero-deviation equalities as separate constraints.

    Examples
    --------
    Specify a passband tolerance of :math:`0.01` and a stopband tolerance of
    :math:`0.001`, leaving the transition unconstrained:

    >>> limits = PiecewiseLinearConstraint(
    ...     [0, 0.3, 0.5, 1], [1, 1, 0, 0], [0.01, 0.001], points=[201, 301]
    ... )
    """

    __slots__ = ("_bound_pairs", "_desired_values_pairs", "_deviations", "_points")

    def __init__(
        self,
        bounds: Sequence[float],
        desired_values: Sequence[float],
        deviations: Sequence[float],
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
        if len(deviations) != number_of_bands:
            raise ValueError(
                f"Length of deviations ({len(deviations)}) must be the same as number of bands ({number_of_bands})"
            )
        self._deviations = _real_array(deviations, "deviations").copy()
        self._points = _band_point_counts(points, number_of_bands)

        self._desired_values_pairs = targets.reshape(number_of_bands, 2).copy()
        super().__init__(*self._generate_values())
        self._fs = fs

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

    def to_objective(self) -> "PiecewiseLinearObjective":
        """
        Convert positive band deviations into inverse-deviation weights.

        Returns
        -------
        :class:`~fird.objective.PiecewiseLinearObjective`
            Objective on the same bands and grids, with weight one for the
            largest deviation.
        """
        from fird.objective import PiecewiseLinearObjective  # noqa: PLC0415

        converted = PiecewiseLinearObjective(
            self._bound_pairs.ravel(),
            self._desired_values_pairs.ravel(),
            self._largest_deviation() / self._deviations,
            self._points,
        )
        self._copy_response_to(converted)
        return converted


class PiecewiseFunctionConstraint(LinearConstraint):
    """
    Impose sampled amplitude limits from bandwise callable specifications.

    Parameters
    ----------
    bounds : :class:`~collections.abc.Sequence` of :class:`float`
        Ordered nonoverlapping band endpoint pairs in the units of ``fs``.
    functions : :class:`~collections.abc.Callable` or :class:`~collections.abc.Sequence` of :class:`~collections.abc.Callable`
        One shared callable or one per band. Each takes a scalar frequency
        and returns ``(desired, deviation)`` or a desired value with deviation
        one. Deviations must be finite and nonnegative; zero imposes equality.
    sample_number : :class:`int` or :class:`~collections.abc.Sequence` of :class:`int`, default: 100
        Number of samples including endpoints. An integer applies to every
        band; a sequence supplies one count per band. Each count must be at
        least two. The spacing in a band is its width divided by the count
        minus one.
    fs : :class:`float`, optional
        Local sample rate. Frequency inputs are in Hz when supplied and normalized
        to local Nyquist otherwise. See :doc:`/frequency-units`.

    Notes
    -----
    Functions are sampled at construction. Limits hold only on that grid;
    increase ``sample_number`` to check a denser grid. Gaps are excluded and
    touching bands keep both endpoint specifications. Plotting and conversion
    to an objective use the stored samples.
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

    def to_objective(self) -> "PiecewiseFunctionObjective":
        """Convert positive deviations to weights on the stored band grids."""
        from fird.objective import PiecewiseFunctionObjective  # noqa: PLC0415

        return PiecewiseFunctionObjective._from_samples(self)

    @classmethod
    def _from_samples(
        cls, source: "LinearObjective", bound: float
    ) -> "PiecewiseFunctionConstraint":
        # Do not call the user's function again, especially at shared endpoints.
        source._check_constraint_bound(bound)
        constraint = cls.__new__(cls)
        LinearConstraint.__init__(
            constraint,
            source._frequencies,
            source._desired_value_points,
            bound / source._weight_points,
        )
        constraint._points = source._points
        constraint._bound_pairs = source._bound_pairs.copy()
        source._copy_response_to(constraint)
        return constraint


class FunctionLinearConstraint(_FunctionTarget, LinearConstraint):
    """
    Bound sampled signed amplitude using one callable across all bands.

    Parameters
    ----------
    bounds : :class:`~collections.abc.Sequence` of :class:`float`
        Band endpoint pairs in the units of ``fs``. Gaps are unspecified.
    function : :class:`~collections.abc.Callable`
        Function receiving a scalar normalized frequency and returning a
        tuple ``(desired, deviation)``. A scalar return value specifies the
        desired amplitude with deviation one. Desired values are signed
        zero-phase amplitudes; deviations are nonnegative absolute tolerances.
        Both use the designer's gain-normalized units. Zero deviation imposes
        equality at the sampled frequency.
    points : :class:`int` or :class:`~collections.abc.Sequence` of :class:`int`, optional
        Equally spaced samples per band, including both endpoints; defaults
        to 100. An integer applies to every band; a sequence supplies one
        count per band. Use at least two samples per band.
    fs : :class:`float`, optional
        Local sample rate. Frequency inputs are in Hz when supplied and normalized
        to local Nyquist otherwise. See :doc:`/frequency-units`.

    See Also
    --------
    LinearConstraint : Signed-amplitude convention and objective conversion.
    PiecewiseFunctionConstraint : Shared or bandwise callable specifications.

    Notes
    -----
    Optimization, plotting, and conversion to an objective use the same
    samples stored at construction. Limits hold only
    at sampled frequencies, and touching bands keep both endpoint samples.
    Conversion to an objective requires strictly positive deviations.

    For separate callables per band and the ``sample_number`` sampling
    parameter, use :class:`PiecewiseFunctionConstraint`. For a bound on an
    integrated squared-error measure, use :class:`FunctionQuadraticConstraint`.

    Examples
    --------
    >>> limits = FunctionLinearConstraint(
    ...     [0, 0.3], lambda f: (1 - f**2, 0.01), points=301
    ... )
    """

    __slots__ = ("_bound_pairs", "_function", "_points")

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

    def to_objective(self) -> "LinearObjective":
        """Convert positive deviations to weights without resampling the callable."""
        from fird.objective import PiecewiseFunctionObjective  # noqa: PLC0415

        return PiecewiseFunctionObjective._from_samples(self)


class RaisedCosineLinearConstraint(FunctionLinearConstraint):
    r"""
    Bound sampled signed-amplitude error against a raised-cosine target.

    Parameters
    ----------
    rolloff : :class:`float`
        Excess bandwidth in :math:`\left[0,1\right]`.
    bound : :class:`float`
        Finite nonnegative absolute tolerance at every design sample.
    sps : :class:`int`, default: 2
        Positive samples per symbol.
    points : :class:`int`, default: 1000
        Uniform sample count from DC to Nyquist inclusive. Use at least two.
    fs : :class:`float`, optional
        Local sample rate in Hz. Omit for frequencies normalized to Nyquist.

    Notes
    -----
    Matches :class:`~fird.objective.RaisedCosineLinearObjective` with unit
    weights. Zero rolloff includes the cutoff in the passband. Limits apply
    only at the design samples.
    """

    def __init__(
        self,
        rolloff: float,
        bound: float,
        sps: int = 2,
        points: int = 1000,
        *,
        fs: float | None = None,
    ) -> None:
        from fird.objective import _cosine_target  # noqa: PLC0415

        _nyquist(fs)
        if not np.isfinite(bound) or bound < 0:
            raise ValueError("bound must be finite and nonnegative")
        super().__init__([0, 1], _cosine_target(rolloff, sps, root=False), points)
        self._deviation_points.fill(bound)
        self._rolloff = rolloff
        self._sps = sps
        self._fs = fs

    def to_objective(self) -> "RaisedCosineLinearObjective":
        """Return the unit-weight raised-cosine objective on the same grid."""
        from fird.objective import RaisedCosineLinearObjective  # noqa: PLC0415

        self._largest_deviation()
        return RaisedCosineLinearObjective(
            self._rolloff, self._sps, len(self._frequencies), fs=self.fs
        )


class MaxNonzeroCoefficientsConstraint(Constraint):
    r"""
    Limit the number of nonzero independent coefficients.

    Enforce :math:`\left\lVert c\right\rVert_0=\sum_i\mathbf{1}_{c_i\ne0}\leq K`,
    where :math:`K` is ``max_nonzero_coefficients``.

    :class:`~fird.designer.FIRDesigner` fixes sparsity indicators from coefficient variable bounds:
    intervals excluding zero always count, and zero intervals never count.
    Remaining indicators use the finite endpoints for their linking bounds.
    Symmetry-related coefficient copies are counted once.

    Parameters
    ----------
    max_nonzero_coefficients : :class:`int`
        Maximum number :math:`K` of nonzero independent coefficients.
    count_mode : {"combined", "separate"}, default: "combined"
        Charge one unit for a complex tap with either component nonzero, or
        one unit per nonzero real or imaginary component.
    """

    __slots__ = {
        "_max_nonzero": "",
        "_objective": None,
    }
    _need_Linf = True
    _supports_complex_response = True

    def __init__(
        self,
        max_nonzero_coefficients: int,
        *,
        count_mode: _CountMode = "combined",
    ) -> None:
        from fird.objective import MaxNonzeroCoefficientsObjective  # noqa: PLC0415 -- conversion avoids an import cycle

        self._objective = MaxNonzeroCoefficientsObjective(count_mode=count_mode)
        self._max_nonzero = max_nonzero_coefficients

    @property
    def count_mode(self) -> _CountMode:
        """How complex tap activity is counted."""
        return self._objective.count_mode

    @count_mode.setter
    def count_mode(self, value: _CountMode) -> None:
        self._objective.count_mode = value

    def add_to_problem(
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
    ) -> None:
        count = self._objective.expression(
            problem,
            coefficients,
            Linf_coefficients=Linf_coefficients,
            fractional_bits=fractional_bits,
        )
        problem.constraints.add(count <= self._max_nonzero)

    def to_objective(self) -> "Objective":
        return _deepcopy(self._objective)


class _WholeFilterMetricConstraint(Constraint):
    _objective: (
        "L1CoefficientsObjective | L2CoefficientsObjective | HammingDistanceObjective"
    )

    @property
    def whole_filter(self) -> bool:
        """Whether to use all physical taps rather than only independent taps."""
        return self._objective.whole_filter

    @whole_filter.setter
    def whole_filter(self, value: bool) -> None:
        self._objective.whole_filter = value

    def to_objective(self) -> "Objective":
        """Return an independent copy of the coefficient metric."""
        return _deepcopy(self._objective)


class L2CoefficientsConstraint(_WholeFilterMetricConstraint):
    r"""
    Bound the L2 norm of physical filter coefficients.

    Enforce :math:`\sum_i\left|h_i\right|^2\leq B^2`, where
    :math:`B` is ``l2bound``. Complex taps contribute :math:`a_i^2+b_i^2`.

    Parameters
    ----------
    l2bound : :class:`float`
        Finite nonnegative L2 radius, including coefficient gain.
    whole_filter : :class:`bool`, default: True
        Count all physical taps, including symmetry copies, by default.
        If False, count independent coefficients once. Period-inserted zeros and
        cascade filters do not contribute.

    Notes
    -----
    Supports real or complex taps, all tap symmetries, continuous and fixed-point
    grids, and magnitude-only designs. The bound is a radius; the matching
    :class:`~fird.objective.L2CoefficientsObjective` reports squared energy.
    Nonconstant tap bounds require a quadratic-constraint solver.
    """

    __slots__ = {
        "_l2bound": None,
    }

    _supports_complex_response = True

    def __init__(self, l2bound: float, *, whole_filter: bool = True) -> None:
        from fird.objective import L2CoefficientsObjective  # noqa: PLC0415 -- conversion avoids an import cycle

        self._objective = L2CoefficientsObjective(whole_filter=whole_filter)
        if not np.isfinite(l2bound) or l2bound < 0:
            raise ValueError("l2bound must be finite and nonnegative")
        if l2bound > np.sqrt(np.finfo(float).max):
            raise ValueError("squared l2bound must be finite")
        self._l2bound = float(l2bound)

    def add_to_problem(
        self,
        problem: pyo.ConcreteModel,
        coefficients: pyo.Var,
        **kwargs: object,
    ) -> None:
        """
        Add the squared-norm inequality to the model.

        Parameters
        ----------
        problem : :class:`~pyomo.core.base.PyomoModel.ConcreteModel`
            Model receiving the constraint in its ``constraints`` list.
        coefficients : :class:`~pyomo.core.base.var.Var`
            Independent native coefficient variables.
        **kwargs : :class:`object`
            Designer context described by :meth:`Constraint.add_to_problem`.
        """
        energy = self._objective.expression(problem, coefficients, **kwargs)
        problem.constraints.add(energy <= self._l2bound**2)


class L1CoefficientsConstraint(_WholeFilterMetricConstraint):
    r"""
    Bound a sum of absolute coefficients in physical units.

    Enforce :math:`\left\lVert c\right\rVert_1=\sum_i\left|c_i\right|\leq B`, where :math:`B` is ``l1bound``.

    The bound includes the designer's gain and does not depend on the number
    of fractional bits.

    Parameters
    ----------
    l1bound : :class:`float`
        Upper bound on the sum of absolute coefficients.
    whole_filter : :class:`bool`, default: True
        If False, count each independent coefficient once. By default, count
        every tap in the full impulse response: symmetry pairs count twice
        and the center tap of an even-order filter counts once. Inserted
        zeros from ``period`` and any cascade filter do not contribute.
    """

    __slots__ = {
        "_l1bound": None,
    }

    _supports_complex_response = True
    _need_L1 = True

    def __init__(self, l1bound: float, *, whole_filter: bool = True) -> None:
        from fird.objective import L1CoefficientsObjective  # noqa: PLC0415 -- conversion avoids an import cycle

        self._objective = L1CoefficientsObjective(whole_filter=whole_filter)
        self._l1bound = l1bound

    def add_to_problem(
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
    ) -> None:
        norm = self._objective.expression(
            problem,
            coefficients,
            L1_coefficients=L1_coefficients,
            odd_order=odd_order,
            fractional_bits=fractional_bits,
        )
        problem.constraints.add(norm <= self._l1bound)


class _ObjectiveUpperBound(Constraint):
    """
    Bound a composite objective in its expression units.

    Parameters
    ----------
    objective : :class:`~fird.objective.Objective`
        Original objective including all component specifications.
    bound : :class:`float`
        Finite upper limit.
    """

    def __init__(self, objective: "Objective", bound: float) -> None:
        if not isinstance(bound, Real) or not np.isfinite(bound):
            raise ValueError("Objective bound must be finite.")
        self.objective = objective
        self.bound = float(bound)
        self._need_L1 = objective._need_L1
        self._need_Linf = objective._need_Linf
        self._supports_complex_response = objective._supports_complex_response

    def add_to_problem(
        self, problem: pyo.ConcreteModel, coefficients: pyo.Var, **kwargs: object
    ) -> None:
        if hasattr(problem, "GainScale") and not self.objective._supports_adaptive_gain:
            raise ValueError("This objective bound does not support adaptive gain.")
        value = self.objective.expression(problem, coefficients, **kwargs)
        problem.constraints.add((None, value, self.bound))


class NyquistConstraint(Constraint):
    r"""
    Nyquist (Mth-band) filter constraint.

    In a Nyquist filter, the middle tap has magnitude :math:`\frac{1}{m}`
    and every :math:`m`-th coefficient away from the center is zero.

    The middle tap is scaled by the designer's gain. Set ``gain=m`` in
    :class:`~fird.designer.FIRDesigner` for an interpolation filter with
    a unit middle tap and unity-normalized frequency specifications.

    .. note::

        For a fixed-point stage with fixed gain, the middle tap is rounded
        to the nearest grid value.
        If :math:`\frac{g}{m}` is not exactly representable, the actual value may
        deviate slightly from it. Here :math:`g` is ``gain``.
        With ``unity_gain=False``, the center tap instead equals the adapted
        gain divided by :math:`m` exactly; its integer grid restricts the
        available gain multipliers. In ``total_constraints``, the product center
        is constrained exactly, without rounding to the stage's grid. The
        zero-tap conditions refer to output samples; see :ref:`fir-constraint-scope`.

    Parameters
    ----------
    m : :class:`int`
        The Nyquist factor.
    """

    def __init__(self, m: int) -> None:
        if not isinstance(m, int | np.integer) or m <= 0:
            raise ValueError("m must be a positive integer")
        self._m = m

    def add_to_problem(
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
    ) -> None:
        if odd_order or _amplitude_symmetry(symmetry) is not Symmetry.EVEN:
            raise ValueError(
                "NyquistConstraint requires an even filter order and even symmetry"
            )
        for i, var in coefficients.items():
            if i and (i % self._m) == 0:
                problem.constraints.add(var == 0)
            if i == 0:
                if hasattr(problem, "GainScale"):
                    problem.constraints.add(
                        var
                        == gain
                        * 2 ** (fractional_bits or 0)
                        * problem.GainScale
                        / self._m
                    )
                elif fractional_bits is None:
                    problem.constraints.add(var == gain / self._m)
                else:
                    problem.constraints.add(
                        var == round(gain * 2**fractional_bits / self._m)
                    )


class NyquistRippleConstraint(Constraint):
    r"""
    Bound the sampled Nyquist ripple of a centered symmetric FIR response.

    For physical taps :math:`h` centered at sample :math:`d`, bound the
    deviation of the following real response from one by ``limit``:

    .. math::

       V(f) = \frac{m}{g} \sum_k h[d+km] \cos(\pi f k).

    This is the phase-aligned alias sum in :ref:`ref-reconfigurable-nyquist`,
    equation (14), applied to the specified filter, not its autocorrelation.
    For a matched pair, bind this constraint to the *matched pulse*.
    Unlike :class:`NyquistConstraint`, this does not force individual
    symbol-spaced taps to zero. Bounds apply only on the supplied grid.

    Parameters
    ----------
    m : :class:`int`
        Positive symbol spacing in output samples.
    frequencies : 1D :obj:`~numpy.typing.ArrayLike`
        Frequencies normalized to symbol-rate Nyquist, between zero and one.
    limit : :class:`float`
        Finite nonnegative maximum absolute error in the normalized alias sum.
    fs : :class:`float`, optional
        Symbol rate. Frequency inputs are in Hz when supplied and normalized
        to symbol-rate Nyquist otherwise. See :doc:`/frequency-units`.
    """

    def __init__(
        self,
        m: int,
        frequencies: npt.ArrayLike,
        limit: float,
        *,
        fs: float | None = None,
    ) -> None:
        self._fs = fs
        if isinstance(m, bool) or not isinstance(m, Integral) or m <= 0:
            raise ValueError("m must be a positive integer")
        if np.iscomplexobj(frequencies):
            raise ValueError("frequencies must be real")
        grid = np.array(frequencies, dtype=float, copy=True) / _nyquist(fs)
        if grid.ndim != 1 or not grid.size or not np.all((grid >= 0) & (grid <= 1)):
            raise ValueError("frequencies must be a nonempty 1D grid in [0, 1]")
        if not isinstance(limit, Real) or not np.isfinite(limit) or limit < 0:
            raise ValueError("limit must be finite and nonnegative")
        self._m, self._grid, self._limit = int(m), grid, float(limit)

    @property
    def _clock_fs(self) -> float | None:
        return None if self.fs is None else self.fs * self._m

    def add_to_problem(
        self,
        problem: pyo.ConcreteModel,
        coefficients: pyo.Var,
        *,
        odd_order: bool = True,
        symmetry: _FIRSymmetry = Symmetry.EVEN,
        period: int = 1,
        cascade_filter: npt.ArrayLike | None = None,
        fractional_bits: int | None = None,
        gain: float = 1,
        **kwargs: object,
    ) -> None:
        """
        Add the sampled centered symbol-rate response bounds.

        Parameters
        ----------
        problem : :class:`~pyomo.core.base.PyomoModel.ConcreteModel`
            Model receiving the bounds.
        coefficients : :class:`~pyomo.core.base.var.Var`
            Independent FIR taps in center-out order.
        odd_order : :class:`bool`, optional
            Whether the designed stage has odd order.
        symmetry : :class:`~fird.symmetry.Symmetry` or {"even"}, default: "even"
            The designed taps must have even symmetry.
        period : :class:`int`, optional
            Spacing between designed taps.
        cascade_filter : 1D :obj:`~numpy.typing.ArrayLike`, optional
            Known symmetric cascade taps on the output clock.
        fractional_bits : :class:`int`, optional
            Fractional precision of the designed coefficients.
        gain : :class:`float`, optional
            Positive normalization gain.
        **kwargs : :class:`object`
            Additional designer context.
        """
        _require_fir_cascade(cascade_filter, type(self).__name__)
        cascade = np.atleast_1d(1.0 if cascade_filter is None else cascade_filter)
        if (
            np.iscomplexobj(cascade)
            or cascade.ndim != 1
            or not cascade.size
            or not np.all(np.isfinite(cascade))
        ):
            raise ValueError("Cascade taps must be a nonempty finite real vector")
        if _amplitude_symmetry(symmetry) is not Symmetry.EVEN or not np.array_equal(
            cascade, cascade[::-1]
        ):
            raise ValueError("Nyquist ripple requires symmetric FIR stages")
        independent = list(coefficients.values())
        full = (
            list(reversed(independent if odd_order else independent[1:])) + independent
        )
        order = period * (len(full) - 1) + len(cascade) - 1
        if order % 2:
            raise ValueError("Nyquist ripple requires an integer pulse center")
        # Accumulate only the nonnegative symbol lags; symmetry supplies the rest.
        center = order // 2
        sampled = [0.0] * (center // self._m + 1)
        for i, tap in enumerate(full):
            for j, weight in enumerate(cascade):
                lag = i * period + j - center
                if lag >= 0 and lag % self._m == 0 and weight:
                    sampled[lag // self._m] += float(weight) * tap
        scale = gain * 2 ** (fractional_bits or 0) / self._m
        target = scale * getattr(problem, "GainScale", 1)
        for f in self._grid:
            response = sampled[0] + pyo.quicksum(
                2 * np.cos(np.pi * f * k) * tap for k, tap in enumerate(sampled[1:], 1)
            )
            if isinstance(response, Real):
                response = pyo.Expression(expr=float(response))
                response.construct()
            problem.constraints.add(response <= (1 + self._limit) * target)
            problem.constraints.add(response >= (1 - self._limit) * target)


class ComplexityConstraint(Constraint):
    r"""
    Limit weighted SPT multiplier adders, structural adders, and registers.

    Impose :math:`w_AA+w_RR\leq B` using the folded direct-form cost defined by
    :class:`~fird.objective.ComplexityObjective`. Symmetry-related products
    share a multiplier, with a pre-adder/subtractor per active pair.
    With ``sharing=SharingConfig(...)``, use the selected multiplier sharing
    model and retain the structural and register costs.

    Parameters
    ----------
    bound : :class:`float`
        Finite nonnegative upper bound on the weighted hardware cost.
    adder_weight, register_weight : :class:`float`, default: 1
        Finite nonnegative costs, with at least one positive. Zero register
        weight omits order variables and their constraints. Positive adder
        weight requires fixed-point precision. Independent CSD costs require
        finite coefficient bounds; sharing models infer missing endpoints as
        described by :class:`~fird.objective.SharingObjective` and warn by default.
    sharing : :class:`~fird.sharing.SharingConfig`, optional
        Select approach, candidate spaces, and multiplier depth.
        None uses independent CSD multiplier costs.
    """

    _need_Linf = True

    def __init__(
        self,
        bound: float,
        *,
        adder_weight: float = 1,
        register_weight: float = 1,
        sharing: SharingConfig | None = None,
    ) -> None:
        self.bound = _complexity_bound(bound)
        self.adder_weight, self.register_weight = _complexity_weights(
            adder_weight, register_weight
        )
        if sharing is not None and not isinstance(sharing, SharingConfig):
            raise TypeError("sharing must be a SharingConfig or None")
        self.sharing = sharing

    def add_to_problem(
        self,
        problem: pyo.ConcreteModel,
        coefficients: pyo.Var,
        *,
        odd_order: bool = True,
        fractional_bits: int | None = None,
        period: int = 1,
        Linf_coefficients: pyo.Var | None = None,
        **kwargs: object,
    ) -> None:
        r"""
        Add this constraint and its auxiliary components to the model.

        Parameters
        ----------
        problem : :class:`~pyomo.core.base.PyomoModel.ConcreteModel`
            Model to add constraints to, with a ``constraints`` ConstraintList.
        coefficients : :class:`~pyomo.core.base.var.Var`
            Coefficient variables.
        odd_order : :class:`bool`, default: True
            If the filter order is odd or even.
        fractional_bits : :class:`int`, optional
            Number of fractional bits for fixed-point coefficients.
            If not provided, continuous (floating-point) coefficients are used.
        period : :class:`int`, default: 1
            The period of the designed filter in relation to the specification.
        Linf_coefficients : :class:`~pyomo.core.base.var.Var`, optional
            Binary variables saying if a coefficient is non-zero or not.
        **kwargs : :class:`object`
            Additional designer context, following :meth:`Constraint.add_to_problem`.
        """
        cost = _fir_complexity(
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
        problem.constraints.add(cost <= self.bound)

    def to_objective(self) -> "Objective":
        """Return a hardware-cost objective with the same weights."""
        from fird.objective import ComplexityObjective  # noqa: PLC0415 -- conversion avoids an import cycle

        return ComplexityObjective(
            adder_weight=self.adder_weight,
            register_weight=self.register_weight,
            sharing=self.sharing,
        )


class SharingConstraint(Constraint):
    """
    Bound shared multiplier and structural FIR adder counts.

    Parameters
    ----------
    bound : :class:`int`
        Nonnegative upper bound on the total adder count.
    config : :class:`~fird.sharing.SharingConfig`, optional
        Sharing method, candidate spaces, and depth settings, as in
        :class:`~fird.objective.SharingObjective`. Defaults to ordered graphs.

    Notes
    -----
    The bound asserts existence of a realization in the selected finite
    space. A matching objective and constraint reuse one model block.
    """

    _need_Linf = True

    def __init__(self, bound: int, *, config: SharingConfig | None = None) -> None:
        self.bound = _term_limit(bound)
        if config is not None and not isinstance(config, SharingConfig):
            raise TypeError("config must be a SharingConfig or None")
        self.config = SharingConfig() if config is None else config

    def add_to_problem(
        self,
        problem: pyo.ConcreteModel,
        coefficients: pyo.Var,
        *,
        odd_order: bool = True,
        fractional_bits: int | None = None,
        Linf_coefficients: pyo.Var | None = None,
        **kwargs: object,
    ) -> None:
        r"""
        Add this constraint and its auxiliary components to the model.

        Parameters
        ----------
        problem : :class:`~pyomo.core.base.PyomoModel.ConcreteModel`
            Model to add constraints to, with a ``constraints`` ConstraintList.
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
            Additional designer context, following :meth:`Constraint.add_to_problem`.
        """
        cost = _fir_sharing_adders(
            problem,
            coefficients,
            Linf_coefficients,
            odd_order=odd_order,
            fractional_bits=fractional_bits,
            config=self.config,
        )
        problem.constraints.add(cost <= self.bound)

    def to_objective(self) -> "SharingObjective":
        """Return an objective preserving the complete sharing configuration."""
        from fird.objective import SharingObjective  # noqa: PLC0415 -- avoids an import cycle

        return SharingObjective(config=self.config)


class HammingDistanceConstraint(_WholeFilterMetricConstraint):
    r"""
    Limit the number of bit changes between successive real FIR coefficients.

    The designer must specify :math:`F` fractional bits. Each word has one
    sign bit and represents a tap in :math:`[-1, 1-2^{-F}]`. Existing
    coefficient bounds fix bits common to every feasible word. The count
    excludes the last-to-first transition. See :ref:`ref-gustafsson2002-hamming`,
    equations (6)--(8).

    Parameters
    ----------
    max_distance : :class:`int`
        Maximum total number of bit changes.
    whole_filter : :class:`bool`, optional
        Count all causal taps (default). If false, traverse independent
        stored coefficients once in their native order.
    """

    _supports_complex_response = True

    def __init__(self, max_distance: int, *, whole_filter: bool = True) -> None:
        from fird.objective import HammingDistanceObjective  # noqa: PLC0415 -- avoid import cycle

        self._objective = HammingDistanceObjective(whole_filter=whole_filter)
        if (
            isinstance(max_distance, bool)
            or not isinstance(max_distance, Integral)
            or max_distance < 0
        ):
            raise ValueError("max_distance must be a nonnegative integer")
        self.max_distance = int(max_distance)

    def add_to_problem(
        self,
        problem: pyo.ConcreteModel,
        coefficients: pyo.Var,
        *,
        fractional_bits: int | None = None,
        **kwargs: object,
    ) -> None:
        """
        Apply the coefficient switching budget.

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
        """
        distance = self._objective.expression(
            problem, coefficients, fractional_bits=fractional_bits, **kwargs
        )
        problem.constraints.add((None, distance, self.max_distance))


class SPTTermConstraint(Constraint):
    r"""
    Limit total and/or per-coefficient nonzero CSD digits for an FIR filter.

    Parameters
    ----------
    max_terms : :class:`int`, optional
        Total SPT term budget across independent coefficients, counted once
        per symmetry group. Omit when only per-coefficient limits are needed.
    per_coefficient_terms : :class:`int` or :class:`~collections.abc.Sequence` of :class:`int`, optional
        One limit for all independent coefficients or one per coefficient in
        independent tap order. At least one type of limit must be supplied.
        For complex taps the limit applies separately to each selected component,
        not to the sum of components in one tap.
    component : {"both", "real", "imag"}, default: "both"
        Select components included in the total budget. Both sums real and
        imaginary digits. Use separate constraints for different component limits.

    Notes
    -----
    Requires fixed-point coefficients and finite bounds on each unfixed tap.
    If :math:`T_i` is the number of nonzero CSD digits of coefficient :math:`i`,
    the total budget is :math:`\sum_iT_i\leq T_{\max}` and individual budgets
    are :math:`T_i\leq K_i`. Nonzero signed digits cannot be adjacent.
    Bounds and limits that leave a
    single representable value fix that coefficient before solving.
    """

    _supports_complex_response = True

    def __init__(
        self,
        max_terms: int | None = None,
        *,
        per_coefficient_terms: int | Sequence[int] | None = None,
        component: Literal["both", "real", "imag"] = "both",
    ) -> None:
        self.component = _spt_component(component)
        if max_terms is None and per_coefficient_terms is None:
            raise ValueError("supply max_terms or per_coefficient_terms")
        self._max_terms = None if max_terms is None else _term_limit(max_terms)
        if per_coefficient_terms is None:
            self._per_coefficient = None
        elif np.isscalar(per_coefficient_terms):
            self._per_coefficient = _term_limit(per_coefficient_terms)
        else:
            self._per_coefficient = tuple(_term_limit(v) for v in per_coefficient_terms)

    def add_to_problem(
        self,
        problem: pyo.ConcreteModel,
        coefficients: pyo.Var,
        *,
        fractional_bits: int | None = None,
        **kwargs: object,
    ) -> None:
        r"""
        Add this constraint and its auxiliary components to the model.

        Parameters
        ----------
        problem : :class:`~pyomo.core.base.PyomoModel.ConcreteModel`
            Model to add constraints to, with a ``constraints`` ConstraintList.
        coefficients : :class:`~pyomo.core.base.var.Var`
            Coefficient variables.
        fractional_bits : :class:`int`, optional
            Number of fractional bits for fixed-point coefficients.
            If not provided, continuous (floating-point) coefficients are used.
        **kwargs : :class:`object`
            Additional designer context, following :meth:`Constraint.add_to_problem`.
        """
        limits = self._per_coefficient
        entries = _fir_spt_entries(
            problem, coefficients, fractional_bits, self.component
        )
        if isinstance(limits, int):
            limits = [limits] * len(entries)
        elif limits is not None:
            if len(limits) != len(coefficients):
                raise ValueError(
                    "per_coefficient_terms must match selected coefficients"
                )
            limits = list(limits) * (len(entries) // len(coefficients))
        _spt_limits(
            problem,
            entries,
            self._max_terms,
            limits,
        )

    def to_objective(self) -> "Objective":
        from fird.objective import SPTTermObjective  # noqa: PLC0415 -- conversion avoids an import cycle

        return SPTTermObjective(component=self.component)


class CICDroopLinearConstraint(PiecewiseLinearConstraint):
    """
    Bound sampled peak CIC compensation error.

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
    passband_bound, stopband_bound : :class:`float`, optional
        Independent error limits. A passband requires an explicit bound.
        The stopband limit defaults to one when a stopband is specified.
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
        passband_bound: float | None = None,
        stopband_bound: float = 1,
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
            pass_value=passband_bound,
            stop_value=stopband_bound,
            fs=fs,
        )
        _check_cic_points(points)
        edges, targets, values = zip(*bands, strict=True)
        super().__init__(np.ravel(edges), np.repeat(targets, 2), values, points)
        _configure_sampled_cic(
            self, decimation, stages, differential_delay, stopband_response
        )
        self._fs = fs


class CICDroopQuadraticConstraint(Constraint):
    """
    Bound integrated squared CIC compensation error.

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
    passband_bound, stopband_bound : :class:`float`, optional
        Independent error limits. A passband requires an explicit bound.
        The stopband limit defaults to one when a stopband is specified.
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
        passband_bound: float | None = None,
        stopband_bound: float = 1,
        fs: float | None = None,
    ) -> None:
        bands = _cic_bands(
            decimation,
            stages,
            differential_delay,
            passband=passband,
            stopband=stopband,
            stopband_response=stopband_response,
            pass_value=passband_bound,
            stop_value=stopband_bound,
            fs=fs,
        )
        from fird.objective import _CICQuadraticMetric  # noqa: PLC0415

        response = _partial(_cic_response, decimation, stages, differential_delay)
        self._constraints = [
            _CICQuadraticMetric(
                [(edges, target, 1.0)], response, stopband_response, fs
            ).to_constraint(bound)
            for edges, target, bound in bands
        ]
        self._fs = fs

    def add_to_problem(
        self, problem: pyo.ConcreteModel, coefficients: pyo.Var, **kwargs: object
    ) -> None:
        for constraint in self._constraints:
            constraint.add_to_problem(problem, coefficients, **kwargs)

    def plot(
        self, ax: "Axes | None" = None, *, fs: _PlotRate = _UNSET, **kwargs: object
    ) -> None:
        """
        Plot each band's desired response, not the integrated error bound.

        Parameters
        ----------
        ax : :class:`~matplotlib.axes.Axes`, optional
            Destination axes. Defaults to the current axes.
        fs : :class:`float`, optional
            Omit to use the specification rate, or pass None for local Nyquist units.
        **kwargs : :class:`dict`
            Options forwarded to each band plot.
        """
        ax = _plot_axes(ax)
        fs = self.fs if fs is _UNSET else fs
        for constraint in self._constraints:
            constraint.plot(ax, fs=fs, **kwargs)


class StepResponseConstraint(Constraint):
    r"""
    Bound the real gain-normalized unit-step response at causal sample indices.

    Parameters
    ----------
    samples : 1D :obj:`~numpy.typing.ArrayLike`
        Nonnegative integer output samples. Beyond the impulse response the
        step stays at its settled value.
    lower, upper : :obj:`~numpy.typing.ArrayLike`, optional
        Finite lower and upper amplitudes broadcasting to the samples. Supply
        at least one side; equal endpoints impose an exact value.

    Notes
    -----
    For :class:`~fird.designer.FIRDesigner`, sum the realized impulse response
    through each sample, including the tap period and any real cascade.
    Bounds use the response divided by the positive coefficient gain.
    See :ref:`sphx_glr_examples_stepovershoot.py`.
    """

    _supports_complex_response = (
        True  # Allow unsymmetric real FIRs; reject complex taps.
    )

    def __init__(
        self,
        samples: npt.ArrayLike,
        *,
        lower: npt.ArrayLike | None = None,
        upper: npt.ArrayLike | None = None,
    ) -> None:
        self.samples = _step_indices(samples)
        self.lower = None if lower is None else _step_values(lower, self.samples)
        self.upper = None if upper is None else _step_values(upper, self.samples)
        if self.lower is None and self.upper is None:
            raise ValueError("supply a lower or upper step bound")
        if (
            self.lower is not None
            and self.upper is not None
            and np.any(self.lower > self.upper)
        ):
            raise ValueError("lower step bounds must not exceed upper bounds")

    def add_to_problem(
        self, problem: pyo.ConcreteModel, coefficients: pyo.Var, **kwargs: object
    ) -> None:
        """
        Add the sampled step bounds to the FIR model.

        Parameters
        ----------
        problem : :class:`~pyomo.core.base.PyomoModel.ConcreteModel`
            Model containing the realized tap expressions.
        coefficients : :class:`~pyomo.core.base.var.Var`
            Independent FIR variables underlying the realized taps.
        **kwargs : :class:`object`
            Additional designer context.
        """
        scale = getattr(problem, "GainScale", 1)
        for i, step in enumerate(_step_response(problem, self.samples)):
            if self.lower is not None:
                problem.constraints.add(step >= self.lower[i] * scale)
            if self.upper is not None:
                problem.constraints.add(step <= self.upper[i] * scale)

    def plot(self, ax: "Axes | None" = None, **kwargs: object) -> None:
        """
        Mark the specified bounds at their sample indices.

        Parameters
        ----------
        ax : :class:`~matplotlib.axes.Axes`, optional
            Destination axes. Defaults to the current axes.
        **kwargs : :class:`object`
            Matplotlib line properties.
        """
        ax = _plot_axes(ax)
        for bounds in (self.lower, self.upper):
            if bounds is not None:
                ax.plot(self.samples, bounds, ".", **kwargs)
