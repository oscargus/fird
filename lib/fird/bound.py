"""Find reusable coefficient bounds by optimizing each endpoint separately."""

from collections.abc import Iterator, Sequence
from numbers import Integral
from typing import TYPE_CHECKING, Literal

import numpy as np
import numpy.typing as npt
import pyomo.environ as pyo
from pyomo.opt import OptSolver, SolverResults

from fird._complexity import _refresh_sparsity_bounds
from fird._plot import _plot_axes
from fird._solution import _solution_value
from fird._solver import _checked_result
from fird._solver_log import (
    LogDestination,
    _model_progress,
    _record_bound_change,
    _solver_logging,
    _solver_name,
)
from fird._solver_scaling import _positive_scale, _solver_scaling
from fird._solver_select import _default_solver
from fird._spt import _csd_digits, _digit_classes, _linked_digits
from fird.constraint import Constraint
from fird.designer import FIRDesigner
from fird.domain import CoefficientDomain, _CoefficientDomain
from fird.farrow import (
    FarrowConstraint,
    FarrowDesigner,
    FarrowObjective,
)
from fird.magnitude import MagnitudeFormulation, _MagnitudeFormulation, _Phase
from fird.objective import Objective
from fird.symmetry import (
    Symmetry,
    _FarrowSymmetry,
    _FIRSymmetry,
    _real_symmetry,
    _RealSymmetry,
)
from fird.util import (
    _coefficient_grid,
    _coefficient_indices,
    _coefficient_value_count,
    coefficient_value_statistics,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.collections import PathCollection


def _plot_intervals(
    ax: "Axes",
    indices: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    color: str,
    **kwargs: object,
) -> None:
    """
    Draw finite intervals and caps, retaining any one-sided endpoints.

    Parameters
    ----------
    ax : :class:`~matplotlib.axes.Axes`
        Axes receiving the interval plot.
    indices : :class:`~numpy.ndarray`
        Horizontal positions of coefficient intervals.
    lower, upper : :class:`~numpy.ndarray`
        Lower and upper interval endpoints, possibly infinite.
    color : :class:`str`
        Matplotlib color for interval lines and endpoint caps.
    **kwargs : :class:`object`
        Additional options forwarded to Matplotlib.
    """
    finite = np.isfinite(lower) & np.isfinite(upper)
    ax.vlines(indices[finite], lower[finite], upper[finite], color=color, **kwargs)
    for endpoint in (lower, upper):
        finite = np.isfinite(endpoint)
        ax.plot(
            indices[finite],
            endpoint[finite],
            linestyle="None",
            marker="_",
            color=color,
            alpha=kwargs.get("alpha"),
        )


def _fix_single_value(coefficient: pyo.Var, fractional_bits: int | None) -> None:
    """
    Fix singleton bounded intervals, accounting for coefficient precision.

    Parameters
    ----------
    coefficient : :class:`~pyomo.core.base.var.Var`
        Coefficient variable whose native bounds are inspected.
    fractional_bits : :class:`int` or :obj:`None`
        Grid precision, or None for a continuous variable.
    """
    low, high = coefficient.bounds
    if low is None or high is None:
        return
    if fractional_bits is None:
        if low == high:
            coefficient.fix(low)
        return
    scale = 2**fractional_bits
    statistics = coefficient_value_statistics(
        low / scale, high / scale, fractional_bits
    )
    if not statistics["value_count"]:
        raise ValueError("coefficient bounds have no feasible grid value")
    if statistics["fixed_value"] is not None:
        coefficient.fix(round(statistics["fixed_value"] * scale))


class Bound:
    r"""
    Bounds on independent FIR coefficients.

    Keyword-only ``lower`` and ``upper`` are scalars or one-dimensional arrays with one
    entry per independent coefficient. None, NaN and infinite entries leave
    that endpoint unbounded. Values use actual coefficient units, including
    gain. Fixed-point endpoints are rounded inwards to the coefficient grid.
    With :math:`F` fractional bits and :math:`q_i=2^F c_i`, the native
    integer bounds are :math:`\left\lceil2^F l_i\right\rceil\leq q_i\leq\left\lfloor2^F u_i\right\rfloor`.
    Instances can be reused with compatible designs.

    Parameters
    ----------
    lower, upper : :class:`~numbers.Number` or :obj:`~numpy.typing.ArrayLike`, optional
        Physical coefficient endpoints :math:`l_i` and :math:`u_i`, given
        as scalars or one entry per independent coefficient. Omitted,
        infinite, or NaN endpoints leave that side unbounded.
    odd_length : :class:`bool`, default: True
        Whether the impulse response has an odd number of taps. For mirrored
        bounds, independent coefficient zero is the center tap if True, or
        the first tap to the right of the midpoint if False.
    symmetry : :class:`~fird.symmetry.Symmetry` or {"none", "even", "odd"}, default: "even"
        Use causal tap order for "none" and center-out order for "even"
        (symmetric) or "odd" (antisymmetric) taps. Together with
        ``odd_length``, this determines how :meth:`~fird.bound.Bound.plot` mirrors the bounds.
        :meth:`~fird.bound.BoundSolver.to_bound` preserves both settings.
    """

    __slots__ = {
        "_lower": None,
        "_symmetry": None,
        "_upper": None,
        "odd_length": "Whether the complete impulse response has an odd tap count.",
    }

    def __init__(
        self,
        *,
        lower: npt.ArrayLike | None = None,
        upper: npt.ArrayLike | None = None,
        odd_length: bool = True,
        symmetry: _RealSymmetry = Symmetry.EVEN,
    ) -> None:
        self._upper = None if upper is None else np.array(upper, dtype=float, copy=True)
        self._lower = None if lower is None else np.array(lower, dtype=float, copy=True)
        self.odd_length = odd_length
        self.symmetry = symmetry

    @property
    def symmetry(self) -> Symmetry:
        """Tap symmetry used when plotting the coefficient bounds."""
        return self._symmetry

    @symmetry.setter
    def symmetry(self, value: _RealSymmetry) -> None:
        self._symmetry = _real_symmetry(value)

    def plot(
        self,
        ax: "Axes | None" = None,
        *,
        whole: bool = True,
        num_coefficients: int | None = None,
        color: str = "C0",
        **kwargs: object,
    ) -> None:
        r"""
        Plot coefficient intervals for all taps or only independent coefficients.

        Parameters
        ----------
        ax : :class:`~matplotlib.axes.Axes`, optional
            Destination axes. Defaults to the current axes.
        whole : :class:`bool`, default: True
            Show all taps in impulse-response order. If False, show independent
            coefficients in center-out order. Without symmetry, both use causal order.
        num_coefficients : :class:`int`, optional
            Number of independent coefficients, including the center when
            present. Inferred from array endpoints; required for scalar bounds.
        color : :class:`str`, default: "C0"
            Color of intervals and endpoint markers.
        **kwargs : :class:`dict`
            Additional arguments for :meth:`~matplotlib.axes.Axes.vlines`, including
            :class:`~matplotlib.collections.LineCollection` properties,
            such as ``label``, ``linewidth``, and ``alpha``.

        Notes
        -----
        Mirroring an antisymmetric interval :math:`\left[l,u\right]` gives
        :math:`\left[-u,-l\right]`. An odd-length antisymmetric response has
        a zero center tap. Infinite and NaN endpoints are omitted; one-sided
        bounds show only the finite endpoint. No axes labels are set.
        """
        ax = _plot_axes(ax)
        lower, upper = self._plot_bounds(whole, num_coefficients)
        if not np.any(np.isfinite(lower) | np.isfinite(upper)):
            raise ValueError("at least one finite bound is required for plotting")
        indices = np.arange(lower.size)
        _plot_intervals(ax, indices, lower, upper, color=color, **kwargs)

    def plot_values(
        self,
        ax: "Axes | None" = None,
        *,
        fractional_bits: int,
        max_spt_terms: int | None = None,
        whole: bool = True,
        num_coefficients: int | None = None,
        max_points: int = 100_000,
        **kwargs: object,
    ) -> "PathCollection":
        """
        Scatter possible fixed-point or SPT-limited values at each tap.

        Parameters
        ----------
        ax : :class:`~matplotlib.axes.Axes`, optional
            Destination axes. Defaults to the current axes.
        fractional_bits : :class:`int`
            Nonnegative fractional precision, using actual coefficient units.
        max_spt_terms : :class:`int`, optional
            Maximum nonzero CSD digits per value. None shows all grid values;
            zero shows only zero where it lies within the interval.
        whole : :class:`bool`, default: True
            Show all taps in impulse-response order. If False, show independent
            coefficients in center-out order. Without symmetry, both use causal order.
        num_coefficients : :class:`int`, optional
            Number of independent coefficients, including the center when
            present. Inferred from array endpoints; required for scalar bounds.
        max_points : :class:`int`, default: 100000
            Positive maximum total number of dots, including mirrored taps.
            Checked before enumeration or plotting; oversized sets raise an error.
        **kwargs : :class:`dict`
            Additional arguments for :meth:`~matplotlib.axes.Axes.scatter`, including
            :class:`~matplotlib.collections.PathCollection` properties,
            such as ``s``, ``color``, ``alpha``, and ``label``.

        Returns
        -------
        :class:`~matplotlib.collections.PathCollection`
            Scatter collection for further styling or a legend.

        Raises
        ------
        ValueError
            If intervals are not finite or valid, grid parameters are invalid,
            or the total candidate count exceeds ``max_points``.

        Notes
        -----
        Shows the values of :func:`~fird.util.coefficient_values` with the same ordering and
        symmetry as :meth:`~fird.bound.Bound.plot`. An odd-length antisymmetric
        center is fixed to zero. Both endpoints must be finite at every tap
        after applying symmetry. Empty candidate sets add no dots. No axes
        labels are set. Overlay :meth:`~fird.bound.Bound.plot` to show intervals.

        Values include coefficient gain. Arbitrary combinations of candidates
        need not satisfy the original response constraints or shared gain.
        For complex bounds, plot the real and imaginary members separately.
        """
        ax = _plot_axes(ax)
        rows = self._candidate_rows(
            fractional_bits, max_spt_terms, whole, num_coefficients, max_points
        )
        scale = 2 ** int(fractional_bits)
        values = np.fromiter(
            (index / scale for _, row in rows for index in row), dtype=float
        )
        indices = np.repeat(np.arange(len(rows)), [count for count, _ in rows])
        return ax.scatter(indices, values, **kwargs)

    def plot_digit_options(
        self,
        ax: "Axes | None" = None,
        *,
        fractional_bits: int,
        max_spt_terms: int | None = None,
        whole: bool = True,
        num_coefficients: int | None = None,
        max_points: int = 100_000,
        digit_correlations: bool = True,
    ) -> None:
        """
        Plot possible canonical signed digits and circle forced digits.

        Rows are coefficient indices; columns are physical powers of two,
        largest first. An empty row has no candidate. A ring means every
        candidate for that row has that digit at that position, including
        forced zeros. Choices across columns or rows are not independent.

        Parameters
        ----------
        ax : :class:`~matplotlib.axes.Axes`, optional
            Destination axes. Defaults to the current axes.
        fractional_bits : :class:`int`
            Nonnegative fractional precision in physical coefficient units.
        max_spt_terms : :class:`int`, optional
            Maximum nonzero digits per candidate. None includes all grid values.
        whole : :class:`bool`, default: True
            Mirror bounds into impulse-response order. If False, use stored order.
        num_coefficients : :class:`int`, optional
            Independent coefficient count, required for scalar bounds.
        max_points : :class:`int`, default: 100000
            Maximum total number of candidate values before grouping by digit.
            As in :meth:`~fird.bound.Bound.plot_values`, exceeding it raises
            :class:`ValueError` before enumeration.
        digit_correlations : :class:`bool`, default: True
            Show numbered arrows above linked sign indicators within each row.
            For one number, like arrows switch together and unlike arrows
            switch oppositely. False
            hides these labels but retains rings for forced digits.
        """
        rows = self._candidate_rows(
            fractional_bits, max_spt_terms, whole, num_coefficients, max_points
        )
        digits = []
        groups = []
        for _, row in rows:
            values = list(row)
            digits.append([_csd_digits(value) for value in values])
            if digit_correlations and values:
                classes = _digit_classes(values[0], values[-1], max_spt_terms)
                groups.append(_linked_digits(classes or {}))
            else:
                groups.append([])
        highest = max(
            (bit for row in digits for candidate in row for bit in candidate), default=0
        )
        bits = range(highest, -1, -1)
        markers: dict[int, list[tuple[float, int]]] = {-1: [], 0: [], 1: []}
        forced: list[tuple[float, int]] = []
        for index, row in enumerate(digits):
            for column, bit in enumerate(bits):
                choices = {candidate.get(bit, 0) for candidate in row}
                for digit in choices:
                    position = (column + 0.22 * digit, index)
                    markers[digit].append(position)
                    if len(choices) == 1:
                        forced.append(position)

        ax = _plot_axes(ax)
        for digit, marker, color in ((-1, "_", "C1"), (0, ".", "0.55"), (1, "+", "C0")):
            if markers[digit]:
                x, y = zip(*markers[digit], strict=True)
                ax.scatter(x, y, marker=marker, color=color, s=55, label=str(digit))
        if forced:
            x, y = zip(*forced, strict=True)
            ax.scatter(x, y, s=165, facecolors="none", edgecolors="0.3", label="Forced")
        ax.set_xticks(
            range(len(bits)), [rf"$2^{{{bit - fractional_bits}}}$" for bit in bits]
        )
        ax.set_yticks(range(len(digits)))
        ax.set_xticks(np.arange(len(bits) + 1) - 0.5, minor=True)
        ax.set_yticks(np.arange(len(digits) + 1) - 0.5, minor=True)
        ax.grid(which="minor", color="0.88")
        ax.tick_params(which="both", length=0)
        ax.set(
            xlim=(-0.5, len(bits) - 0.5),
            ylim=(len(digits) - 0.5, -0.5),
            xlabel="Digit weight",
            ylabel="Coefficient index",
        )
        for index, row_groups in enumerate(groups):
            for number, members in enumerate(row_groups, start=1):
                polarity = members[0][2]
                for bit, sign, inverted in members:
                    label = f"↓{number}" if inverted != polarity else f"↑{number}"
                    ax.annotate(
                        label,
                        (highest - bit + 0.22 * sign, index),
                        xytext=(0, 5),
                        textcoords="offset points",
                        ha="center",
                        va="bottom",
                        fontsize=7,
                    )
        if any(markers.values()):
            title = (
                "Same number in a row:\n↑↑ or ↓↓ together\n↑↓ opposite"
                if any(groups)
                else None
            )
            ax.legend(title=title, loc="center left", bbox_to_anchor=(1, 0.5))

    def _candidate_rows(
        self,
        fractional_bits: int,
        max_spt_terms: int | None,
        whole: bool,
        num_coefficients: int | None,
        max_points: int,
    ) -> list[tuple[int, Iterator[int]]]:
        if (
            isinstance(max_points, bool)
            or not isinstance(max_points, Integral)
            or max_points < 1
        ):
            raise ValueError("max_points must be a positive integer")
        lower, upper = self._plot_bounds(whole, num_coefficients)
        rows = []
        total = 0
        for low, high in zip(lower, upper, strict=True):
            first, last, _ = _coefficient_grid(
                low, high, fractional_bits, max_spt_terms
            )
            count = _coefficient_value_count(first, last, max_spt_terms)
            rows.append(
                (count, _coefficient_indices(first, last, count, max_spt_terms))
            )
            total += count
        if total > max_points:
            raise ValueError(
                f"{total} candidate points exceed max_points={max_points}; "
                "narrow the bounds, reduce precision or max_spt_terms, "
                "or explicitly increase max_points"
            )
        return rows

    def _plot_bounds(
        self, whole: bool, num_coefficients: int | None
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Broadcast and mirror physical intervals for plotting.

        Parameters
        ----------
        whole : :class:`bool`
            Include the mirrored half of the impulse response.
        num_coefficients : :class:`int` or :obj:`None`
            Independent coefficient count, or None to infer it from arrays.
        """
        endpoints = [a for a in (self._lower, self._upper) if a is not None]
        if num_coefficients is None:
            arrays = [a for a in endpoints if a.ndim == 1]
            if not arrays:
                raise ValueError("num_coefficients is required for scalar bounds")
            num_coefficients = max(a.size for a in arrays)
        if (
            isinstance(num_coefficients, bool)
            or not isinstance(num_coefficients, Integral)
            or num_coefficients < 1
        ):
            raise ValueError("num_coefficients must be a positive integer")
        shape = (num_coefficients,)
        lower = np.broadcast_to(
            np.asarray(np.nan if self._lower is None else self._lower), shape
        ).copy()
        upper = np.broadcast_to(
            np.asarray(np.nan if self._upper is None else self._upper), shape
        ).copy()
        lower[~np.isfinite(lower)] = np.nan
        upper[~np.isfinite(upper)] = np.nan
        if np.any(lower > upper):
            raise ValueError("coefficient bounds must have lower <= upper")
        if self.odd_length and self.symmetry is Symmetry.ODD:
            if lower[0] > 0 or upper[0] < 0:
                raise ValueError("bounds exclude the zero antisymmetric center")
            lower[0] = upper[0] = 0
        if whole and self.symmetry is not Symmetry.NONE:
            start = 1 if self.odd_length else 0
            left_lower = lower[start:][::-1]
            left_upper = upper[start:][::-1]
            if self.symmetry is Symmetry.ODD:
                left_lower, left_upper = -left_upper, -left_lower
            lower = np.concatenate((left_lower, lower))
            upper = np.concatenate((left_upper, upper))
        return lower, upper

    def apply_to(
        self, coefficients: pyo.Var, fractional_bits: int | None = None
    ) -> None:
        r"""
        Intersect coefficient variable bounds with these intervals.

        Parameters
        ----------
        coefficients : :class:`~pyomo.core.base.var.Var`
            Independent coefficient variables, using integer grid indices
            :math:`q_i` for fixed-point designs.
        fractional_bits : :class:`int`, optional
            Fractional precision :math:`F`. None selects continuous values.
        """
        shape = (len(coefficients),)
        lower = np.broadcast_to(
            np.asarray(-np.inf if self._lower is None else self._lower), shape
        )
        upper = np.broadcast_to(
            np.asarray(np.inf if self._upper is None else self._upper), shape
        )
        if fractional_bits is not None:
            scale = 2**fractional_bits
            lower = np.ceil(lower * scale)
            upper = np.floor(upper * scale)
        for coefficient, low, high in zip(
            coefficients.values(), lower, upper, strict=True
        ):
            before = (*coefficient.bounds, coefficient.fixed)
            if coefficient.fixed and (
                (np.isfinite(low) and _solution_value(coefficient) < low)
                or (np.isfinite(high) and _solution_value(coefficient) > high)
            ):
                raise ValueError(f"Bounds exclude fixed coefficient {coefficient.name}")
            if np.isfinite(low):
                coefficient.setlb(
                    low if coefficient.lb is None else max(low, coefficient.lb)
                )
            if np.isfinite(high):
                coefficient.setub(
                    high if coefficient.ub is None else min(high, coefficient.ub)
                )

            _fix_single_value(coefficient, fractional_bits)
            _record_bound_change(coefficient, before)


class FarrowBound:
    """
    Bound actual coefficients, optionally only for selected subfilters.

    Keyword-only ``lower`` and ``upper`` are scalars or sequences with one entry per
    selected branch. Each branch entry is a scalar or a local-tap array, so
    unequal-length branches are supported. Entries follow ``subfilters`` order,
    or polynomial order when it is omitted. Bounds also support the nonzero-tap
    objective/constraint without an arbitrary big-M constant.

    Parameters
    ----------
    lower, upper : :class:`float` or :class:`~collections.abc.Sequence` of :obj:`~numpy.typing.ArrayLike`, optional
        Coefficient endpoints, with lower no greater than upper. None, NaN,
        and infinite entries leave that endpoint unbounded.
        Supply a scalar for all selected taps, or one scalar/local-tap array
        per selected branch, in selection order.
    subfilters : :class:`~collections.abc.Sequence` of :class:`int`, optional
        Selected polynomial branch indices. Defaults to all branches in order.
    tap_offsets : :class:`~collections.abc.Sequence` of :class:`int`, optional
        Physical starting tap of each selected branch, in selection order.
        Defaults to zero when plotting. Solver exports preserve these offsets.
    """

    def __init__(
        self,
        *,
        lower: float | Sequence[npt.ArrayLike] | None = None,
        upper: float | Sequence[npt.ArrayLike] | None = None,
        subfilters: Sequence[int] | None = None,
        tap_offsets: Sequence[int] | None = None,
    ) -> None:
        self.lower = self._limits(-np.inf if lower is None else lower)
        self.upper = self._limits(np.inf if upper is None else upper)
        if (
            isinstance(self.lower, float)
            and isinstance(self.upper, float)
            and np.isfinite(self.lower)
            and np.isfinite(self.upper)
            and self.lower > self.upper
        ):
            raise ValueError("coefficient bounds must have lower <= upper")
        self.subfilters = None if subfilters is None else tuple(subfilters)
        self.tap_offsets = None if tap_offsets is None else tuple(tap_offsets)

    def plot(
        self,
        ax: "Axes | None" = None,
        *,
        x_offset: float = 0.15,
        lengths: Sequence[int] | None = None,
        tap_offsets: Sequence[int] | None = None,
        **kwargs: object,
    ) -> None:
        r"""
        Plot all local-tap intervals with a small x-offset between subfilters.

        Parameters
        ----------
        ax : :class:`~matplotlib.axes.Axes`, optional
            Destination axes. Defaults to the current axes.
        x_offset : :class:`float`, default: 0.15
            Finite nonnegative spacing between branches in tap units. Shifts
            are centered around each physical tap. Zero aligns the branches.
        lengths : :class:`~collections.abc.Sequence` of :class:`int`, optional
            Local tap counts in selected-branch order. Inferred from array
            endpoints; required for scalar branch bounds.
        tap_offsets : :class:`~collections.abc.Sequence` of :class:`int`, optional
            Physical starting taps in selected-branch order. Overrides stored
            offsets; omitted offsets default to zero. Pass zeros for local-tap
            alignment when stored offsets are present.
        **kwargs : :class:`dict`
            Additional arguments for :meth:`~matplotlib.axes.Axes.vlines`, including
            :class:`~matplotlib.collections.LineCollection` properties,
            such as ``linewidth`` and ``alpha``. ``color`` or ``label``
            overrides the default for every branch.

        Notes
        -----
        For selected-branch position :math:`r` among :math:`B` branches,
        local tap :math:`n` is plotted at
        :math:`n+o_p+\left(r-\frac{B-1}{2}\right)\Delta x`.
        Here :math:`o_p` is the physical tap offset and :math:`\Delta x`
        is ``x_offset``. All local taps, including symmetric copies, are shown.
        Unbounded endpoints are omitted. No axes labels are set.
        """
        ax = _plot_axes(ax)
        if not np.isfinite(x_offset) or x_offset < 0:
            raise ValueError("x_offset must be finite and nonnegative")
        endpoints = [a for a in (self.lower, self.upper) if not isinstance(a, float)]
        if lengths is None:
            if not endpoints:
                raise ValueError("lengths is required for scalar branch bounds")
            count = len(endpoints[0])
            if any(len(a) != count for a in endpoints):
                raise ValueError("bounds must have one entry per selected subfilter")
            inferred = []
            for index in range(count):
                sizes = [a[index].size for a in endpoints if a[index].ndim == 1]
                if not sizes:
                    raise ValueError("lengths is required for scalar branch bounds")
                inferred.append(max(sizes))
            lengths = inferred
        lengths = tuple(lengths)
        if not lengths or any(
            isinstance(n, bool) or not isinstance(n, Integral) or n < 1 for n in lengths
        ):
            raise ValueError("lengths must contain positive integers")
        count = len(lengths)
        selected = tuple(range(count)) if self.subfilters is None else self.subfilters
        if len(selected) != count:
            raise ValueError("lengths must match selected subfilters")
        if len(set(selected)) != count or any(
            isinstance(p, bool) or not isinstance(p, Integral) or p < 0
            for p in selected
        ):
            raise ValueError("subfilters must contain distinct nonnegative integers")
        offsets = self.tap_offsets if tap_offsets is None else tuple(tap_offsets)
        offsets = (0,) * count if offsets is None else offsets
        if len(offsets) != count or any(
            isinstance(o, bool) or not isinstance(o, Integral) or o < 0 for o in offsets
        ):
            raise ValueError(
                "tap_offsets must contain one nonnegative integer per selected subfilter"
            )
        intervals = []
        for index, (p, length, offset) in enumerate(
            zip(selected, lengths, offsets, strict=True)
        ):
            lower = self._branch_limits(self.lower, index, count, length).copy()
            upper = self._branch_limits(self.upper, index, count, length).copy()
            lower[~np.isfinite(lower)] = np.nan
            upper[~np.isfinite(upper)] = np.nan
            if np.any(lower > upper):
                raise ValueError("coefficient bounds must have lower <= upper")
            shift = (index - (count - 1) / 2) * x_offset
            indices = np.arange(length) + offset + shift
            intervals.append((p, indices, lower, upper))
        if not any(
            np.any(np.isfinite(low) | np.isfinite(high))
            for _, _, low, high in intervals
        ):
            raise ValueError("at least one finite bound is required for plotting")
        for p, indices, lower, upper in intervals:
            if not np.any(np.isfinite(lower) | np.isfinite(upper)):
                continue
            style = dict(kwargs)
            color = style.pop("color", f"C{p}")
            style.setdefault("label", f"Subfilter {p}")
            _plot_intervals(ax, indices, lower, upper, color=color, **style)

    @staticmethod
    def _limits(
        value: float | Sequence[npt.ArrayLike],
    ) -> float | tuple[np.ndarray, ...]:
        if np.isscalar(value) or (isinstance(value, np.ndarray) and value.ndim == 0):
            return float(value)
        values = tuple(np.asarray(branch, dtype=float).copy() for branch in value)
        if not values or any(branch.ndim > 1 for branch in values):
            raise ValueError("coefficient bounds must contain branch scalars or arrays")
        return values

    @staticmethod
    def _branch_limits(
        values: float | tuple[np.ndarray, ...], index: int, count: int, length: int
    ) -> np.ndarray:
        if isinstance(values, float):
            return np.full(length, values)
        if len(values) != count:
            raise ValueError(
                "coefficient bounds must have one entry per selected subfilter"
            )
        try:
            return np.broadcast_to(values[index], (length,))
        except ValueError as exc:
            raise ValueError("branch bounds must match the subfilter length") from exc

    def apply_to(
        self, coefficients: pyo.Var, fractional_bits: Sequence[int | None]
    ) -> None:
        r"""
        Intersect native coefficient bounds, rounding to each branch's grid.

        Parameters
        ----------
        coefficients : :class:`~pyomo.core.base.var.Var`
            Coefficient variables indexed by branch and local tap.
        fractional_bits : :class:`~collections.abc.Sequence` of :class:`int` or :obj:`None`
            Precision :math:`F_p` per branch; None selects continuous values.
        """
        branches = [[] for _ in fractional_bits]
        for (p, _), var in coefficients.items():
            branches[p].append(var)
        selected = (
            list(range(len(branches)))
            if self.subfilters is None
            else list(self.subfilters)
        )
        if not selected or len(set(selected)) != len(selected):
            raise ValueError("subfilters must be nonempty and contain no duplicates")
        for p in selected:
            if isinstance(p, bool) or not isinstance(p, Integral) or p < 0:
                raise ValueError("subfilter index must be an integer >= 0")
            if p >= len(branches):
                raise ValueError("subfilter index is out of range")
        for index, p in enumerate(selected):
            scale = 2 ** (fractional_bits[p] or 0)
            lower = (
                self._branch_limits(self.lower, index, len(selected), len(branches[p]))
                * scale
            )
            upper = (
                self._branch_limits(self.upper, index, len(selected), len(branches[p]))
                * scale
            )
            lower = np.where(np.isfinite(lower), lower, -np.inf)
            upper = np.where(np.isfinite(upper), upper, np.inf)
            if np.any(lower > upper):
                raise ValueError("coefficient bounds must have lower <= upper")
            if fractional_bits[p] is not None:
                lower, upper = np.ceil(lower), np.floor(upper)
            for n in range(len(branches[p])):
                var = branches[p][n]
                before = (*var.bounds, var.fixed)
                lb = lower[n] if var.lb is None else max(lower[n], var.lb)
                ub = upper[n] if var.ub is None else min(upper[n], var.ub)
                if lb > ub:
                    raise ValueError("coefficient bounds have no feasible grid value")
                if var.fixed and not lb <= _solution_value(var) <= ub:
                    raise ValueError(f"Bounds exclude fixed coefficient {var.name}")
                var.setlb(float(lb) if np.isfinite(lb) else None)
                var.setub(float(ub) if np.isfinite(ub) else None)
                _fix_single_value(var, fractional_bits[p])
                _record_bound_change(var, before)


class ComplexBound:
    """
    Native independent FIR component bounds in physical coefficient units.

    Parameters
    ----------
    real, imag : :class:`~fird.bound.Bound`, optional
        Separate real and imaginary intervals in the designer's independent
        tap order. Omitted components remain unbounded. Both components use
        the designer's fractional precision; endpoints round inwards.
    """

    def __init__(self, *, real: Bound | None = None, imag: Bound | None = None) -> None:
        if any(
            value is not None and not isinstance(value, Bound) for value in (real, imag)
        ):
            raise TypeError("real and imag must be Bound objects or None")
        self.real, self.imag = real, imag

    def apply_to(
        self, real: pyo.Var, imag: pyo.Var, fractional_bits: int | None = None
    ) -> None:
        """
        Apply both component bounds to the independent grid variables.

        Parameters
        ----------
        real, imag : :class:`~pyomo.core.base.var.Var`
            Independent component variables, in the same tap order.
        fractional_bits : :class:`int`, optional
            Shared component precision. None selects continuous variables.
        """
        if self.real is not None:
            self.real.apply_to(real, fractional_bits)
        if self.imag is not None:
            self.imag.apply_to(imag, fractional_bits)


class FarrowComplexBound:
    """
    Native real and imaginary bounds for unequal-length Farrow branches.

    Parameters
    ----------
    real, imag : :class:`~fird.bound.FarrowBound`, optional
        Independent component intervals, each with its own branch selection.
        Values use physical coefficient units and branch-local tap order.
        The designer's per-branch precision applies to both components.
    """

    def __init__(
        self, *, real: FarrowBound | None = None, imag: FarrowBound | None = None
    ) -> None:
        if any(
            value is not None and not isinstance(value, FarrowBound)
            for value in (real, imag)
        ):
            raise TypeError("real and imag must be FarrowBound objects or None")
        self.real, self.imag = real, imag

    def apply_to(
        self, real: pyo.Var, imag: pyo.Var, fractional_bits: Sequence[int | None]
    ) -> None:
        """
        Apply component intervals using the corresponding branch grids.

        Parameters
        ----------
        real, imag : :class:`~pyomo.core.base.var.Var`
            Component variables indexed by branch and local tap.
        fractional_bits : :class:`~collections.abc.Sequence` of :class:`int` or :obj:`None`
            Precision of each branch, shared by both components.
        """
        if self.real is not None:
            self.real.apply_to(real, fractional_bits)
        if self.imag is not None:
            self.imag.apply_to(imag, fractional_bits)


class _FeasibilityObjective(Objective):
    _supports_adaptive_gain = True
    _supports_complex_response = True

    def __init__(self) -> None:
        pass

    def expression(
        self, problem: pyo.ConcreteModel, coefficients: pyo.Var, **kwargs: object
    ) -> float:
        return 0


class _FarrowFeasibilityObjective(FarrowObjective):
    _supports_complex_coefficients = True

    def add_to_problem(self, designer: FarrowDesigner) -> None:
        designer.problem.objective = pyo.Objective(expr=0)


class _CoefficientBoundSolver:
    def __init__(
        self, problem: pyo.ConcreteModel, coefficients: list, scales: Sequence[int]
    ) -> None:
        self.problem = problem
        self._coefficients = coefficients
        self._scales = tuple(scales)
        self._lower: np.ndarray | None = None
        self._upper: np.ndarray | None = None
        self.results: list[SolverResults] = []

    def solve(
        self,
        solver: str | OptSolver | None = None,
        *,
        assert_optimal: bool = False,
        solver_options: dict[str, object] | None = None,
        max_time: float | None = None,
        objective_scale: float = 1,
        constraint_scale: float = 1,
        log: LogDestination = False,
        verbose: bool = False,
    ) -> list[SolverResults]:
        """
        Minimize and maximize each coefficient over the same feasible set.

        Parameters
        ----------
        solver : :class:`str` or :class:`~pyomo.opt.base.solvers.OptSolver`, optional
            An explicit solver name or configured instance. By default use
            SCIP for quadratic constraints and HiGHS for linear constraints,
            including integer models.
        assert_optimal : :class:`bool`, default: False
            Use Pyomo's optimal termination assertion for each endpoint.
            Nonoptimal endpoints raise :class:`RuntimeError` in either mode.

            .. versionadded:: 0.2

        solver_options : :class:`dict`, optional
            Solver-native options for this call only. The log argument controls
            native logging settings.
        max_time : :class:`float`, optional
            Positive time limit in seconds per solver invocation. Overrides the
            corresponding native solver option when supplied.
        objective_scale : :class:`float`, default: 1
            Finite positive multiplier on each endpoint objective during its solve.
            Exported coefficient bounds retain their physical units, including
            when derived from global solver bounds. Raw solver results use
            scaled objective units.
        constraint_scale : :class:`float`, default: 1
            Finite positive multiplier on every active constraint body and its
            endpoints during each solve. Variable bounds and domains are unchanged.
            Both scales are temporary and expressions are restored on failure.
            See :ref:`solver-scaling` for numerical tolerance considerations.
        log : :class:`bool`, :class:`~io.TextIOBase`, or :class:`~logging.Logger`, default: False
            Suppress progress with False, stream to stdout with True, or send
            output to a writable text stream or logger (INFO level). Endpoint
            labels identify the coefficient and optimization direction.
            Supplied solver logging settings are restored after the call.
            Python warnings are controlled separately.
        verbose : :class:`bool`, default: False
            Include local DEBUG details such as individual variable fixings.
            Requires an enabled log destination; logger filters still apply.

        Returns
        -------
        :class:`list` of :class:`~pyomo.opt.results.results_.SolverResults`
            Minimum then maximum for each coefficient component optimized.
            Farrow results omit endpoints inferred from branch symmetry.

        Raises
        ------
        RuntimeError
            An endpoint is infeasible, unbounded, time-limited, or otherwise
            not solved to optimality. No bound constraint can be exported from
            an incomplete solve. Partial solver results remain in ``results``.

        Notes
        -----
        Constraints and variable domains are unchanged between endpoint solves.
        Their extrema generally correspond to different feasible filters.
        Results use actual coefficient units, not normalized gain or integer
        grid indices. Bounds are subject to solver tolerances; when available,
        global solver bounds are used to enclose endpoint optima.
        """
        objective_scale = _positive_scale(objective_scale, "objective_scale")
        constraint_scale = _positive_scale(constraint_scale, "constraint_scale")
        self._lower = self._upper = None
        self.results = []
        _refresh_sparsity_bounds(self.problem)
        if solver is None:
            solver = _default_solver(self.problem)
        if isinstance(solver, str):
            solver = pyo.SolverFactory(solver)
        with (
            _solver_logging(solver, log, verbose, solver_options, max_time) as progress,
            _solver_scaling(self.problem, constraint_scale=constraint_scale),
        ):
            _model_progress(self.problem, progress)
            progress.info(
                "Computing %d coefficient endpoints with %s",
                2 * len(self._coefficients),
                _solver_name(solver),
            )
            lower, upper = [], []
            for var, scale in zip(self._coefficients, self._scales, strict=True):
                for sense, endpoints in ((pyo.minimize, lower), (pyo.maximize, upper)):
                    label = "minimum" if sense == pyo.minimize else "maximum"
                    progress.info("%s %s", label, var.name)
                    self.problem.objective.set_value(var / scale)
                    self.problem.objective.sense = sense
                    try:
                        with _solver_scaling(self.problem, objective_scale):
                            result = solver.solve(
                                self.problem, load_solutions=False, tee=progress.tee
                            )
                        self.results.append(result)
                        _checked_result(result, assert_optimal, require_optimal=True)
                        self.problem.solutions.load_from(result)
                        value = float(_solution_value(var))
                        if var.is_integer():
                            value = round(value) / scale
                        else:
                            value /= scale
                        # The incumbent is an inner endpoint. Prefer the global
                        # bound in the enclosing direction when one is supplied.
                        name = "lower_bound" if sense == pyo.minimize else "upper_bound"
                        bound = getattr(result.problem, name, None)
                        try:
                            bound = float(bound) / objective_scale
                        except (TypeError, ValueError):
                            bound = np.nan
                        if (
                            result.solver.termination_condition
                            == pyo.TerminationCondition.locallyOptimal
                            and not np.isfinite(bound)
                        ):
                            raise RuntimeError(f"Local optimum without a finite {name}")
                        if np.isfinite(bound):
                            if var.is_integer():
                                bound = (
                                    np.ceil(bound * scale)
                                    if sense == pyo.minimize
                                    else np.floor(bound * scale)
                                ) / scale
                            value = (
                                min(value, bound)
                                if sense == pyo.minimize
                                else max(value, bound)
                            )
                        if not np.isfinite(value):
                            raise RuntimeError("nonfinite coefficient endpoint")
                    except Exception as exc:
                        raise RuntimeError(
                            f"Could not solve {label} of {var.name}: {exc}"
                        ) from exc
                    endpoints.append(value)
                    progress.info("%s %s = %.12g", label, var.name, value)
            self._lower, self._upper = np.asarray(lower), np.asarray(upper)
            return list(self.results)

    def _bounds(self) -> tuple[np.ndarray, np.ndarray]:
        if self._lower is None or self._upper is None:
            raise RuntimeError(
                "Call solve() successfully before requesting coefficient bounds"
            )
        return self._lower.copy(), self._upper.copy()

    def _component_bounds(
        self, component: Literal["real", "imag"] | None
    ) -> tuple[np.ndarray, np.ndarray]:
        if component is None:
            if self.coefficient_domain is CoefficientDomain.COMPLEX:
                raise ValueError(
                    "Select component='real' or component='imag' for complex coefficient bounds"
                )
            component = "real"
        if component not in ("real", "imag"):
            raise ValueError("component must be 'real' or 'imag'")
        if (
            component == "imag"
            and self.coefficient_domain is not CoefficientDomain.COMPLEX
        ):
            raise ValueError("imaginary component bounds require complex coefficients")
        lower, upper = self._bounds()
        if self.coefficient_domain is CoefficientDomain.COMPLEX:
            midpoint = len(lower) // 2
            selected = (
                slice(0, midpoint) if component == "real" else slice(midpoint, None)
            )
            return lower[selected], upper[selected]
        return lower, upper

    @staticmethod
    def _padding(padding: float) -> float:
        if not np.isfinite(padding) or padding < 0:
            raise ValueError("padding must be finite and nonnegative")
        return float(padding)


class BoundSolver(_CoefficientBoundSolver):
    r"""
    Bound each independent FIR coefficient subject to a set of constraints.

    Parameters follow :class:`~fird.designer.FIRDesigner` without an objective: ``filter_order`` and
    ``constraints``, plus its keyword-only bounds, fractional_bits, symmetry,
    cascade_filter, period, gain, unity_gain, and bigM settings. Constraints are the same
    instances used for design. Symmetric copies are represented once, ordered
    from the center outwards, as in :class:`~fird.bound.Bound`. Unsymmetric
    coefficients use causal tap order.

    This performs two optimization solves per independent real coefficient,
    or four per complex coefficient (all real endpoints, then imaginary). It does
    not optimize filter order or relax fixed-point/sparsity requirements.

    Parameters
    ----------
    filter_order : :class:`int`
        Nonnegative order of the FIR filter.
    constraints : :class:`~fird.constraint.Constraint` or :class:`~collections.abc.Sequence` of :class:`~fird.constraint.Constraint`, optional
        Constraints defining the feasible coefficient set. When ``cascade_filter``
        is ``None``, use this argument; there is no stage/cascade distinction.
    designed_constraints : :class:`~fird.constraint.Constraint` or :class:`~collections.abc.Sequence` of :class:`~fird.constraint.Constraint`, optional
        Limits on the designed stage alone when ``cascade_filter`` is not ``None``,
        as in :class:`~fird.designer.FIRDesigner`.
    total_constraints : :class:`~fird.constraint.Constraint` or :class:`~collections.abc.Sequence` of :class:`~fird.constraint.Constraint`, optional
        Limits including the known cascade when ``cascade_filter`` is not ``None``,
        as in :class:`~fird.designer.FIRDesigner`.
    bounds : :class:`~fird.bound.Bound` or :class:`~fird.bound.ComplexBound`, optional
        Initial native coefficient bounds, as in :class:`~fird.designer.FIRDesigner`.
    fractional_bits : :class:`int`, optional
        Nonnegative fractional-bit count. None uses continuous coefficients.
    coefficient_domain : :class:`~fird.domain.CoefficientDomain` or {"real", "complex"}, default: CoefficientDomain.REAL
        Complex designs bound real and imaginary components separately.
        Specify the component explicitly when calling get_bounds.
    symmetry : :class:`~fird.symmetry.Symmetry` or {"none", "even", "odd", "conjugate"}, optional
        Tap symmetry, as in :class:`~fird.designer.FIRDesigner`. Defaults to
        even symmetry for real coefficients and no symmetry for complex coefficients.
        Independent taps use causal order; symmetric taps use center-out order.
    phase : :obj:`None`, optional
        Reserved for :class:`~fird.designer.FIRDesigner` signature compatibility.
        Bound solvers reject both :class:`~fird.magnitude.Phase` modes, whether
        specified as enum members or strings.
    magnitude_formulation : :class:`~fird.magnitude.MagnitudeFormulation` or {"auto", "autocorrelation", "taps"}, default: MagnitudeFormulation.AUTO
        Reserved for :class:`~fird.designer.FIRDesigner` signature compatibility. Nondefault selections
        require a magnitude phase mode, which bound solvers reject.
    minimum_phase_radius : :class:`float`, default: 0.999999
        Reserved for :class:`~fird.designer.FIRDesigner` signature compatibility; unused without a
        magnitude phase mode.
    spectral_floor : :class:`float`, default: 1e-8
        Reserved for :class:`~fird.designer.FIRDesigner` signature compatibility; unused without a
        magnitude phase mode.
    cascade_filter : :obj:`~numpy.typing.ArrayLike`, optional
        Numerator of the known filter cascaded with the designed FIR.
    cascade_denominator : :obj:`~numpy.typing.ArrayLike`, optional
        Denominator of the known filter, as in :class:`~fird.designer.FIRDesigner`.
    period : :class:`int`, default: 1
        Filter period relative to the frequency specification.
    gain : :class:`float`, default: 1
        Positive coefficient gain used to normalize response specifications.
    unity_gain : :class:`bool`, default: True
        If False, bound coefficients over the shared adaptive gain range
        :math:`\left[\frac{2}{3},\frac{4}{3}\right]` times ``gain``.
        Requires fixed-point coefficients. Use the
        same setting in the final design and for bounds used in CSD/SPT
        statistics. Returned endpoints remain in actual coefficient units.
    digit_correlations : :class:`bool`, default: True
        Fix constant CSD sign indicators and link equal or complementary
        indicators within each coefficient component. False skips these
        inferences without changing the feasible designs.
    bigM : :class:`float`, default: 100
        Bound on actual coefficient magnitudes used by sparsity constraints.
    """

    def __init__(
        self,
        filter_order: int,
        constraints: Constraint | Sequence[Constraint] | None = None,
        *,
        designed_constraints: Constraint | Sequence[Constraint] | None = None,
        total_constraints: Constraint | Sequence[Constraint] | None = None,
        bounds: "Bound | ComplexBound | None" = None,
        fractional_bits: int | None = None,
        coefficient_domain: _CoefficientDomain = CoefficientDomain.REAL,
        symmetry: _FIRSymmetry | None = None,
        phase: _Phase | None = None,
        magnitude_formulation: _MagnitudeFormulation = MagnitudeFormulation.AUTO,
        minimum_phase_radius: float = 0.999999,
        spectral_floor: float = 1e-8,
        cascade_filter: npt.ArrayLike | None = None,
        cascade_denominator: npt.ArrayLike | None = None,
        period: int = 1,
        gain: float = 1,
        unity_gain: bool = True,
        digit_correlations: bool = True,
        bigM: float = 100,
    ) -> None:
        if phase is not None:
            raise ValueError(
                "coefficient-bound solvers do not support magnitude phase modes"
            )
        if (
            isinstance(filter_order, bool)
            or not isinstance(filter_order, Integral)
            or filter_order < 0
        ):
            raise ValueError("filter_order must be a nonnegative integer")
        if fractional_bits is not None and (
            isinstance(fractional_bits, bool)
            or not isinstance(fractional_bits, Integral)
            or fractional_bits < 0
        ):
            raise ValueError("fractional_bits must be a nonnegative integer or None")
        designer = FIRDesigner(
            filter_order,
            _FeasibilityObjective(),
            constraints,
            designed_constraints=designed_constraints,
            total_constraints=total_constraints,
            bounds=bounds,
            fractional_bits=fractional_bits,
            digit_correlations=digit_correlations,
            coefficient_domain=coefficient_domain,
            symmetry=symmetry,
            magnitude_formulation=magnitude_formulation,
            minimum_phase_radius=minimum_phase_radius,
            spectral_floor=spectral_floor,
            cascade_filter=cascade_filter,
            cascade_denominator=cascade_denominator,
            period=period,
            gain=gain,
            unity_gain=unity_gain,
            bigM=bigM,
        )
        coefficients = list(designer._coefficients.values())
        self.coefficient_domain = designer.coefficient_domain
        self._symmetry = designer.symmetry
        if self.coefficient_domain is CoefficientDomain.COMPLEX:
            coefficients += list(designer._imag_coefficients.values())
        self._odd_length = filter_order % 2 == 0
        super().__init__(
            designer._problem,
            coefficients,
            [2 ** (fractional_bits or 0)] * len(coefficients),
        )

    @property
    def symmetry(self) -> Symmetry:
        """Resolved tap symmetry of the bounded filter."""
        return self._symmetry

    def get_bounds(
        self, *, component: Literal["real", "imag"] | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Return copies of lower and upper arrays in independent coefficient order.

        Parameters
        ----------
        component : {"real", "imag"}, optional
            Required for complex designs; defaults to real for real designs.
            Values use actual component units, including gain and grid scaling.
        """
        return self._component_bounds(component)

    def to_bound(self, *, padding: float = 1e-7) -> Bound | ComplexBound:
        """
        Export solved intervals for ``FIRDesigner(bounds=...)`` in physical units.

        Padding expands endpoints to accommodate solver tolerances. Retain the
        original constraints, which encode correlations between coefficients.
        Reuse with the same coefficient order and design settings.
        Complex designs export both components through :class:`~fird.bound.ComplexBound`. Unsymmetric
        real designs must use get_bounds and custom tap constraints.

        Parameters
        ----------
        padding : :class:`float`, default: 1e-7
            Finite nonnegative expansion of each endpoint in coefficient units.
        """
        if (
            self.coefficient_domain is CoefficientDomain.REAL
            and self._symmetry is Symmetry.NONE
        ):
            raise ValueError(
                "to_bound() requires real symmetric coefficients; use get_bounds() "
                "and custom component constraints for unsymmetric real designs"
            )
        padding = self._padding(padding)

        def component_bound(component: Literal["real", "imag"]) -> Bound:
            lower, upper = self.get_bounds(component=component)
            symmetry = self._symmetry
            if symmetry is Symmetry.CONJUGATE:
                symmetry = Symmetry.EVEN if component == "real" else Symmetry.ODD
            return Bound(
                lower=lower - padding,
                upper=upper + padding,
                odd_length=self._odd_length,
                symmetry=symmetry,
            )

        real = component_bound("real")
        if self.coefficient_domain is CoefficientDomain.COMPLEX:
            return ComplexBound(real=real, imag=component_bound("imag"))
        return real


class FarrowBoundSolver(_CoefficientBoundSolver):
    """
    Bound every local Farrow coefficient, preserving unequal branch lengths.

    Parameters follow :class:`~fird.farrow.FarrowDesigner` without an objective: ``lengths`` and
    ``constraints``, plus bounds, tap_offsets, fractional_bits, symmetry, base_delay,
    and gain. All branch coefficients are bounded, including symmetric copies.
    Only one component of each mirrored tap pair needs endpoint solves per
    real or imaginary part. Antisymmetric center components have zero bounds.
    All real
    component endpoints precede all imaginary endpoints. The default solver is SCIP for quadratic
    response bounds and HiGHS for linear specifications, including MILP.

    Parameters
    ----------
    lengths : :class:`~collections.abc.Sequence` of :class:`int`
        Number of local taps per polynomial branch.
    constraints : :class:`~fird.farrow.FarrowConstraint` or :class:`~collections.abc.Sequence` of :class:`~fird.farrow.FarrowConstraint`, optional
        Constraints defining the feasible coefficient set.
    bounds : :class:`~fird.bound.FarrowBound` or :class:`~fird.bound.FarrowComplexBound`, optional
        Initial native coefficient bounds, as in :class:`~fird.farrow.FarrowDesigner`.
    tap_offsets : :class:`~collections.abc.Sequence` of :class:`int`, optional
        Nonnegative branch starts; omitted offsets center the branches as in
        :class:`~fird.farrow.FarrowDesigner`.
    fractional_bits : :class:`int` or :class:`~collections.abc.Sequence` of :class:`int` or :obj:`None`, optional
        Fractional bits per branch. None uses continuous coefficients.
    coefficient_domain : :class:`~fird.domain.CoefficientDomain` or {"real", "complex"}, default: CoefficientDomain.REAL
        Complex designs bound real and imaginary components separately.
        Specify the component explicitly when calling get_bounds.
    symmetry : :class:`~fird.symmetry.Symmetry` or {"none", "alternating", "conjugate"} or :class:`~collections.abc.Sequence`, optional
        Branch symmetry, as in :class:`~fird.farrow.FarrowDesigner`. Defaults to no symmetry.
    base_delay : :class:`float`, optional
        Fixed target delay; defaults to half the largest occupied tap index.
    digit_correlations : :class:`bool`, default: True
        Fix constant CSD sign indicators and link equal or complementary
        indicators within each coefficient component. False skips these
        inferences without changing the feasible designs.
    gain : :class:`float`, default: 1
        Positive coefficient gain used to normalize response specifications.
    """

    def __init__(
        self,
        lengths: Sequence[int],
        constraints: FarrowConstraint | Sequence[FarrowConstraint] | None = None,
        *,
        bounds: "FarrowBound | FarrowComplexBound | None" = None,
        tap_offsets: Sequence[int] | None = None,
        fractional_bits: int | Sequence[int | None] | None = None,
        coefficient_domain: _CoefficientDomain = CoefficientDomain.REAL,
        symmetry: _FarrowSymmetry | None = None,
        base_delay: float | None = None,
        digit_correlations: bool = True,
        gain: float = 1,
    ) -> None:
        designer = FarrowDesigner(
            lengths,
            _FarrowFeasibilityObjective(),
            constraints,
            bounds=bounds,
            tap_offsets=tap_offsets,
            fractional_bits=fractional_bits,
            digit_correlations=digit_correlations,
            coefficient_domain=coefficient_domain,
            symmetry=symmetry,
            base_delay=base_delay,
            gain=gain,
        )
        self.symmetry = designer.symmetry
        self.lengths = designer.lengths
        self.tap_offsets = designer.tap_offsets
        self.coefficient_domain = designer.coefficient_domain
        components = [designer.problem.coefficients]
        if self.coefficient_domain is CoefficientDomain.COMPLEX:
            components.append(designer.problem.coefficients_imag)
        coefficients, scales = [], []
        indices, signs = [], []
        for variables in components:
            for p, (length, kind) in enumerate(
                zip(self.lengths, designer.symmetry, strict=True)
            ):
                odd = kind is Symmetry.ODD or (
                    kind is Symmetry.CONJUGATE and variables is not components[0]
                )
                start = len(coefficients)
                for n in range(length):
                    mirror = length - 1 - n if kind is not Symmetry.NONE else n
                    if n == mirror and odd:
                        indices.append(-1)  # Appended zero in _bounds.
                        signs.append(1)
                        continue
                    if n <= mirror:
                        coefficients.append(variables[p, n])
                        scales.append(designer._scales[p])
                    indices.append(start + min(n, mirror))
                    signs.append(-1 if odd and n > mirror else 1)
        if not coefficients:
            # Even an entirely structural-zero layout can have infeasible constraints.
            coefficients.append(designer.problem.coefficients[0, 0])
            scales.append(designer._scales[0])
        self._endpoint_indices = np.asarray(indices)
        self._endpoint_signs = np.asarray(signs)
        super().__init__(designer.problem, coefficients, scales)

    def _bounds(self) -> tuple[np.ndarray, np.ndarray]:
        lower, upper = super()._bounds()
        lo = np.append(lower, 0.0)[self._endpoint_indices]
        hi = np.append(upper, 0.0)[self._endpoint_indices]
        negate = self._endpoint_signs < 0
        return np.where(negate, -hi, lo), np.where(negate, -lo, hi)

    def get_bounds(
        self, *, component: Literal["real", "imag"] | None = None
    ) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
        """
        Return lower and upper tuples of local-tap arrays by branch.

        Parameters
        ----------
        component : {"real", "imag"}, optional
            Required for complex designs; defaults to real for real designs.
            Each branch retains its own precision, offsets are not padded.
        """
        lower, upper = self._component_bounds(component)
        splits = np.cumsum(self.lengths)[:-1]
        return tuple(np.split(lower, splits)), tuple(np.split(upper, splits))

    def to_bound(self, *, padding: float = 1e-7) -> FarrowBound | FarrowComplexBound:
        """
        Return per-tap bounds for ``FarrowDesigner(bounds=...)``.

        Padding expands endpoints in actual coefficient units; see
        :meth:`~fird.bound.BoundSolver.to_bound`. Reuse with the same branch layout, precision,
        symmetry, and gain, and retain the original constraints.
        Complex designs export both component intervals in :class:`~fird.bound.FarrowComplexBound`;
        no imaginary endpoints are discarded.

        Parameters
        ----------
        padding : :class:`float`, default: 1e-7
            Finite nonnegative expansion of each endpoint in coefficient units.
        """
        padding = self._padding(padding)

        def component_bound(component: Literal["real", "imag"]) -> FarrowBound:
            lower, upper = self.get_bounds(component=component)
            return FarrowBound(
                lower=tuple(branch - padding for branch in lower),
                upper=tuple(branch + padding for branch in upper),
                tap_offsets=self.tap_offsets,
            )

        real = component_bound("real")
        if self.coefficient_domain is CoefficientDomain.COMPLEX:
            return FarrowComplexBound(real=real, imag=component_bound("imag"))
        return real
