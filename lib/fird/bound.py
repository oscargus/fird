"""Find reusable coefficient bounds by optimizing each endpoint separately."""

from collections.abc import Sequence
from numbers import Integral

import numpy as np
import numpy.typing as npt
import pyomo.environ as pyo
from pyomo.opt import OptSolver, SolverResults

from fird.constraint import Constraint
from fird.designer import FIRDesigner
from fird.farrow import (
    FarrowConstraint,
    FarrowDesigner,
    FarrowObjective,
)
from fird.objective import Objective
from fird.util import coefficient_value_statistics


def _fix_single_value(coefficient: pyo.Var, fractional_bits: int | None) -> None:
    """Fix singleton bounded intervals, accounting for coefficient precision."""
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
    Bounds on independent FIR coefficients, ordered from the center outwards.

    Keyword-only ``lower`` and ``upper`` are scalars or one-dimensional arrays with one
    entry per independent coefficient. None, NaN and infinite entries leave
    that endpoint unbounded. Values use actual coefficient units, including
    gain. Fixed-point endpoints are rounded inwards to the coefficient grid.
    With :math:`F` fractional bits and :math:`q_i=2^F c_i`, the native
    integer bounds are :math:`\left\lceil2^F l_i\right\rceil\leq q_i\leq\left\lfloor2^F u_i\right\rfloor`.
    Instances can be reused with compatible designs.

    Parameters
    ----------
    lower, upper : scalar or array-like, optional
        Physical coefficient endpoints :math:`l_i` and :math:`u_i`, given
        as scalars or one entry per independent coefficient. Omitted,
        infinite, or NaN endpoints leave that side unbounded.
    """

    __slots__ = ("_lower", "_upper")

    def __init__(
        self,
        *,
        lower: npt.ArrayLike | None = None,
        upper: npt.ArrayLike | None = None,
    ) -> None:
        self._upper = None if upper is None else np.array(upper, dtype=float, copy=True)
        self._lower = None if lower is None else np.array(lower, dtype=float, copy=True)

    def apply_to(
        self, coefficients: pyo.Var, fractional_bits: int | None = None
    ) -> None:
        r"""
        Intersect coefficient variable bounds with these intervals.

        Parameters
        ----------
        coefficients : pyomo.environ.Var
            Independent coefficient variables, using integer grid indices
            :math:`q_i` for fixed-point designs.
        fractional_bits : int, optional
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
            if coefficient.fixed and (
                (np.isfinite(low) and pyo.value(coefficient) < low)
                or (np.isfinite(high) and pyo.value(coefficient) > high)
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
    lower, upper : float or sequence of array-like, optional
        Coefficient endpoints, with lower no greater than upper. None, NaN,
        and infinite entries leave that endpoint unbounded.
        Supply a scalar for all selected taps, or one scalar/local-tap array
        per selected branch, in selection order.
    subfilters : sequence of int, optional
        Selected polynomial branch indices. Defaults to all branches in order.
    """

    def __init__(
        self,
        *,
        lower: float | Sequence[npt.ArrayLike] | None = None,
        upper: float | Sequence[npt.ArrayLike] | None = None,
        subfilters: Sequence[int] | None = None,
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
        coefficients : pyomo.environ.Var
            Coefficient variables indexed by branch and local tap.
        fractional_bits : sequence of int or None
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
                lb = lower[n] if var.lb is None else max(lower[n], var.lb)
                ub = upper[n] if var.ub is None else min(upper[n], var.ub)
                if lb > ub:
                    raise ValueError("coefficient bounds have no feasible grid value")
                if var.fixed and not lb <= pyo.value(var) <= ub:
                    raise ValueError(f"Bounds exclude fixed coefficient {var.name}")
                var.setlb(float(lb) if np.isfinite(lb) else None)
                var.setub(float(ub) if np.isfinite(ub) else None)
                _fix_single_value(var, fractional_bits[p])


class _FeasibilityObjective(Objective):
    def __init__(self) -> None:
        pass

    def add_to_problem(
        self, problem: pyo.ConcreteModel, coefficients: pyo.Var, **kwargs: object
    ) -> None:
        problem.objective = pyo.Objective(expr=0)


class _FarrowFeasibilityObjective(FarrowObjective):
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

    def solve(self, solver: str | OptSolver | None = None) -> list[SolverResults]:
        """
        Minimize and maximize each coefficient over the same feasible set.

        Parameters
        ----------
        solver : str or :class:`~pyomo.opt.base.solvers.OptSolver`, optional
            An explicit solver name or configured instance. By default use
            SCIP for quadratic constraints and HiGHS for linear constraints,
            including integer models. String-created default solvers are quiet.

        Returns
        -------
        list of :class:`~pyomo.opt.results.results_.SolverResults`
            Two results per coefficient, minimum then maximum, in get_bounds
            order. Every coefficient is solved, including fixed coefficients.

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
        self._lower = self._upper = None
        self.results = []
        if solver is None:
            quadratic = any(
                c.body.polynomial_degree() not in (0, 1)
                for c in self.problem.component_data_objects(
                    pyo.Constraint, active=True
                )
            )
            solver = "scip_direct" if quadratic else "highs"
        if isinstance(solver, str):
            name = solver
            solver = pyo.SolverFactory(name)
            if name in ("scip_direct", "scip_persistent"):
                solver.options.setdefault("display/verblevel", 0)
            elif name == "highs":
                solver.options.setdefault("output_flag", False)
        lower, upper = [], []
        for var, scale in zip(self._coefficients, self._scales, strict=True):
            for sense, endpoints in ((pyo.minimize, lower), (pyo.maximize, upper)):
                label = "minimum" if sense == pyo.minimize else "maximum"
                self.problem.objective.set_value(var / scale)
                self.problem.objective.sense = sense
                try:
                    result = solver.solve(self.problem, load_solutions=False)
                    self.results.append(result)
                    if not pyo.check_optimal_termination(result):
                        raise RuntimeError(str(result.solver.termination_condition))
                    self.problem.solutions.load_from(result)
                    value = float(pyo.value(var))
                    if var.is_integer():
                        value = round(value) / scale
                    else:
                        value /= scale
                    # The incumbent is an inner endpoint. Prefer the global
                    # bound in the enclosing direction when one is supplied.
                    name = "lower_bound" if sense == pyo.minimize else "upper_bound"
                    bound = getattr(result.problem, name, None)
                    try:
                        bound = float(bound)
                    except (TypeError, ValueError):
                        bound = np.nan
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
        self._lower, self._upper = np.asarray(lower), np.asarray(upper)
        return list(self.results)

    def _bounds(self) -> tuple[np.ndarray, np.ndarray]:
        if self._lower is None or self._upper is None:
            raise RuntimeError(
                "Call solve() successfully before requesting coefficient bounds"
            )
        return self._lower.copy(), self._upper.copy()

    @staticmethod
    def _padding(padding: float) -> float:
        if not np.isfinite(padding) or padding < 0:
            raise ValueError("padding must be finite and nonnegative")
        return float(padding)


class BoundSolver(_CoefficientBoundSolver):
    """
    Bound each independent FIR coefficient subject to a set of constraints.

    Parameters follow :class:`~fird.designer.FIRDesigner` without an objective: ``filter_order`` and
    ``constraints``, plus its keyword-only bounds, fractional_bits, even_symmetry,
    cascade_filter, period, gain, and bigM settings. Constraints are the same
    instances used for design. Symmetric copies are represented once, ordered
    from the center outwards, as in :class:`~fird.bound.Bound`.

    This performs two optimization solves per independent coefficient. It does
    not optimize filter order or relax fixed-point/sparsity requirements.

    Parameters
    ----------
    filter_order : int
        Nonnegative order of the FIR filter.
    constraints : :class:`~fird.constraint.Constraint` or sequence of :class:`~fird.constraint.Constraint`, optional
        Constraints defining the feasible coefficient set.
    bounds : :class:`~fird.bound.Bound`, optional
        Initial native coefficient bounds, as in :class:`~fird.designer.FIRDesigner`.
    fractional_bits : int, optional
        Nonnegative fractional-bit count. None uses continuous coefficients.
    even_symmetry : bool, default: True
        Use even symmetry; False uses odd symmetry.
    cascade_filter : array-like, optional
        Impulse response of a filter cascaded with the designed filter.
    period : int, default: 1
        Filter period relative to the frequency specification.
    gain : float, default: 1
        Positive coefficient gain used to normalize response specifications.
    bigM : float, default: 100
        Bound on actual coefficient magnitudes used by sparsity constraints.
    """

    def __init__(
        self,
        filter_order: int,
        constraints: Constraint | Sequence[Constraint] | None = None,
        *,
        bounds: "Bound | None" = None,
        fractional_bits: int | None = None,
        even_symmetry: bool = True,
        cascade_filter: npt.ArrayLike | None = None,
        period: int = 1,
        gain: float = 1,
        bigM: float = 100,
    ) -> None:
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
            bounds=bounds,
            fractional_bits=fractional_bits,
            even_symmetry=even_symmetry,
            cascade_filter=cascade_filter,
            period=period,
            gain=gain,
            bigM=bigM,
        )
        coefficients = list(designer._coefficients.values())
        super().__init__(
            designer._problem,
            coefficients,
            [2 ** (fractional_bits or 0)] * len(coefficients),
        )

    def get_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Return copies of (lower, upper) arrays in independent coefficient order."""
        return self._bounds()

    def to_bound(self, *, padding: float = 1e-7) -> Bound:
        """
        Export solved intervals for ``FIRDesigner(bounds=...)`` in physical units.

        Padding expands endpoints to accommodate solver tolerances. Retain the
        original constraints, which encode correlations between coefficients.
        Reuse with the same coefficient order and design settings.

        Parameters
        ----------
        padding : float, default: 1e-7
            Finite nonnegative expansion of each endpoint in coefficient units.
        """
        lower, upper = self._bounds()
        padding = self._padding(padding)
        return Bound(lower=lower - padding, upper=upper + padding)


class FarrowBoundSolver(_CoefficientBoundSolver):
    """
    Bound every local Farrow coefficient, preserving unequal branch lengths.

    Parameters follow :class:`~fird.farrow.FarrowDesigner` without an objective: ``lengths`` and
    ``constraints``, plus bounds, tap_offsets, fractional_bits, symmetry, base_delay,
    and gain. All branch coefficients are bounded, including symmetric copies.
    There are two solves per local tap. The default solver is SCIP for quadratic
    response bounds and HiGHS for linear specifications, including MILP.

    Parameters
    ----------
    lengths : sequence of int
        Number of local taps per polynomial branch.
    constraints : :class:`~fird.farrow.FarrowConstraint` or sequence of :class:`~fird.farrow.FarrowConstraint`, optional
        Constraints defining the feasible coefficient set.
    bounds : :class:`~fird.bound.FarrowBound`, optional
        Initial native coefficient bounds, as in :class:`~fird.farrow.FarrowDesigner`.
    tap_offsets : sequence of int, optional
        Nonnegative starting tap of each branch; defaults to zero.
    fractional_bits : int or sequence of int or None, optional
        Fractional bits per branch. None uses continuous coefficients.
    symmetry : {None, "alternating"} or sequence, optional
        Branch symmetry, as in :class:`~fird.farrow.FarrowDesigner`. Defaults to no symmetry.
    base_delay : float, optional
        Fixed target delay; defaults to half the largest occupied tap index.
    gain : float, default: 1
        Positive coefficient gain used to normalize response specifications.
    """

    def __init__(
        self,
        lengths: Sequence[int],
        constraints: FarrowConstraint | Sequence[FarrowConstraint] | None = None,
        *,
        bounds: "FarrowBound | None" = None,
        tap_offsets: Sequence[int] | None = None,
        fractional_bits: int | Sequence[int | None] | None = None,
        symmetry: str | Sequence[str | None] | None = None,
        base_delay: float | None = None,
        gain: float = 1,
    ) -> None:
        designer = FarrowDesigner(
            lengths,
            _FarrowFeasibilityObjective(),
            constraints,
            bounds=bounds,
            tap_offsets=tap_offsets,
            fractional_bits=fractional_bits,
            symmetry=symmetry,
            base_delay=base_delay,
            gain=gain,
        )
        self.lengths = designer.lengths
        super().__init__(
            designer.problem,
            list(designer.problem.coefficients.values()),
            [designer._scales[p] for p, _ in designer.problem.coefficients],
        )

    def get_bounds(self) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
        """Return (lower, upper), each a tuple of local-tap arrays by branch."""
        lower, upper = self._bounds()
        splits = np.cumsum(self.lengths)[:-1]
        return tuple(np.split(lower, splits)), tuple(np.split(upper, splits))

    def to_bound(self, *, padding: float = 1e-7) -> FarrowBound:
        """
        Return per-tap bounds for ``FarrowDesigner(bounds=...)``.

        Padding expands endpoints in actual coefficient units; see
        :meth:`~fird.bound.BoundSolver.to_bound`. Reuse with the same branch layout, precision,
        symmetry, and gain, and retain the original constraints.

        Parameters
        ----------
        padding : float, default: 1e-7
            Finite nonnegative expansion of each endpoint in coefficient units.
        """
        lower, upper = self.get_bounds()
        padding = self._padding(padding)
        return FarrowBound(
            lower=tuple(branch - padding for branch in lower),
            upper=tuple(branch + padding for branch in upper),
        )
