"""Find reusable coefficient bounds by optimizing each endpoint separately."""

from collections.abc import Sequence
from numbers import Integral

import numpy as np
import numpy.typing as npt
import pyomo.environ as pyo
from pyomo.opt import OptSolver, SolverResults

from fird.constraint import CoefficientBoundConstraint, Constraint
from fird.designer import FIRDesigner
from fird.farrow import (
    FarrowCoefficientBoundConstraint,
    FarrowConstraint,
    FarrowDesigner,
    FarrowObjective,
)
from fird.objective import Objective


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


class _CoefficientBounder:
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


class Bounder(_CoefficientBounder):
    """
    Bound each independent FIR coefficient subject to a set of constraints.

    Parameters follow FIRDesigner without an objective: ``filter_order`` and
    ``constraints``, plus its keyword-only fractional_bits, even_symmetry,
    cascade_filter, period, gain, and bigM settings. Constraints are the same
    instances used for design. Symmetric copies are represented once, ordered
    from the center outwards, as in CoefficientBoundConstraint.

    This performs two optimization solves per independent coefficient. It does
    not optimize filter order or relax fixed-point/sparsity requirements.

    Parameters
    ----------
    filter_order : int
        Nonnegative order of the FIR filter.
    constraints : :class:`~fird.constraint.Constraint` or sequence of :class:`~fird.constraint.Constraint`, optional
        Constraints defining the feasible coefficient set.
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

    def to_constraint(self, *, padding: float = 1e-7) -> CoefficientBoundConstraint:
        """
        Return solved bounds as a reusable CoefficientBoundConstraint.

        ``padding`` expands both endpoints in actual coefficient units to
        accommodate numerical tolerances. Default is 1e-7; set zero to use raw
        endpoints. Adjust it for your solver tolerances and coefficient scale.
        Use the constraint with the same coefficient order and design settings.
        The original constraints are still needed: a bounding box does not
        encode the correlations between coefficients.

        Parameters
        ----------
        padding : float, default: 1e-7
            Finite nonnegative expansion of each endpoint in coefficient units.
        """
        lower, upper = self._bounds()
        padding = self._padding(padding)
        return CoefficientBoundConstraint(lower=lower - padding, upper=upper + padding)


class FarrowBounder(_CoefficientBounder):
    """
    Bound every local Farrow coefficient, preserving unequal branch lengths.

    Parameters follow FarrowDesigner without an objective: ``lengths`` and
    ``constraints``, plus tap_offsets, fractional_bits, symmetry, base_delay,
    and gain. All branch coefficients are bounded, including symmetric copies.
    There are two solves per local tap. The default solver is SCIP for quadratic
    response bounds and HiGHS for linear specifications, including MILP.

    Parameters
    ----------
    lengths : sequence of int
        Number of local taps per polynomial branch.
    constraints : :class:`~fird.farrow.FarrowConstraint` or sequence of :class:`~fird.farrow.FarrowConstraint`, optional
        Constraints defining the feasible coefficient set.
    tap_offsets : sequence of int, optional
        Nonnegative starting tap of each branch; defaults to zero.
    fractional_bits : int or sequence of int or None, optional
        Fractional bits per branch. None uses continuous coefficients.
    symmetry : {None, "alternating"} or sequence, optional
        Branch symmetry, as in FarrowDesigner. Defaults to no symmetry.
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

    def to_constraint(
        self, *, padding: float = 1e-7
    ) -> FarrowCoefficientBoundConstraint:
        """
        Return per-tap bounds as one FarrowCoefficientBoundConstraint.

        Padding expands endpoints in actual coefficient units; see
        Bounder.to_constraint. Reuse with the same branch layout, precision,
        symmetry, and gain, and retain the original constraints.

        Parameters
        ----------
        padding : float, default: 1e-7
            Finite nonnegative expansion of each endpoint in coefficient units.
        """
        lower, upper = self.get_bounds()
        padding = self._padding(padding)
        return FarrowCoefficientBoundConstraint(
            lower=tuple(branch - padding for branch in lower),
            upper=tuple(branch + padding for branch in upper),
        )
