from collections.abc import Sequence
from numbers import Integral
from typing import TYPE_CHECKING

import apytypes as apy
import numpy as np
import numpy.typing as npt
import pyomo.environ as pyo
from pyomo.opt import OptSolver, SolverResults

from fird._solver_log import (
    LogDestination,
    _model_progress,
    _solver_logging,
    _solver_name,
)
from fird.constraint import Constraint
from fird.farrow import FarrowDesigner  # noqa: F401 -- public designer API
from fird.objective import Objective

if TYPE_CHECKING:
    from fird.bound import Bound


class FIRDesigner:
    r"""
    Base class for designing FIR filters.

    Parameters
    ----------
    filter_order : int
        Order of the filter to be designed. With
        :class:`~fird.objective.FilterOrderObjective`, this is the upper bound.
    objective : :class:`~fird.objective.Objective`
        The objective function to optimize for.
    constraints : :class:`~fird.constraint.Constraint` or sequence of :class:`~fird.constraint.Constraint`, optional
        The constraints to consider during optimization.
    bounds : :class:`~fird.bound.Bound`, optional
        Native bounds on independent coefficients in physical units. Finite
        endpoints also tighten sparsity links and identify mandatory nonzeros.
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
        Positive coefficient gain. Frequency objectives and constraints are evaluated
        using the response divided by this gain, including when a cascade filter is
        supplied. Returned coefficients retain the gain and, for fixed-point designs,
        are optimized directly on the specified fractional-bit grid. Coefficient
        bounds, :math:`\ell_1` limits, and ``bigM`` apply to the actual, unnormalized coefficients.
        For an interpolating Nyquist filter, set gain to the Nyquist factor.
    unity_gain : bool, default: True
        Keep the supplied gain fixed. If False, optimize a shared multiplier
        in [2/3, 4/3] around ``gain``. Requires nonnegative integer
        ``fractional_bits`` and a coefficient/complexity objective; response
        error objectives are currently unsupported, including in compound or
        minimax objectives. Frequency targets and tolerances are relative to
        the adapted gain. Coefficient bounds, L1 limits, and hardware counts
        still use actual coefficients. Read :attr:`gain` after solving to
        obtain the adapted gain; returned coefficients retain it.
    bigM : float, default: 100
        Fallback magnitude limit for sparsity links on unbounded coefficient
        sides. Finite coefficient endpoints replace this value on their side.
        Smaller values tighten the formulation, but may exclude feasible
        coefficients when no explicit bound is supplied.
        Sharing models also use this physical magnitude limit for missing
        native bounds when no explicit coefficient set supplies them, and
        emit :class:`~fird.sharing.SharingBoundsWarning` by default.
    """

    __slots__ = (
        "_L1_coefficients",
        "_Linf_coefficients",
        "_bigM",
        "_cascade_filter",
        "_coefficients",
        "_even_symmetry",
        "_fractional_bits",
        "_gain",
        "_objective",
        "_odd_order",
        "_period",
        "_problem",
    )

    def __init__(
        self,
        filter_order: int,
        objective: Objective,
        constraints: Constraint | Sequence[Constraint] | None = None,
        *,
        bounds: "Bound | None" = None,
        fractional_bits: int | None = None,
        even_symmetry: bool = True,
        cascade_filter: npt.ArrayLike | None = None,
        period: int = 1,
        gain: float = 1,
        unity_gain: bool = True,
        bigM: float = 100,
    ) -> None:
        if not np.isfinite(gain) or gain <= 0:
            raise ValueError("gain must be finite and positive")
        if not isinstance(unity_gain, bool):
            raise TypeError("unity_gain must be a bool")
        if not unity_gain:
            if (
                isinstance(fractional_bits, bool)
                or not isinstance(fractional_bits, Integral)
                or fractional_bits < 0
            ):
                raise ValueError(
                    "unity_gain=False requires nonnegative integer fractional_bits"
                )
            if not objective._supports_adaptive_gain:
                raise ValueError(
                    "unity_gain=False currently supports only coefficient/complexity "
                    "objectives, not response error minimization"
                )

        # Determine if L1 or Linf variables are needed
        need_L1 = objective._need_L1
        need_Linf = objective._need_Linf
        if constraints is not None:
            if isinstance(constraints, Constraint):
                need_L1 |= constraints._need_L1
                need_Linf |= constraints._need_Linf
            else:
                for constraint in constraints:
                    need_L1 |= constraint._need_L1
                    need_Linf |= constraint._need_Linf

        self._problem = pyo.ConcreteModel(name="fird")
        self._problem.constraints = pyo.ConstraintList()
        self._problem._sharing_big_m = bigM
        if not unity_gain:
            self._problem.GainScale = pyo.Var(bounds=(2 / 3, 4 / 3), initialize=1)
        self._odd_order = bool(filter_order % 2)
        self._objective = objective
        self._fractional_bits = fractional_bits
        self._gain = gain
        self._bigM = bigM

        # Create variables
        self._problem.FilterTap = pyo.Var(
            range(filter_order // 2 + 1),
            domain=pyo.Reals if fractional_bits is None else pyo.Integers,
        )
        self._coefficients = self._problem.FilterTap
        if not even_symmetry and not self._odd_order:
            self._coefficients[0].fix(0)
        if bounds is not None:
            bounds.apply_to(self._coefficients, fractional_bits)
        self._even_symmetry = even_symmetry
        self._cascade_filter = cascade_filter
        self._period = period
        self._L1_coefficients = None
        if need_L1:
            self._problem.FilterTapAbs = pyo.Var(
                range(filter_order // 2 + 1),
                domain=(
                    pyo.NonNegativeReals
                    if fractional_bits is None
                    else pyo.NonNegativeIntegers
                ),
            )
            self._L1_coefficients = self._problem.FilterTapAbs
        self._Linf_coefficients = None
        if need_Linf:
            self._problem.FilterTapNZ = pyo.Var(
                range(filter_order // 2 + 1),
                domain=pyo.Binary,
            )
            self._Linf_coefficients = self._problem.FilterTapNZ
            if not even_symmetry and not self._odd_order:
                self._Linf_coefficients[0].fix(0)
        self._problem.objective = pyo.Objective(
            expr=objective.expression(
                self._problem,
                self._coefficients,
                odd_order=self._odd_order,
                fractional_bits=self._fractional_bits,
                even_symmetry=even_symmetry,
                cascade_filter=cascade_filter,
                period=period,
                gain=gain,
                L1_coefficients=self._L1_coefficients,
                Linf_coefficients=self._Linf_coefficients,
            )
        )
        if constraints is not None:
            if isinstance(constraints, Constraint):
                constraints.add_to_problem(
                    self._problem,
                    self._coefficients,
                    odd_order=self._odd_order,
                    fractional_bits=self._fractional_bits,
                    even_symmetry=even_symmetry,
                    cascade_filter=cascade_filter,
                    period=period,
                    gain=gain,
                    L1_coefficients=self._L1_coefficients,
                    Linf_coefficients=self._Linf_coefficients,
                )
            else:
                for constraint in constraints:
                    constraint.add_to_problem(
                        self._problem,
                        self._coefficients,
                        odd_order=self._odd_order,
                        fractional_bits=self._fractional_bits,
                        even_symmetry=even_symmetry,
                        cascade_filter=cascade_filter,
                        period=period,
                        gain=gain,
                        L1_coefficients=self._L1_coefficients,
                        Linf_coefficients=self._Linf_coefficients,
                    )
        if need_L1:
            for i in range(filter_order // 2 + 1):
                self._problem.constraints.add(
                    self._L1_coefficients[i] >= self._coefficients[i]
                )
                self._problem.constraints.add(
                    self._L1_coefficients[i] >= -self._coefficients[i]
                )
        if need_Linf:
            frac_scale = 2**fractional_bits if fractional_bits is not None else 1
            for i, coefficient in self._coefficients.items():
                indicator = self._Linf_coefficients[i]
                low, high = coefficient.bounds
                if coefficient.fixed:
                    low = high = pyo.value(coefficient)
                if (low is not None and low > 0) or (high is not None and high < 0):
                    indicator.fix(1)
                elif low == high == 0:
                    indicator.fix(0)
                # Explicit finite bounds replace the fallback M independently
                # on each side, including when their magnitudes exceed bigM.
                low = -self._bigM * frac_scale if low is None else low
                high = self._bigM * frac_scale if high is None else high
                self._problem.constraints.add(coefficient >= low * indicator)
                self._problem.constraints.add(coefficient <= high * indicator)

    def solve(
        self,
        solver: str | OptSolver | None = None,
        *,
        log: LogDestination = False,
        verbose: bool = False,
    ) -> SolverResults:
        """
        Optimize FIR filter using *solver*.

        Parameters
        ----------
        solver : str or :class:`~pyomo.opt.base.solvers.OptSolver`, optional
            A Pyomo solver name or a configured solver instance. If omitted,
            use SCIP's Python interface for mixed-integer quadratic problems
            (MIQP) or nonlinear constraints, and HiGHS otherwise. Quadratic
            minimax components introduce quadratic constraints even with
            continuous coefficients. Both solvers are installed with fird.
            Explicit solver choices are preserved.
            For example, to configure a solver:

            .. code-block:: python

                import pyomo.environ as pyo

                solver = pyo.SolverFactory("highs")
                solver.options["time_limit"] = 60
                designer.solve(solver)

        log : bool, text stream, or logging.Logger, default: False
            False suppresses solver progress; True streams it to stdout.
            A writable text stream receives the output, or a logger receives
            progress lines at INFO level. Overrides native logging settings
            for this call and restores supplied solver settings afterward.
            Python warnings are controlled separately.

        verbose : bool, default: False
            Include local DEBUG details such as individual variable fixings.
            Requires an enabled log destination; logger filters still apply.

        Returns
        -------
        :class:`~pyomo.opt.results.results_.SolverResults`
            Pyomo solver results, including the termination condition.
        """
        is_miqp = self._problem.objective.expr.polynomial_degree() == 2 and any(
            variable.is_integer() and not variable.fixed
            for variable in self._problem.component_data_objects(pyo.Var, active=True)
        )
        if solver is None:
            nonlinear_constraints = any(
                constraint.body.polynomial_degree() not in (0, 1)
                for constraint in self._problem.component_data_objects(
                    pyo.Constraint, active=True
                )
            )
            solver = "scip_direct" if is_miqp or nonlinear_constraints else "highs"
        if isinstance(solver, str):
            solver = pyo.SolverFactory(solver)
        with _solver_logging(solver, log, verbose) as progress:
            _model_progress(self._problem, progress)
            progress.info("Solving FIR model with %s", _solver_name(solver))
            result = solver.solve(self._problem, tee=progress.enabled)
            progress.info("FIR solve finished: %s", result.solver.termination_condition)
            return result

    def get_impulse_response(
        self, apytypes: bool = False
    ) -> npt.NDArray[np.float64] | apy.APyFixedArray:
        """
        Return the impulse response of the optimized FIR filter.

        The coefficients include the configured gain.

        Parameters
        ----------
        apytypes : bool, default: False
            If True, return the impulse response as an APyTypes array.
        """
        if apytypes and self._fractional_bits is None:
            raise ValueError(
                "APyTypes impulse response requires fixed-point coefficients."
            )
        coeffs = np.asarray([pyo.value(c) for c in self._coefficients.values()])
        left = np.flip(coeffs if self._odd_order else coeffs[1:])
        if not self._even_symmetry:
            left = -left
        impulse_response = np.hstack((left, coeffs))
        if apytypes:
            int_coeffs = np.rint(impulse_response).astype(np.int64)
            # Include enough signed bits for the actual coefficients, which may
            # reach or exceed one when a coefficient gain is used.
            required_bits = max(
                (int(value) if value >= 0 else ~int(value)).bit_length() + 1
                for value in int_coeffs
            )
            apy_coeffs = apy.fx(
                int_coeffs,
                bits=max(self._fractional_bits + 1, required_bits),
                frac_bits=0,
            )
            apy_coeffs >>= self._fractional_bits
            return apy_coeffs
        frac_scale = (
            2**self._fractional_bits if self._fractional_bits is not None else 1
        )
        return impulse_response / frac_scale

    @property
    def gain(self) -> float:
        """Coefficient gain, including the optimized multiplier when enabled."""
        return self._gain * pyo.value(getattr(self._problem, "GainScale", 1))

    @property
    def objective_value(self) -> float:
        """
        The objective value of the optimized problem.

        Frequency objective values use the gain-normalized response.
        """
        return pyo.value(self._problem.objective)
