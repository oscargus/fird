from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
import pulp

from fird.constraint import Constraint
from fird.objective import Objective


class FIRDesigner:
    """
    Base class for designing FIR filters.

    Parameters
    ----------
    filter_order : int
        Order of the filter to be designed.
    objective : Objective
        The objective function to optimize for.
    constraints : Constraint | Sequence[Constraint] | None, optional
        The constraints to consider during optimization.
    fractional_bits : int | None, optional
        Number of fractional bits for fixed-point coefficients.
        If not provided, continuous (floating-point) coefficients are used.
    even_symmetry : bool, default: True
        If the filter to be designed is of odd or even symmetry.
    cascade_filter : 1D array, optional
        The optional filter in cascade with the designed.
    period : int, default: 1
        The period of the designed filter in relation to the specification.
    """

    def __init__(
        self,
        filter_order: int,
        objective: Objective,
        constraints: Constraint | Sequence[Constraint] | None = None,
        *,
        fractional_bits: int | None = None,
        even_symmetry: bool = True,
        cascade_filter: npt.ArrayLike | None = None,
        period: int = 1,
    ) -> None:
        self._problem = pulp.LpProblem("fird")
        self._odd_order = bool(filter_order % 2)
        self._objective = objective
        self._fractional_bits = fractional_bits
        self._coefficients = pulp.LpVariable.dict(
            "FilterTap",
            range((filter_order + 1) // 2),
            cat="Continuous" if fractional_bits is None else "Integer",
        )
        self._even_symmetry = even_symmetry
        self._cascade_filter = cascade_filter
        self._period = period
        objective.add_to_problem(
            self._problem,
            self._coefficients,
            odd_order=self._odd_order,
            fractional_bits=self._fractional_bits,
            even_symmetry=even_symmetry,
            cascade_filter=cascade_filter,
            period=period,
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
                    )

    def solve(self, solver: pulp.LpSolver | None = None) -> None:
        """
        Optimize FIR filter using *solver*.

        Parameters
        ----------
        solver : :class:`~pulp.LpSolver`, optional
            The solver to use. To see which solvers are available:

            .. code-block:: python

                import pulp

                print(pulp.listSolvers(onlyAvailable=True))
        """
        self._problem.solve(solver=solver)

    def get_impulse_response(self) -> npt.NDArray[np.float64]:
        """
        Return the impulse response of the optimized FIR filter.
        """
        coeffs = np.asarray([pulp.value(c) for c in self._coefficients.values()])
        if self._odd_order:
            return np.hstack((np.flip(coeffs), coeffs))
        else:
            return np.hstack((np.flip(coeffs[1:]), coeffs))

    @property
    def objective_value(self) -> float:
        """
        The objective value of the optimized problem.
        """
        return self._problem.objective.value()
