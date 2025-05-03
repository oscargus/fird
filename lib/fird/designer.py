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
    even_symmetry: bool, default: True
        If the filter to be designed is of odd or even symmetry.
    cascade_filter: 1D array, optional
        The optional filter in cascade with the designed.
    remaining_upsampling: int, default: 1
        The remaining upsampling if the filter is in a multi-rate cascade.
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
        remaining_upsampling: int = True,
    ):
        self._problem = pulp.LpProblem("fird")
        self._odd_order = not bool(filter_order % 2)
        self._objective = objective
        self._fractional_bits = fractional_bits
        self._coefficients = pulp.LpVariable.dict(
            "FilterTap",
            range((filter_order + 1) // 2),
            cat="Continuous" if fractional_bits is None else "Integer",
        )
        self._even_symmetry = even_symmetry
        self._cascade_filter = cascade_filter
        self._remaining_upsampling = remaining_upsampling
        objective.add_to_problem(
            self._problem,
            self._coefficients,
            odd_order=self._odd_order,
            fractional_bits=self._fractional_bits,
            even_symmetry=even_symmetry,
            cascade_filter=cascade_filter,
            remaining_upsampling=remaining_upsampling,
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
                    remaining_upsampling=remaining_upsampling,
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
                        remaining_upsampling=remaining_upsampling,
                    )

    def solve(self):
        self._problem.solve()

    def get_impulse_response(self) -> npt.NDArray[np.float64]:
        coeffs = np.asarray([pulp.value(c) for c in self._coefficients.values()])
        if self._odd_order:
            return np.hstack((np.flip(coeffs), coeffs))
        else:
            return np.hstack((np.flip(coeffs[1:]), coeffs))
