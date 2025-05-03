from collections.abc import Sequence

from fird.constraint import Constraint
from fird.objective import Objective

import pulp

import numpy as np
import numpy.typing as npt


class FIRDesigner:
    def __init__(
        self,
        filter_order: int,
        objective: Objective,
        constraints: Constraint | Sequence[Constraint] | None = None,
        fractional_bits: int | None = None,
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
        objective.add_to_problem(
            self._problem,
            self._coefficients,
            odd_order=self._odd_order,
            fractional_bits=self._fractional_bits,
        )
        if constraints is not None:
            if isinstance(constraints, Constraint):
                constraints.add_to_problem(
                    self._problem,
                    self._coefficients,
                    odd_order=self._odd_order,
                    fractional_bits=self._fractional_bits,
                )
            else:
                for constraint in constraints:
                    constraint.add_to_problem(
                        self._problem,
                        self._coefficients,
                        odd_order=self._odd_order,
                        fractional_bits=self._fractional_bits,
                    )

    def solve(self):
        self._problem.solve()

    def get_impulse_response(self) -> npt.NDArray[np.float64]:
        coeffs = np.asarray([pulp.value(c) for c in self._coefficients.values()])
        if self._odd_order:
            return np.hstack((np.flip(coeffs), coeffs))
        else:
            return np.hstack((np.flip(coeffs[1:]), coeffs))
