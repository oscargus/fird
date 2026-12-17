from typing import Literal

import numpy as np
import pyomo.environ as pyo
import pytest

from fird.bound import Bound
from fird.constraint import L1CoefficientsConstraint
from fird.designer import FIRDesigner
from fird.objective import L1CoefficientsObjective


@pytest.mark.parametrize("filter_order", [0, 4, 5])
@pytest.mark.parametrize("symmetry", ["odd", "even"])
@pytest.mark.parametrize("fractional_bits", [None, 2])
@pytest.mark.parametrize("whole_filter", [False, True])
def test_l1_physical_tap_count(
    filter_order: int,
    symmetry: Literal["even", "odd"],
    fractional_bits: int | None,
    whole_filter: bool,
) -> None:
    taps = np.array([0.75, -0.5, 0.25])[: filter_order // 2 + 1]
    if symmetry == "odd" and filter_order % 2 == 0:
        taps[0] = 0
    designer = FIRDesigner(
        filter_order,
        L1CoefficientsObjective(whole_filter=whole_filter),
        bounds=Bound(lower=taps, upper=taps),
        symmetry=symmetry,
        fractional_bits=fractional_bits,
        gain=3,
        period=2,
        cascade_filter=[2],
    )
    pyo.assert_optimal_termination(designer.solve())
    expected = np.sum(np.abs(designer.get_impulse_response() if whole_filter else taps))
    assert designer.objective_value == pytest.approx(expected)

    # A bound at the physical sum is feasible, but a smaller bound is not.
    # Count the cascade and coefficient gain only through the actual taps.
    for bound, feasible in [(expected, True), (expected - 0.125, False)]:
        limited = FIRDesigner(
            filter_order,
            L1CoefficientsObjective(),
            L1CoefficientsConstraint(bound, whole_filter=whole_filter),
            bounds=Bound(lower=taps, upper=taps),
            symmetry=symmetry,
            fractional_bits=fractional_bits,
            gain=3,
            period=2,
            cascade_filter=[2],
        )
        solver = pyo.SolverFactory("highs")
        result = solver.solve(limited._problem, load_solutions=False)
        if feasible:
            assert pyo.check_optimal_termination(result)
        else:
            assert (
                result.solver.termination_condition
                == pyo.TerminationCondition.infeasible
            )


@pytest.mark.parametrize("whole_filter", [False, True])
def test_l1_conversion_and_default(whole_filter: bool) -> None:
    objective = L1CoefficientsObjective(whole_filter=whole_filter)
    constraint = objective.to_constraint(2.5)
    assert constraint.whole_filter is whole_filter
    assert constraint._l1bound == 2.5
    assert constraint.to_objective().whole_filter is whole_filter
    assert L1CoefficientsObjective().whole_filter is True
    assert L1CoefficientsConstraint(2.5).whole_filter is True


@pytest.mark.parametrize("invalid", [1, "full", None])
def test_l1_invalid_counting_option(invalid: object) -> None:
    with pytest.raises(TypeError, match="whole_filter must be a bool"):
        L1CoefficientsObjective(whole_filter=invalid)
    with pytest.raises(TypeError, match="whole_filter must be a bool"):
        L1CoefficientsConstraint(1, whole_filter=invalid)
