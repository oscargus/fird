from typing import Literal

import numpy as np
import pyomo.environ as pyo
import pytest

from fird import Symmetry
from fird.bound import Bound, FarrowBound
from fird.constraint import LinearConstraint
from fird.designer import FarrowDesigner, FIRDesigner
from fird.farrow import (
    FarrowCoefficientObjective,
    FarrowFilterOrderConstraint,
    FarrowFilterOrderObjective,
)
from fird.objective import FilterOrderObjective


@pytest.mark.parametrize("upper_order", [8, 9])
@pytest.mark.parametrize("fractional_bits", [None, 3])
@pytest.mark.parametrize("symmetry", ["even", "odd"])
def test_fir_order_uses_support_not_amplitude(
    upper_order: int, fractional_bits: int | None, symmetry: Literal["even", "odd"]
) -> None:
    designer = FIRDesigner(
        upper_order,
        FilterOrderObjective(),
        bounds=Bound(lower=[0, 0, 0.125, 0, 0], upper=1),
        fractional_bits=fractional_bits,
        symmetry=symmetry,
    )
    assert pyo.check_optimal_termination(designer.solve())
    expected_order = 4 + upper_order % 2
    assert designer.objective_value == expected_order
    response = designer.get_impulse_response()
    assert len(response) == upper_order + 1
    active = np.flatnonzero(np.abs(response) > 1e-7)
    assert active[-1] - active[0] == expected_order
    assert designer._problem.FilterOrder.ub == upper_order
    assert designer._problem.objective.expr.polynomial_degree() == 1


@pytest.mark.parametrize(("upper_order", "expected"), [(8, 2), (9, 3)])
def test_fir_response_specification_minimum(upper_order: int, expected: int) -> None:
    # A center tap/pair alone cannot meet both samples. One more pair suffices.
    designer = FIRDesigner(
        upper_order,
        FilterOrderObjective(),
        LinearConstraint([0, 0.5], [1, 0], [0.01, 0.01]),
        bounds=Bound(lower=-1, upper=1),
    )
    assert pyo.check_optimal_termination(designer.solve())
    assert designer.objective_value == expected
    model = designer._problem
    center, outer = model.FilterTap[0].value, model.FilterTap[1].value
    dc = 2 * (center + outer) if upper_order % 2 else center + 2 * outer
    half_nyquist = (
        2 * (center * np.cos(np.pi / 4) + outer * np.cos(3 * np.pi / 4))
        if upper_order % 2
        else center
    )
    assert abs(dc - 1) <= 0.010001
    assert abs(half_nyquist) <= 0.010001


@pytest.mark.parametrize("upper_order", [0, 1, 8, 9])
def test_fir_zero_filter_order(upper_order: int) -> None:
    designer = FIRDesigner(
        upper_order, FilterOrderObjective(), bounds=Bound(lower=0, upper=0)
    )
    assert pyo.check_optimal_termination(designer.solve())
    assert designer.objective_value == 0


def test_fir_requires_indicators() -> None:
    with pytest.raises(ValueError, match="Linf_coefficients"):
        FilterOrderObjective().expression(pyo.ConcreteModel(), None)


@pytest.mark.parametrize(("aggregation", "expected"), [("total", 4), ("maximum", 3)])
@pytest.mark.parametrize("fractional_bits", [None, 0, [0, None]])
def test_farrow_total_and_maximum_tradeoff(
    aggregation: str, expected: int, fractional_bits: object
) -> None:
    # Alternatives have branch orders (4, 0) and (3, 3). The objectives differ.
    designer = FarrowDesigner(
        [5, 5],
        FarrowFilterOrderObjective(aggregation),
        bounds=FarrowBound(lower=0, upper=1),
        fractional_bits=fractional_bits,
        tap_offsets=[2, 7],
    )
    model = designer.problem
    model.constraints.add(designer.coefficient(0, 4) + designer.coefficient(0, 3) == 1)
    model.constraints.add(designer.coefficient(1, 3) == designer.coefficient(0, 3))
    assert pyo.check_optimal_termination(designer.solve())
    assert designer.objective_value == expected
    assert designer.coefficient(0, 4)() == (1 if aggregation == "total" else 0)
    assert [len(branch) for branch in designer.get_subfilters()] == [5, 5]
    assert all(c.body.polynomial_degree() <= 1 for c in model.constraints.values())


@pytest.mark.parametrize("symmetry", ["even", "odd"])
@pytest.mark.parametrize(("length", "tap", "expected"), [(9, 3, 2), (8, 3, 1)])
def test_farrow_symmetric_order(
    symmetry: str, length: int, tap: int, expected: int
) -> None:
    designer = FarrowDesigner(
        [length],
        FarrowFilterOrderObjective(),
        bounds=FarrowBound(lower=-1, upper=1),
        symmetry=[symmetry],
    )
    designer.problem.coefficients[0, tap].fix(0.125)
    assert designer.symmetry == (Symmetry(symmetry),)
    assert pyo.check_optimal_termination(designer.solve())
    assert designer.objective_value == expected
    active = np.flatnonzero(np.abs(designer.get_subfilters()[0]) > 1e-7)
    assert active[-1] - active[0] == expected


@pytest.mark.parametrize("aggregation", ["total", "maximum"])
def test_farrow_selection_and_zero_order(aggregation: str) -> None:
    designer = FarrowDesigner(
        [5, 1],
        FarrowFilterOrderObjective(aggregation, subfilters=[1]),
        bounds=FarrowBound(lower=0, upper=0, subfilters=[1]),
    )
    assert pyo.check_optimal_termination(designer.solve())
    assert designer.objective_value == 0
    assert list(designer.problem.nonzero_coefficients) == [(1, 0)]


def test_farrow_order_validation() -> None:
    with pytest.raises(ValueError, match="aggregation"):
        FarrowFilterOrderObjective("median")
    with pytest.raises(ValueError, match="finite coefficient bounds"):
        FarrowDesigner([3], FarrowFilterOrderObjective())
    with pytest.raises(ValueError, match="nonempty"):
        FarrowDesigner([3], FarrowFilterOrderObjective(subfilters=[]))


@pytest.mark.parametrize("fractional_bits", [None, 0, [0, None]])
def test_farrow_total_order_constraint_changes_design(fractional_bits: object) -> None:
    # Maximum-order minimization alone chooses (3, 3). Total <= 4 forces (4, 0).
    designer = FarrowDesigner(
        [5, 5],
        FarrowFilterOrderObjective("maximum"),
        FarrowFilterOrderConstraint(4),
        bounds=FarrowBound(lower=0, upper=1),
        fractional_bits=fractional_bits,
    )
    model = designer.problem
    model.constraints.add(designer.coefficient(0, 4) + designer.coefficient(0, 3) == 1)
    model.constraints.add(designer.coefficient(1, 3) == designer.coefficient(0, 3))
    assert pyo.check_optimal_termination(designer.solve())
    assert designer.objective_value == 4
    assert designer.coefficient(0, 4)() == 1
    assert designer.coefficient(1, 3)() == 0
    assert list(model.subfilter_orders) == [0, 1]


@pytest.mark.parametrize("symmetry", [None, "even", "odd"])
def test_farrow_order_constraint_with_other_objective(symmetry: str | None) -> None:
    designer = FarrowDesigner(
        [5, 5],
        FarrowCoefficientObjective(),
        [
            FarrowFilterOrderConstraint(2, subfilters=[1]),
            FarrowFilterOrderConstraint(3, subfilters=[0, 1]),
        ],
        symmetry=[symmetry, symmetry],
        bounds=FarrowBound(lower=-1, upper=1),
    )
    designer.problem.coefficients[1, 1].fix(0.25)
    assert pyo.check_optimal_termination(designer.solve())
    # Symmetric branches need order two for local taps 1 and 3.
    required_order = 1 if symmetry is None else 2
    assert pyo.value(designer.problem.subfilter_orders[1]) >= required_order
    assert sum(pyo.value(v) for v in designer.problem.subfilter_orders.values()) <= 3


@pytest.mark.parametrize("aggregation", ["total", "maximum"])
def test_farrow_order_constraint_conversion(aggregation: str) -> None:
    constraint = FarrowFilterOrderObjective(aggregation, subfilters=[1]).to_constraint(
        0
    )
    assert constraint.bound == 0
    assert constraint.aggregation == aggregation
    assert constraint.subfilters == (1,)
    designer = FarrowDesigner(
        [5, 3],
        FarrowCoefficientObjective(),
        constraint,
        bounds=FarrowBound(lower=-1, upper=1, subfilters=[1]),
    )
    assert pyo.check_optimal_termination(designer.solve())
    np.testing.assert_allclose(designer.get_subfilters()[1][1:], 0)
    assert list(designer.problem.nonzero_coefficients) == [(1, 0), (1, 1), (1, 2)]


@pytest.mark.parametrize("bound", [-1, 1.5, True])
def test_farrow_order_constraint_invalid_bound(bound: object) -> None:
    with pytest.raises(ValueError, match="bound must be an integer"):
        FarrowFilterOrderConstraint(bound)


def test_farrow_order_constraint_invalid_aggregation() -> None:
    with pytest.raises(ValueError, match="aggregation"):
        FarrowFilterOrderConstraint(2, "median")


@pytest.mark.parametrize("aggregation", ["total", "maximum"])
def test_farrow_order_constraint_is_a_hard_limit(aggregation: str) -> None:
    # Each branch needs order two: a total budget of three is infeasible.
    designer = FarrowDesigner(
        [3, 3],
        FarrowCoefficientObjective(),
        FarrowFilterOrderConstraint(3, aggregation),
        bounds=FarrowBound(lower=[[0, 0, 0.25], [0, 0, 0.25]], upper=1),
    )
    result = pyo.SolverFactory("highs").solve(designer.problem, load_solutions=False)
    expected = (
        pyo.TerminationCondition.infeasible
        if aggregation == "total"
        else pyo.TerminationCondition.optimal
    )
    assert result.solver.termination_condition == expected
