from typing import Literal

import numpy as np
import pyomo.environ as pyo
import pytest

from fird.bound import Bound, FarrowBound
from fird.constraint import ComplexityConstraint
from fird.designer import FarrowDesigner, FIRDesigner
from fird.farrow import (
    FarrowCoefficientObjective,
    FarrowComplexityConstraint,
    FarrowComplexityObjective,
)
from fird.objective import ComplexityObjective, L1CoefficientsObjective


@pytest.mark.parametrize("register_weight", [0, 1, 2.5])
@pytest.mark.parametrize("period", [1, 3])
def test_fir_known_folded_hardware_counts(register_weight: float, period: int) -> None:
    # CSD counts (2,1,2): two multiplier adders, two pre-adders, two sum adders.
    values = [0.75, 0.5, 0.625]
    designer = FIRDesigner(
        4,
        ComplexityObjective(adder_weight=2, register_weight=register_weight),
        fractional_bits=3,
        bounds=Bound(lower=values, upper=values),
        period=period,
    )
    assert pyo.check_optimal_termination(designer.solve())
    assert designer.objective_value == 12 + register_weight * 4 * period
    model = designer._problem
    assert pyo.value(model.MultiplierAdders[0]) == 2
    assert pyo.value(model.StructuralAdders[0]) == 4
    assert hasattr(model, "FilterOrder") == bool(register_weight)


@pytest.mark.parametrize("symmetry", ["even", "odd"])
@pytest.mark.parametrize("order", [3, 4])
def test_fir_zero_does_not_create_negative_adder_cost(
    order: int, symmetry: Literal["even", "odd"]
) -> None:
    designer = FIRDesigner(
        order,
        ComplexityObjective(),
        fractional_bits=3,
        symmetry=symmetry,
        bounds=Bound(lower=0, upper=0),
    )
    assert pyo.check_optimal_termination(designer.solve())
    assert designer.objective_value == 0
    assert designer.hardware_cost_breakdown == {
        "multiplier_adders": 0,
        "structural_adders": 0,
        "registers": 0,
    }
    assert designer.spt_term_counts == dict.fromkeys(range(order // 2 + 1), 0)


@pytest.mark.parametrize(
    ("register_weight", "expected", "center"), [(0, 1, 0), (1, 2, 11)]
)
def test_fir_adder_register_tradeoff(
    register_weight: float, expected: int, center: int
) -> None:
    designer = FIRDesigner(
        4,
        ComplexityObjective(register_weight=register_weight),
        fractional_bits=0,
        bounds=Bound(lower=0, upper=[11, 0, 1]),
    )
    model = designer._problem
    model.constraints.add(model.FilterTap[0] + 11 * model.FilterTap[2] == 11)
    assert pyo.check_optimal_termination(designer.solve())
    assert designer.objective_value == expected
    assert model.FilterTap[0].value == center


def test_fir_register_only_omits_spt_and_accepts_real_coefficients() -> None:
    with pytest.warns(UserWarning, match="use FilterOrderObjective"):
        objective = ComplexityObjective(adder_weight=0)
    designer = FIRDesigner(
        8,
        objective,
        bounds=Bound(lower=[0, 0, 0.13, 0, 0], upper=1),
    )
    assert pyo.check_optimal_termination(designer.solve())
    assert designer.objective_value == 4
    taps = designer.get_impulse_response()
    assert designer.hardware_cost_breakdown == {
        "multipliers": np.count_nonzero(taps[4:]),
        "structural_adders": np.count_nonzero(taps) - 1,
        "registers": 4,
    }
    assert designer.spt_term_counts == {}
    assert not hasattr(designer._problem, "SPTTerms")


def test_zero_coefficients_cannot_claim_negative_adder_cost() -> None:
    # Keep native intervals broad: the designer cannot fix indicators from
    # bounds, and an equality forces each coefficient to zero only at solve.
    designer = FIRDesigner(
        4,
        ComplexityObjective(register_weight=0),
        bounds=Bound(lower=-1, upper=1),
        fractional_bits=3,
    )
    for var in designer._coefficients.values():
        designer._problem.constraints.add(var == 0)
    assert pyo.check_optimal_termination(designer.solve())
    assert designer.objective_value == 0
    assert all(pyo.value(z) == 0 for z in designer._Linf_coefficients.values())


@pytest.mark.parametrize("budget", [5, 6])
def test_fir_complexity_constraint_is_a_hard_limit(budget: int) -> None:
    values = [0.75, 0.5, 0.625]
    designer = FIRDesigner(
        4,
        L1CoefficientsObjective(),
        ComplexityConstraint(budget, register_weight=0),
        fractional_bits=3,
        bounds=Bound(lower=values, upper=values),
    )
    result = pyo.SolverFactory("highs").solve(designer._problem, load_solutions=False)
    expected = (
        pyo.TerminationCondition.infeasible
        if budget == 5
        else pyo.TerminationCondition.optimal
    )
    assert result.solver.termination_condition == expected
    assert not hasattr(designer._problem, "FilterOrder")


@pytest.mark.parametrize("symmetry", [None, "even", "odd"])
def test_farrow_known_costs_and_branch_selection(symmetry: str | None) -> None:
    # Symmetric pair: one CSD multiplier adder plus one pre-adder.
    values = [0, 0.75, 0, -0.75 if symmetry == "odd" else 0.75, 0]
    designer = FarrowDesigner(
        [2, 5],
        FarrowComplexityObjective(subfilters=[1]),
        bounds=FarrowBound(lower=[values], upper=[values], subfilters=[1]),
        fractional_bits=[None, 2],
        symmetry=[None, symmetry],
        tap_offsets=[0, 7],
    )
    assert pyo.check_optimal_termination(designer.solve())
    assert designer.objective_value == (6 if symmetry is None else 4)
    assert list(designer.problem.ComplexityActive) == [1]
    assert not any(key[0] == 0 for key in designer.problem.SPTTerms)


@pytest.mark.parametrize("register_weight", [0, 1])
def test_farrow_shared_complexity_limits(register_weight: int) -> None:
    objective = FarrowComplexityObjective(register_weight=register_weight)
    designer = FarrowDesigner(
        [3, 3],
        objective,
        [
            objective.to_constraint(20),
            FarrowComplexityConstraint(
                10, subfilters=[1], register_weight=register_weight
            ),
        ],
        bounds=FarrowBound(lower=-1, upper=1),
        fractional_bits=[2, 3],
        symmetry="alternating",
    )
    designer.problem.coefficients[0, 2].fix(1)
    designer.problem.coefficients[1, 2].fix(2)
    assert pyo.check_optimal_termination(designer.solve())
    assert designer.objective_value == 2 + 4 * register_weight
    expected = {"structural_adders": 2, "multiplier_adders": 0}
    if register_weight:
        expected["registers"] = 4
    assert designer.hardware_cost_breakdown == expected
    assert hasattr(designer.problem, "subfilter_orders") == bool(register_weight)
    assert len(designer.problem.ComplexityActive) == 2


def test_farrow_register_only_and_zero_cost_branch() -> None:
    with pytest.warns(UserWarning, match="use FarrowFilterOrderObjective"):
        objective = FarrowComplexityObjective(adder_weight=0)
    designer = FarrowDesigner(
        [5],
        objective,
        bounds=FarrowBound(lower=0, upper=0),
    )
    assert pyo.check_optimal_termination(designer.solve())
    assert designer.objective_value == 0
    assert not hasattr(designer.problem, "SPTTerms")


def test_complexity_conversions() -> None:
    objective = ComplexityObjective(adder_weight=2, register_weight=0)
    constraint = objective.to_constraint(10)
    converted = constraint.to_objective()
    assert constraint.bound == 10
    assert converted.adder_weight == 2
    assert converted.register_weight == 0
    farrow = FarrowComplexityConstraint(
        5, adder_weight=0, register_weight=3, subfilters=[1]
    )
    with pytest.warns(UserWarning, match="use FarrowFilterOrderObjective"):
        converted_farrow = farrow.to_objective().to_constraint(7)
    assert converted_farrow.bound == 7
    assert converted_farrow.subfilters == (1,)
    assert converted_farrow.adder_weight == 0
    assert converted_farrow.register_weight == 3


@pytest.mark.parametrize("register_weight", [0.25, 3])
@pytest.mark.parametrize("kind", [ComplexityObjective, FarrowComplexityObjective])
def test_register_only_complexity_warns_about_order_objective(
    register_weight: float,
    kind: type,
) -> None:
    with pytest.warns(UserWarning, match="use .*FilterOrderObjective") as warnings:
        kind(adder_weight=0, register_weight=register_weight)
    assert warnings[0].filename == __file__


@pytest.mark.parametrize(
    "weights", [(-1, 1), (1, -1), (np.inf, 1), (1, np.nan), (0, 0)]
)
@pytest.mark.parametrize("cls", [ComplexityObjective, FarrowComplexityObjective])
def test_complexity_weight_validation(weights: tuple, cls: type) -> None:
    with pytest.raises(ValueError, match="weights"):
        cls(adder_weight=weights[0], register_weight=weights[1])


@pytest.mark.parametrize("bound", [-1, np.inf, np.nan])
@pytest.mark.parametrize("cls", [ComplexityConstraint, FarrowComplexityConstraint])
def test_complexity_bound_validation(bound: float, cls: type) -> None:
    with pytest.raises(ValueError, match="bound"):
        cls(bound)


def test_complexity_requires_fixed_point_only_for_adders() -> None:
    with pytest.raises(ValueError, match="fractional_bits"):
        FIRDesigner(4, ComplexityObjective(), bounds=Bound(lower=-1, upper=1))
    with pytest.raises(ValueError, match="finite coefficient bounds"):
        FIRDesigner(4, ComplexityObjective(), fractional_bits=2)


def test_constraint_with_other_farrow_objective() -> None:
    designer = FarrowDesigner(
        [3],
        FarrowCoefficientObjective(),
        FarrowComplexityConstraint(0, register_weight=0),
        bounds=FarrowBound(lower=-1, upper=1),
        fractional_bits=2,
    )
    assert pyo.check_optimal_termination(designer.solve())
    assert not hasattr(designer.problem, "subfilter_orders")
    assert pyo.value(designer.problem.StructuralAdders[0]) == 0
