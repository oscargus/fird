from typing import Literal

import numpy as np
import pyomo.environ as pyo
import pytest

from fird.bound import Bound
from fird.constraint import (
    ComplexityConstraint,
    PiecewiseLinearConstraint,
    SharingConstraint,
)
from fird.designer import FIRDesigner
from fird.objective import (
    ComplexityObjective,
    L1CoefficientsObjective,
    SharingObjective,
)
from fird.sharing import CSD, SharingConfig
from fird.util import magnitude_response


@pytest.mark.parametrize("values", [[3, 13, 25], [-3, 26, -100]])
@pytest.mark.parametrize("fractional_bits", [0, 3])
def test_shared_pattern_signs_and_shifts(
    values: list[int], fractional_bits: int
) -> None:
    physical = np.asarray(values) / 2**fractional_bits
    designer = FIRDesigner(
        4,
        SharingObjective(config=CSD),
        fractional_bits=fractional_bits,
        bounds=Bound(lower=physical, upper=physical),
    )
    assert pyo.check_optimal_termination(designer.solve())
    # 3=4-1, 13=16-3, 25=1+8*3: three multiplier adders, four structural.
    assert designer.objective_value == 7
    block = designer._problem.SharedSubexpressions
    assert pyo.value(block.multiplier_adders) == 3
    assert pyo.value(block.structural_adders) == 4
    assert pyo.value(block.available[3]) == 1
    assert all(
        row.body.polynomial_degree() in (0, 1)
        for row in designer._problem.component_data_objects(pyo.Constraint)
    )


@pytest.mark.parametrize("symmetry", ["odd", "even"])
def test_odd_order_structural_cost(symmetry: Literal["even", "odd"]) -> None:
    designer = FIRDesigner(
        5,
        SharingObjective(config=CSD),
        fractional_bits=0,
        symmetry=symmetry,
        bounds=Bound(lower=[3, 13, 25], upper=[3, 13, 25]),
    )
    assert pyo.check_optimal_termination(designer.solve())
    assert designer.objective_value == 8


@pytest.mark.parametrize("value", [3, 11, 43])
def test_pattern_construction_pays_for_all_prerequisites(value: int) -> None:
    designer = FIRDesigner(
        0,
        SharingObjective(config=CSD),
        fractional_bits=0,
        bounds=Bound(lower=value, upper=value),
    )
    assert pyo.check_optimal_termination(designer.solve())
    # These constants need respectively one, two, and three additions.
    assert designer.objective_value == {3: 1, 11: 2, 43: 3}[value]


def test_joint_coefficient_selection_optimizes_sharing() -> None:
    designer = FIRDesigner(
        4,
        SharingObjective(config=CSD),
        fractional_bits=0,
        bounds=Bound(lower=[3, 13, 21], upper=[3, 13, 25]),
    )
    model = designer._problem
    model.choice = pyo.Var(domain=pyo.Binary)
    model.constraints.add(model.FilterTap[2] == 21 + 4 * model.choice)
    assert pyo.check_optimal_termination(designer.solve())
    assert model.FilterTap[2].value == 25
    assert designer.objective_value == 7


@pytest.mark.parametrize("values", [[3, 13, 25], [-3, 26, -100], [0, 0, 0]])
def test_disabling_patterns_matches_independent_csd_cost(values: list[int]) -> None:
    costs = []
    for objective in (
        SharingObjective(
            config=SharingConfig(approach="csd", max_subexpression_terms=1)
        ),
        ComplexityObjective(register_weight=0),
    ):
        designer = FIRDesigner(
            4,
            objective,
            fractional_bits=0,
            bounds=Bound(lower=values, upper=values),
        )
        assert pyo.check_optimal_termination(designer.solve())
        costs.append(designer.objective_value)
    assert costs[0] == costs[1]


@pytest.mark.parametrize("order", [3, 4])
def test_zero_filter_cannot_claim_negative_cost(order: int) -> None:
    designer = FIRDesigner(
        order,
        SharingObjective(config=CSD),
        fractional_bits=3,
        bounds=Bound(lower=-1, upper=1),
    )
    for var in designer._coefficients.values():
        designer._problem.constraints.add(var == 0)
    assert pyo.check_optimal_termination(designer.solve())
    assert designer.objective_value == 0
    assert pyo.value(designer._problem.SharedSubexpressions.multiplier_adders) == 0


@pytest.mark.parametrize("budget", [6, 7])
def test_shared_adder_budget_is_a_hard_limit(budget: int) -> None:
    designer = FIRDesigner(
        4,
        L1CoefficientsObjective(),
        SharingConstraint(budget, config=CSD),
        fractional_bits=0,
        bounds=Bound(lower=[3, 13, 25], upper=[3, 13, 25]),
    )
    result = pyo.SolverFactory("highs").solve(designer._problem, load_solutions=False)
    expected = (
        pyo.TerminationCondition.infeasible
        if budget == 6
        else pyo.TerminationCondition.optimal
    )
    assert result.solver.termination_condition == expected


def test_objective_constraint_conversion_and_shared_model() -> None:
    objective = SharingObjective(
        config=SharingConfig(
            approach="csd", max_subexpression_terms=2, max_candidates=100
        )
    )
    constraint = objective.to_constraint(7)
    roundtrip = constraint.to_objective()
    assert roundtrip.config.max_subexpression_terms == 2
    assert roundtrip.config.max_candidates == 100
    designer = FIRDesigner(
        4,
        2 * objective + roundtrip,
        constraint,
        fractional_bits=0,
        bounds=Bound(lower=[3, 13, 25], upper=[3, 13, 25]),
    )
    assert pyo.check_optimal_termination(designer.solve())
    assert designer.objective_value == 21
    assert len(designer._problem._sharing_costs) == 1


def test_requires_fixed_point_coefficients() -> None:
    with pytest.raises(ValueError, match="SPT terms require"):
        FIRDesigner(4, SharingObjective(config=CSD))


def test_pattern_limit_stops_model_growth() -> None:
    with pytest.raises(ValueError, match="exceeds max_candidates"):
        FIRDesigner(
            0,
            SharingObjective(config=SharingConfig(approach="csd", max_candidates=1)),
            fractional_bits=5,
            bounds=Bound(lower=-1, upper=1),
        )


@pytest.mark.parametrize("bound", [-1, 1.5, True])
def test_invalid_adder_budget(bound: object) -> None:
    with pytest.raises(ValueError, match="nonnegative integers"):
        SharingConstraint(bound)


@pytest.mark.parametrize("period", [1, 3])
@pytest.mark.parametrize("register_weight", [0, 0.25, 2.5])
def test_total_complexity_with_shared_multipliers(
    period: int, register_weight: float
) -> None:
    designer = FIRDesigner(
        4,
        ComplexityObjective(
            adder_weight=2, register_weight=register_weight, sharing=CSD
        ),
        fractional_bits=0,
        period=period,
        bounds=Bound(lower=[3, 13, 25], upper=[3, 13, 25]),
    )
    assert pyo.check_optimal_termination(designer.solve())
    assert designer.objective_value == 14 + register_weight * 4 * period
    assert hasattr(designer._problem, "FilterOrder") == bool(register_weight)


@pytest.mark.parametrize("budget", [10, 11])
def test_total_complexity_shared_budget_and_conversion(budget: int) -> None:
    objective = ComplexityObjective(
        sharing=SharingConfig(
            approach="csd", max_subexpression_terms=2, max_candidates=100
        )
    )
    constraint = objective.to_constraint(budget)
    assert isinstance(constraint, ComplexityConstraint)
    roundtrip = constraint.to_objective()
    assert roundtrip.sharing == objective.sharing
    assert roundtrip.sharing.max_subexpression_terms == 2
    assert roundtrip.sharing.max_candidates == 100
    designer = FIRDesigner(
        4,
        roundtrip,
        constraint,
        fractional_bits=0,
        bounds=Bound(lower=[3, 13, 25], upper=[3, 13, 25]),
    )
    result = pyo.SolverFactory("highs").solve(designer._problem, load_solutions=False)
    assert result.solver.termination_condition == (
        pyo.TerminationCondition.infeasible
        if budget == 10
        else pyo.TerminationCondition.optimal
    )
    assert len(designer._problem._sharing_costs) == 1


def test_register_only_skips_sharing_and_accepts_real_coefficients() -> None:
    with pytest.warns(UserWarning, match="use FilterOrderObjective"):
        objective = ComplexityObjective(adder_weight=0, sharing=CSD)
    designer = FIRDesigner(
        8,
        objective,
        bounds=Bound(lower=[0, 0, 0.13, 0, 0], upper=1),
    )
    assert pyo.check_optimal_termination(designer.solve())
    assert designer.objective_value == 4
    assert not hasattr(designer._problem, "SharedSubexpressions")
    assert not hasattr(designer._problem, "SPTTerms")


def test_sharing_design_meets_response_specification() -> None:
    designer = FIRDesigner(
        7,
        SharingObjective(config=CSD),
        PiecewiseLinearConstraint([0, 0.2, 0.65, 1], [1, 1, 0, 0], [0.1, 0.1], 40),
        fractional_bits=4,
        bounds=Bound(lower=-1, upper=1),
    )
    assert pyo.check_optimal_termination(designer.solve())
    h = designer.get_impulse_response()
    passband = magnitude_response(h, np.linspace(0, 0.2, 501))
    stopband = magnitude_response(h, np.linspace(0.65, 1, 501))
    assert np.max(np.abs(passband - 1)) <= 0.1001
    assert np.max(stopband) <= 0.1001
    assert designer.objective_value == 6


@pytest.mark.parametrize("approach", ["ordered", "csd", "hypergraph"])
def test_sharing_requires_activity_indicators_on_custom_models(approach: str) -> None:
    model = pyo.ConcreteModel()
    model.taps = pyo.Var(range(2), domain=pyo.Integers, bounds=(-4, 3))
    objective = SharingObjective(config=SharingConfig(approach=approach))
    with pytest.raises(ValueError, match="Linf_coefficients must be provided"):
        objective.expression(model, model.taps, fractional_bits=2)


def test_sharing_rejects_options_for_nonexistent_coefficient() -> None:
    objective = SharingObjective(
        config=SharingConfig(approach="csd", coefficient_values={3: [0, 1]})
    )
    with pytest.raises(ValueError, match="unknown coefficient index"):
        FIRDesigner(4, objective, fractional_bits=3, bounds=Bound(lower=-1, upper=1))


def test_sharing_config_must_limit_the_search_space() -> None:
    with pytest.raises(ValueError, match="max_candidates must be a positive integer"):
        SharingConfig(max_candidates=None)
    with pytest.raises(ValueError, match="exceeds max_candidates"):
        SharingConfig(max_candidates=2, coefficient_values=[-1, 0, 1])
    with pytest.raises(TypeError, match="warn_missing_bounds must be a bool"):
        SharingConfig(warn_missing_bounds="false")
    with pytest.raises(TypeError, match="config must be a SharingConfig"):
        SharingObjective(config={"max_candidates": 20})


@pytest.mark.parametrize(
    ("tap_limit", "budget", "family"),
    [
        (3, 2, "uses"),
        (3, 9, "depth choices"),
        (21, 20, "constructions"),
    ],
)
def test_csd_candidate_limit_applies_to_each_model_family(
    tap_limit: int, budget: int, family: str
) -> None:
    config = SharingConfig(approach="csd", max_depth=4, max_candidates=budget)
    with pytest.raises(
        ValueError, match=f"Sharing CSD {family} exceeds max_candidates"
    ):
        FIRDesigner(
            4,
            SharingObjective(config=config),
            fractional_bits=0,
            bounds=Bound(lower=-tap_limit, upper=tap_limit),
        )


def test_unbounded_sharing_requires_positive_fallback() -> None:
    with pytest.raises(
        ValueError, match="sharing without bounds requires finite positive bigM"
    ):
        FIRDesigner(2, SharingObjective(), fractional_bits=3, bigM=0)


def test_separate_adder_models_have_no_single_breakdown() -> None:
    designer = FIRDesigner(
        2,
        ComplexityObjective() + SharingObjective(),
        fractional_bits=2,
        bounds=Bound(lower=-1, upper=1),
    )
    with pytest.raises(ValueError, match="no unique breakdown"):
        designer.hardware_cost_breakdown()
