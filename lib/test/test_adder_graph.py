"""Independent checks of finite sharing searches and graph depth."""

import warnings
from dataclasses import FrozenInstanceError, replace
from itertools import combinations

import numpy as np
import pyomo.environ as pyo
import pytest

from fird import SharingApproach
from fird.bound import Bound, BoundSolver
from fird.constraint import ComplexityConstraint, LinearConstraint, SharingConstraint
from fird.designer import FIRDesigner
from fird.objective import (
    ComplexityObjective,
    L1CoefficientsObjective,
    SharingObjective,
)
from fird.sharing import CSD, HYPERGRAPH, ORDERED, SharingBoundsWarning, SharingConfig


def _design(values: list[int], graph: SharingConfig) -> FIRDesigner:
    return FIRDesigner(
        2 * (len(values) - 1),
        SharingObjective(config=graph),
        fractional_bits=0,
        bounds=Bound(lower=values, upper=values),
    )


def _check_ordered_realization(block: pyo.Block) -> None:
    for slot, active in block.used.items():
        if pyo.value(active) < 0.5:
            continue
        operands = []
        for side in (0, 1):
            parents = [
                p
                for a, i, p in block.sources
                if a == slot and i == side and pyo.value(block.sources[a, i, p]) > 0.5
            ]
            assert len(parents) == 1
            parent = parents[0]
            assert parent < slot
            assert pyo.value(block.depth[parent]) < pyo.value(block.depth[slot])
            operands.append(round(pyo.value(block.value[parent])))
        left_shift = next(
            s
            for a, s in block.left_shift
            if a == slot and pyo.value(block.left_shift[a, s]) > 0.5
        )
        downshift = next(
            s
            for a, s in block.right_shift
            if a == slot and pyo.value(block.right_shift[a, s]) > 0.5
        )
        left_sign = -1 if pyo.value(block.subtract_left[slot]) > 0.5 else 1
        right_sign = -1 if pyo.value(block.subtract[slot]) > 0.5 else 1
        output = round(pyo.value(block.value[slot]))
        assert output % 2 == 1
        assert (
            left_sign * (operands[0] << left_shift) + right_sign * operands[1]
            == output << downshift
        )


def test_default_sharing_approach() -> None:
    assert SharingConfig().approach is SharingApproach.ORDERED


@pytest.mark.parametrize(
    ("config", "approach"),
    [
        (CSD, SharingApproach.CSD),
        (ORDERED, SharingApproach.ORDERED),
        (HYPERGRAPH, SharingApproach.HYPERGRAPH),
    ],
)
def test_named_configurations_and_customization(
    config: SharingConfig, approach: SharingApproach
) -> None:
    assert config.approach is approach
    assert not isinstance(config.approach, str)
    from_string = SharingConfig(approach=approach.value)
    assert from_string.approach is approach
    assert config == from_string == SharingConfig(approach=approach)
    assert hash(config) == hash(from_string)
    customized = replace(config, max_depth=2)
    assert customized.approach is approach
    assert customized.max_depth == 2
    assert config.max_depth is None
    objective = ComplexityObjective(sharing=customized, register_weight=0)
    constraint = objective.to_constraint(5)
    assert constraint.sharing is customized
    assert constraint.to_objective().sharing is customized
    designer = FIRDesigner(
        2,
        objective,
        constraint,
        fractional_bits=0,
        bounds=Bound(lower=[13, 15], upper=[13, 15]),
    )
    assert pyo.check_optimal_termination(designer.solve())
    assert designer.objective_value == (5 if config is CSD else 4)


@pytest.mark.parametrize("approach", ["csd", "ordered", "hypergraph"])
def test_known_sharing_and_realization(approach: str) -> None:
    designer = _design([13, 15], SharingConfig(approach=approach, max_depth=2))
    assert pyo.check_optimal_termination(designer.solve())
    # 15=16-1, 13=15-2 needs two multiplier adders. CSD partitions
    # need another intermediate; topological node ordering permits this.
    assert designer.objective_value == (5 if approach == "csd" else 4)
    model = designer._problem
    block = model.SharedSubexpressions if approach == "csd" else model.Sharing
    assert pyo.value(block.structural_adders) == 2
    if approach == "ordered":
        _check_ordered_realization(block)
    if approach == "hypergraph":
        for key, selected in block.operations.items():
            if pyo.value(selected) < 0.5:
                continue
            output, left, right = key
            operand, shift, sign, other, downshift = block.operation_values[key]
            assert abs((operand << shift) + sign * other) == output << downshift
            assert pyo.value(block.depth[output]) > pyo.value(block.depth[left])
            assert pyo.value(block.depth[output]) > pyo.value(block.depth[right])
    assert all(
        c.body.polynomial_degree() in (0, 1)
        for c in model.component_data_objects(pyo.Constraint)
    )


@pytest.mark.parametrize("approach", ["csd", "ordered", "hypergraph"])
def test_general_graph_is_not_limited_to_csd_partitions(approach: str) -> None:
    # 105=7*(16-1), 7=8-1 uses two adders. Its four CSD digits require
    # three adders when only CSD pattern extensions are allowed.
    designer = _design(
        [105], SharingConfig(approach=approach, subexpression_values=[7, 15, 105])
    )
    assert pyo.check_optimal_termination(designer.solve())
    assert designer.objective_value == (3 if approach == "csd" else 2)


@pytest.fixture(scope="module")
def reference_costs() -> dict:
    # Exhaustive forward graph construction. Independently enumerate both
    # input shifts and strip common factors of two; do not use model edges.
    nodes = set(range(1, 16, 2))
    edges = set()
    for left in nodes:
        for right in nodes:
            for a in range(6):
                for b in range(6):
                    for sign in (-1, 1):
                        raw = abs((left << a) + sign * (right << b))
                        if raw == 0:
                            continue
                        while raw % 2 == 0:
                            raw //= 2
                        if raw in nodes and raw not in (1, left, right):
                            edges.add((raw, left, right))
    costs = {}
    for approach in ("ordered", "hypergraph"):
        allowed = edges
        states = {frozenset((1,))}
        table = {}
        for cost in range(1, 4):
            states = {
                state | {output}
                for state in states
                for output, left, right in allowed
                if output not in state and left in state and right in state
            }
            for state in states:
                for pair in combinations(sorted(state - {1}), 2):
                    table.setdefault(pair, cost)
        costs[approach] = table
    return costs


@pytest.mark.parametrize("approach", ["ordered", "hypergraph"])
@pytest.mark.parametrize("values", [(3, 5), (7, 11), (11, 15), (13, 15), (9, 13)])
def test_graph_cost_matches_exhaustive_search(
    approach: str, values: tuple[int, int], reference_costs: dict
) -> None:
    designer = _design(
        list(values), SharingConfig(approach=approach, max_subexpression_value=15)
    )
    assert pyo.check_optimal_termination(designer.solve())
    assert designer.objective_value == reference_costs[approach][values] + 2


@pytest.mark.parametrize("approach", ["csd", "ordered", "hypergraph"])
@pytest.mark.parametrize("depth", [0, 1, 2])
def test_depth_includes_coefficient_output(approach: str, depth: int) -> None:
    designer = _design([13], SharingConfig(approach=approach, max_depth=depth))
    result = pyo.SolverFactory("highs").solve(designer._problem, load_solutions=False)
    assert result.solver.termination_condition == (
        pyo.TerminationCondition.optimal
        if depth == 2
        else pyo.TerminationCondition.infeasible
    )


@pytest.mark.parametrize("approach", ["csd", "ordered", "hypergraph"])
def test_free_signs_shifts_zero_and_duplicate_products(approach: str) -> None:
    designer = _design([0, -6, 12], SharingConfig(approach=approach, max_depth=1))
    assert pyo.check_optimal_termination(designer.solve())
    assert designer.objective_value == 4  # one multiplier + three structural adders
    for values in ([0], [1, -8]):
        designer = _design(values, SharingConfig(approach=approach, max_depth=0))
        assert pyo.check_optimal_termination(designer.solve())
        assert designer.objective_value == (0 if values == [0] else 2)


@pytest.mark.parametrize("approach", ["csd", "ordered", "hypergraph"])
def test_coefficient_space_intersects_native_bounds(approach: str) -> None:
    graph = SharingConfig(approach=approach, coefficient_values={0: [2, 4], 1: [0]})
    designer = FIRDesigner(
        2,
        SharingObjective(config=graph),
        LinearConstraint([0], [1], [0]),
        bounds=Bound(lower=0, upper=1),
        fractional_bits=2,
        gain=0.75,
        unity_gain=False,
    )
    assert pyo.check_optimal_termination(designer.solve())
    taps = designer.get_impulse_response()
    assert taps[0] == taps[2] == 0
    assert taps[1] in (0.5, 1)
    assert designer.gain == pytest.approx(taps[1])
    assert designer.objective_value == 0


@pytest.mark.parametrize("approach", ["ordered", "hypergraph"])
def test_output_and_subexpression_spaces_intersect(approach: str) -> None:
    graph = SharingConfig(
        approach=approach,
        subexpression_values=[1, 3, 5, 7],
        max_subexpression_value=5,
        max_subexpression_terms=2,
        coefficient_values=[7],
    )
    designer = FIRDesigner(
        0,
        SharingObjective(config=graph),
        fractional_bits=0,
        bounds=Bound(lower=0, upper=9),
    )
    result = pyo.SolverFactory("highs").solve(designer._problem, load_solutions=False)
    assert result.solver.termination_condition == pyo.TerminationCondition.infeasible


def test_unordered_graph_uses_larger_intermediate() -> None:
    graph = SharingConfig(
        approach="hypergraph", subexpression_values=[13, 15], max_depth=2
    )
    designer = _design([13], graph)
    assert pyo.check_optimal_termination(designer.solve())
    assert designer.objective_value == 2
    assert pyo.value(designer._problem.Sharing.operations[13, 1, 15]) == 1


def test_hypergraph_cycles_do_not_count_as_realizations() -> None:
    designer = _design(
        [5, 7], SharingConfig(approach="hypergraph", subexpression_values=[5, 7])
    )
    block = designer._problem.Sharing
    # Leave only mutual derivations, disabling every root-producing edge.
    for (_output, left, right), var in block.operations.items():
        if left == right == 1:
            var.fix(0)
    result = pyo.SolverFactory("highs").solve(designer._problem, load_solutions=False)
    assert result.solver.termination_condition == pyo.TerminationCondition.infeasible


def test_config_is_immutable_and_snapshots_iterables() -> None:
    values = {0: [3, 5]}
    graph = SharingConfig(subexpression_values=[5, 3, 3], coefficient_values=values)
    same = SharingConfig(subexpression_values=(3, 5), coefficient_values={0: (5, 3)})
    values[0].append(7)
    assert graph == same
    assert hash(graph) == hash(same)
    assert graph.coefficient_values[0] == (3, 5)
    with pytest.raises(FrozenInstanceError):
        graph.max_depth = 4
    with pytest.raises(TypeError):
        graph.coefficient_values[0] = (7,)


@pytest.mark.parametrize("approach", ["csd", "ordered", "hypergraph"])
def test_conversions_and_cache_preserve_every_option(approach: str) -> None:
    graph = SharingConfig(
        approach=approach,
        max_depth=3,
        max_subexpression_value=31,
        max_subexpression_terms=3,
        subexpression_values=[3, 5, 13, 15],
        coefficient_values=[13, 15],
        max_candidates=200,
    )
    objective = SharingObjective(config=graph)
    constraint = objective.to_constraint(5)
    assert isinstance(constraint, SharingConstraint)
    assert constraint.to_objective().config == graph
    enum_graph = replace(graph, approach=SharingApproach(approach))
    hardware = ComplexityObjective(
        sharing=enum_graph, adder_weight=2, register_weight=0.5
    )
    assert hardware.to_constraint(20).to_objective().sharing == graph
    designer = FIRDesigner(
        2,
        objective + hardware,
        [constraint, hardware.to_constraint(20)],
        fractional_bits=0,
        bounds=Bound(lower=[13, 15], upper=[13, 15]),
    )
    assert pyo.check_optimal_termination(designer.solve())
    cost = 5 if approach == "csd" else 4
    assert designer.objective_value == 3 * cost + 1
    cache = (
        designer._problem._sharing_costs
        if approach == "csd"
        else designer._problem._graph_costs
    )
    assert len(cache) == 1


def test_candidate_guards_and_unknown_taps() -> None:
    with pytest.raises(ValueError, match="max_candidates"):
        _design([13], SharingConfig(max_candidates=2))
    with pytest.raises(ValueError, match="max_candidates"):
        _design([13], SharingConfig(approach="hypergraph", max_candidates=12))
    with pytest.raises(ValueError, match="unknown coefficient index"):
        _design([13], SharingConfig(coefficient_values={1: [13]}))


@pytest.mark.parametrize("approach", ["csd", "ordered", "hypergraph"])
def test_sparse_output_space_avoids_enumerating_large_intervals(approach: str) -> None:
    designer = FIRDesigner(
        0,
        SharingObjective(
            config=SharingConfig(
                approach=approach,
                coefficient_values=[3, 5],
                max_candidates=100,
            )
        ),
        fractional_bits=0,
        bounds=Bound(lower=0, upper=2**20),
    )
    assert pyo.check_optimal_termination(designer.solve())
    assert designer.get_impulse_response()[0] in (3, 5)
    assert designer.objective_value == 1


@pytest.mark.parametrize("approach", ["ordered", "hypergraph"])
def test_sharing_budget_in_bound_solver(approach: str) -> None:
    graph = SharingConfig(approach=approach, coefficient_values=[2, 3, 4])
    solver = BoundSolver(
        0,
        SharingConstraint(0, config=graph),
        fractional_bits=0,
        bounds=Bound(lower=2, upper=4),
    )
    solver.solve()
    lower, upper = solver.get_bounds()
    np.testing.assert_array_equal(lower, [2])
    np.testing.assert_array_equal(upper, [4])


@pytest.mark.parametrize(
    "name",
    [
        "max_depth",
        "max_adders",
        "max_subexpression_value",
        "max_subexpression_terms",
        "max_candidates",
    ],
)
@pytest.mark.parametrize("value", [-1, 1.5, True])
def test_invalid_integer_settings(name: str, value: object) -> None:
    with pytest.raises(ValueError, match=name):
        SharingConfig(**{name: value})


@pytest.mark.parametrize("values", [[0], [-3], [2], [True]])
def test_invalid_subexpressions(values: list) -> None:
    with pytest.raises(ValueError, match="subexpression_values"):
        SharingConfig(subexpression_values=values)


def test_invalid_method_and_sharing_type() -> None:
    with pytest.raises(ValueError, match="approach"):
        SharingConfig(approach="unknown")
    for kind, args in ((ComplexityObjective, ()), (ComplexityConstraint, (10,))):
        with pytest.raises(TypeError, match="SharingConfig"):
            kind(*args, sharing=True)


@pytest.mark.parametrize("approach", ["csd", "ordered", "hypergraph"])
@pytest.mark.parametrize("as_constraint", [False, True])
def test_missing_bounds_warns_and_uses_physical_big_m(
    approach: str, as_constraint: bool
) -> None:
    graph = SharingConfig(approach=approach, max_subexpression_value=3)
    objective = SharingObjective(config=graph)
    with pytest.warns(
        SharingBoundsWarning, match="without finite coefficient bounds"
    ) as records:
        designer = FIRDesigner(
            0,
            L1CoefficientsObjective() if as_constraint else objective,
            [LinearConstraint([0], [1], [0]), objective.to_constraint(1)],
            fractional_bits=2,
            bigM=1,
        )
    assert len(records) == 1
    assert designer._coefficients[0].bounds == (-4, 4)
    assert pyo.check_optimal_termination(designer.solve())
    np.testing.assert_allclose(designer.get_impulse_response(), [1])


@pytest.mark.parametrize("approach", ["csd", "ordered", "hypergraph"])
def test_missing_bounds_warning_can_be_silenced(approach: str) -> None:
    graph = SharingConfig(approach=approach, warn_missing_bounds=False)
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        designer = FIRDesigner(
            0,
            SharingObjective(config=graph),
            fractional_bits=0,
            bigM=1,
        )
    assert not [
        record
        for record in records
        if issubclass(record.category, SharingBoundsWarning)
    ]
    assert designer._coefficients[0].bounds == (-1, 1)
    assert pyo.check_optimal_termination(designer.solve())


def test_missing_bounds_inferred_from_sparse_values_and_partial_bounds() -> None:
    graph = SharingConfig(approach="hypergraph", coefficient_values=[13, 15])
    with pytest.warns(SharingBoundsWarning):
        designer = FIRDesigner(
            0,
            SharingObjective(config=graph),
            fractional_bits=0,
            bounds=Bound(lower=14),
            bigM=1,
        )
    assert designer._coefficients[0].bounds == (14, 15)
    assert pyo.check_optimal_termination(designer.solve())
    np.testing.assert_allclose(designer.get_impulse_response(), [15])


def test_finite_bounds_do_not_warn() -> None:
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        _design([13], SharingConfig())
    assert not [
        record
        for record in records
        if issubclass(record.category, SharingBoundsWarning)
    ]


@pytest.mark.parametrize("bounds", [Bound(lower=15), Bound(upper=-15)])
def test_missing_sharing_endpoint_cannot_invalidate_explicit_bound(
    bounds: Bound,
) -> None:
    with pytest.raises(ValueError, match="missing endpoint or coefficient_values"):
        FIRDesigner(
            0,
            SharingObjective(config=SharingConfig()),
            bounds=bounds,
            fractional_bits=0,
            bigM=1,
        )


def test_warning_setting_does_not_change_config_identity() -> None:
    assert SharingConfig(warn_missing_bounds=True) == SharingConfig(
        warn_missing_bounds=False
    )


@pytest.mark.parametrize("approach", ["ordered", "hypergraph"])
def test_fundamental_space_limits_output_choices_before_enumeration(
    approach: str,
) -> None:
    graph = SharingConfig(
        approach=approach,
        max_subexpression_value=3,
        max_candidates=100,
        warn_missing_bounds=False,
    )
    designer = FIRDesigner(
        0,
        SharingObjective(config=graph),
        LinearConstraint([0], [1], [0]),
        fractional_bits=12,
    )
    assert len(designer._problem.Sharing.outputs) < 100
    assert pyo.check_optimal_termination(designer.solve())
    np.testing.assert_allclose(designer.get_impulse_response(), [1])


@pytest.mark.parametrize("approach", ["csd", "ordered", "hypergraph"])
@pytest.mark.parametrize("limit", [1, 2])
def test_multiplier_adder_limit(approach: str, limit: int) -> None:
    designer = _design([13], SharingConfig(approach=approach, max_adders=limit))
    result = pyo.SolverFactory("highs").solve(designer._problem, load_solutions=False)
    expected = (
        pyo.TerminationCondition.optimal
        if limit == 2
        else pyo.TerminationCondition.infeasible
    )
    assert result.solver.termination_condition == expected


def test_ordered_large_value_space_does_not_tabulate_fundamentals() -> None:
    designer = _design(
        [511],
        SharingConfig(max_adders=1, max_subexpression_value=1023, max_candidates=100),
    )
    block = designer._problem.Sharing
    assert len(block.value) == 2
    assert not hasattr(block, "operations")
    assert pyo.check_optimal_termination(designer.solve())
    assert designer.objective_value == 1
    _check_ordered_realization(block)


@pytest.mark.parametrize("reverse_subtract", [False, True])
def test_ordered_normalization_and_both_subtraction_orientations(
    reverse_subtract: bool,
) -> None:
    target = 13 if reverse_subtract else 5
    designer = _design(
        [target], SharingConfig(max_adders=3, max_subexpression_value=15)
    )
    block = designer._problem.Sharing
    if reverse_subtract:
        block.value[1].fix(15)
        block.value[2].fix(13)
        block.sources[2, 0, 0].fix(1)
        block.sources[2, 1, 1].fix(1)
        block.left_shift[2, 1].fix(1)
        block.subtract_left[2].fix(1)
        block.used[3].fix(0)
    else:
        block.value[1].fix(3)
        block.value[2].fix(7)
        block.value[3].fix(5)
        block.sources[3, 0, 1].fix(1)
        block.sources[3, 1, 2].fix(1)
        block.right_shift[3, 1].fix(1)
    assert pyo.check_optimal_termination(designer.solve())
    _check_ordered_realization(block)


def test_ordered_coefficient_set_with_no_feasible_value_is_infeasible() -> None:
    designer = _design([3], SharingConfig(coefficient_values=[5], max_adders=1))
    result = pyo.SolverFactory("highs").solve(designer._problem, load_solutions=False)
    assert result.solver.termination_condition == pyo.TerminationCondition.infeasible
