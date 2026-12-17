import inspect
from typing import Literal
from unittest.mock import Mock

import numpy as np
import pyomo.environ as pyo
import pytest
from pyomo.opt import SolverResults, SolverStatus, TerminationCondition

from fird import CoefficientDomain, Symmetry
from fird.bound import (
    Bound,
    BoundSolver,
    ComplexBound,
    FarrowBound,
    FarrowBoundSolver,
    FarrowComplexBound,
)
from fird.constraint import (
    L1CoefficientsConstraint,
    LinearConstraint,
    MaxNonzeroCoefficientsConstraint,
)
from fird.designer import FarrowDesigner, FIRDesigner
from fird.farrow import (
    FarrowCoefficientConstraint,
    FarrowCoefficientObjective,
    FarrowDCConstraint,
    FarrowFixedCoefficientConstraint,
    FarrowLeastSquaresObjective,
    FarrowMinimaxConstraint,
)
from fird.joint import FIRCoefficients, FIRView
from fird.objective import L1CoefficientsObjective, MaxNonzeroCoefficientsObjective


@pytest.mark.parametrize(
    "domain", ["real", "complex", CoefficientDomain.REAL, CoefficientDomain.COMPLEX]
)
def test_coefficient_domain_inputs_resolve_to_enum(
    domain: Literal["real", "complex"] | CoefficientDomain,
) -> None:
    expected = CoefficientDomain(domain)
    assert not isinstance(expected, str)
    fir = FIRDesigner(4, L1CoefficientsObjective(), coefficient_domain=domain)
    farrow = FarrowDesigner(
        [3], FarrowCoefficientObjective(), coefficient_domain=domain
    )
    bank = FIRCoefficients(4, coefficient_domain=domain)
    assert fir.coefficient_domain is expected
    assert farrow.coefficient_domain is expected
    assert BoundSolver(4, coefficient_domain=domain).coefficient_domain is expected
    assert (
        FarrowBoundSolver([3], coefficient_domain=domain).coefficient_domain is expected
    )
    assert bank.coefficient_domain is expected
    assert FIRView(bank).coefficient_domain is expected
    assert FIRView(bank.decimate(2)).coefficient_domain is expected


def test_default_coefficient_domain_is_real() -> None:
    assert (
        FIRDesigner(4, L1CoefficientsObjective()).coefficient_domain
        is CoefficientDomain.REAL
    )
    assert (
        FarrowDesigner([3], FarrowCoefficientObjective()).coefficient_domain
        is CoefficientDomain.REAL
    )
    assert FIRCoefficients(4).coefficient_domain is CoefficientDomain.REAL


@pytest.mark.parametrize("mode", ["odd", Symmetry.ODD])
def test_symmetry_inputs_resolve_to_enum(mode: Literal["odd"] | Symmetry) -> None:
    designer = FIRDesigner(4, L1CoefficientsObjective(), symmetry=mode)
    solver = BoundSolver(4, symmetry=mode)
    bank = FIRCoefficients(4, symmetry=mode)
    assert designer.symmetry is Symmetry.ODD
    assert designer._problem._fir_symmetry is Symmetry.ODD
    assert solver.symmetry is Symmetry.ODD
    assert Bound(symmetry=mode).symmetry is Symmetry.ODD
    assert bank.symmetry is Symmetry.ODD
    assert FIRView(bank).symmetry is Symmetry.ODD
    assert not isinstance(designer.symmetry, str)
    assert designer.symmetry.value == "odd"


def test_symmetry_defaults_and_branch_modes() -> None:
    assert BoundSolver(2).symmetry is Symmetry.EVEN
    assert BoundSolver(2, coefficient_domain="complex").symmetry is Symmetry.NONE
    assert FarrowBoundSolver([3, 2], symmetry=Symmetry.ALTERNATING).symmetry == (
        Symmetry.EVEN,
        Symmetry.ODD,
    )
    designer = FarrowDesigner(
        [3, 3, 2], FarrowCoefficientObjective(), symmetry=[None, "even", Symmetry.ODD]
    )
    assert designer.symmetry == (Symmetry.NONE, Symmetry.EVEN, Symmetry.ODD)


@pytest.mark.parametrize("mode", [Symmetry.ZERO, Symmetry.ALTERNATING])
def test_non_tap_modes_rejected_for_fir(mode: Symmetry) -> None:
    with pytest.raises(ValueError, match="symmetry must be"):
        BoundSolver(2, symmetry=mode)


def test_constructor_arguments_match_designers() -> None:
    for bound_solver, designer in (
        (BoundSolver, FIRDesigner),
        (FarrowBoundSolver, FarrowDesigner),
    ):
        expected = dict(inspect.signature(designer).parameters)
        expected.pop("objective")
        assert dict(inspect.signature(bound_solver).parameters) == expected


@pytest.mark.parametrize("symmetry", ["even", "odd"])
def test_explicit_fir_symmetry_preserved_in_export(
    symmetry: Literal["even", "odd"],
) -> None:
    solver = BoundSolver(2, bounds=Bound(lower=-1, upper=1), symmetry=symmetry)
    solver.solve()
    assert solver.to_bound().symmetry is Symmetry(symmetry)


def test_complex_native_bound_exports_require_completed_solve() -> None:
    for solver in (
        BoundSolver(2, coefficient_domain="complex"),
        FarrowBoundSolver([3], coefficient_domain="complex"),
    ):
        with pytest.raises(RuntimeError, match="solve"):
            solver.to_bound()


@pytest.mark.parametrize("fractional_bits", [None, 2])
def test_fir_physical_units_and_export(fractional_bits: int | None) -> None:
    bound_solver = BoundSolver(
        2,
        fractional_bits=fractional_bits,
        gain=3,
        bounds=Bound(lower=[-0.3, 0.1], upper=[0.6, 0.9]),
    )
    results = bound_solver.solve()
    assert len(results) == 4
    assert all(pyo.check_optimal_termination(result) for result in results)
    expected_lower = [-0.3, 0.1] if fractional_bits is None else [-0.25, 0.25]
    expected_upper = [0.6, 0.9] if fractional_bits is None else [0.5, 0.75]
    lower, upper = bound_solver.get_bounds()
    np.testing.assert_allclose(lower, expected_lower)
    np.testing.assert_allclose(upper, expected_upper)
    designer = FIRDesigner(
        2,
        L1CoefficientsObjective(),
        fractional_bits=fractional_bits,
        gain=3,
        bounds=bound_solver.to_bound(),
    )
    assert pyo.check_optimal_termination(designer.solve())
    assert designer.get_impulse_response()[0] == pytest.approx(
        expected_lower[1], abs=2e-7
    )
    lower[:] = 99
    np.testing.assert_allclose(bound_solver.get_bounds()[0], expected_lower)


def test_coupled_coefficients_are_not_fixed_between_solves() -> None:
    # Explicit independent-tap counting keeps both endpoints at unit radius.
    bound_solver = BoundSolver(2, L1CoefficientsConstraint(1, whole_filter=False))
    bound_solver.solve()
    lower, upper = bound_solver.get_bounds()
    np.testing.assert_allclose(lower, [-1, -1])
    np.testing.assert_allclose(upper, [1, 1])
    assert len(bound_solver.problem.constraints) == 5


@pytest.mark.parametrize("symmetry", ["even", "odd"])
def test_frequency_constraints_gain_cascade_period(
    symmetry: Literal["even", "odd"],
) -> None:
    # For order one there is one independent coefficient. A constant cascade
    # and period two yield amplitude 4*c*cos(pi*f) or 4*c*sin(pi*f).
    f = 0.25
    basis = 4 * (np.cos(np.pi * f) if symmetry == "even" else np.sin(np.pi * f))
    bound_solver = BoundSolver(
        1,
        LinearConstraint([f], [0.4], [0.1]),
        symmetry=symmetry,
        cascade_filter=[2],
        period=2,
        gain=3,
    )
    bound_solver.solve()
    lower, upper = bound_solver.get_bounds()
    np.testing.assert_allclose(lower, [0.3 * 3 / basis])
    np.testing.assert_allclose(upper, [0.5 * 3 / basis])


def test_antisymmetric_fixed_center_and_sparsity() -> None:
    bound_solver = BoundSolver(
        2,
        [MaxNonzeroCoefficientsConstraint(1)],
        symmetry="odd",
        bigM=2,
        bounds=Bound(lower=-1, upper=1),
    )
    assert len(bound_solver.solve()) == 4
    lower, upper = bound_solver.get_bounds()
    np.testing.assert_allclose(lower, [0, -1])
    np.testing.assert_allclose(upper, [0, 1])


@pytest.mark.parametrize("bounds", [None, Bound(lower=1, upper=0)])
def test_infeasible_or_unbounded_has_no_export(bounds: object) -> None:
    bound_solver = BoundSolver(0, bounds=bounds)
    with pytest.raises(RuntimeError, match=r"minimum.*FilterTap"):
        bound_solver.solve()
    with pytest.raises(
        RuntimeError, match=r"minimum.*FilterTap.*Termination condition"
    ):
        bound_solver.solve(assert_optimal=True)
    assert len(bound_solver.results) == 1
    with pytest.raises(RuntimeError, match="solve"):
        bound_solver.get_bounds()
    with pytest.raises(RuntimeError, match="solve"):
        bound_solver.to_bound()


def test_export_requires_complete_success_and_resolve_clears_old_bounds() -> None:
    bound_solver = BoundSolver(0, bounds=Bound(lower=-1, upper=1))
    with pytest.raises(RuntimeError, match="solve"):
        bound_solver.to_bound()
    bound_solver.solve()
    result = SolverResults()
    result.solver.status = SolverStatus.ok
    result.solver.termination_condition = TerminationCondition.maxTimeLimit
    solver = Mock()
    solver.solve.return_value = result
    with pytest.raises(RuntimeError, match="maxTimeLimit"):
        bound_solver.solve(solver)
    assert bound_solver.results == [result]
    with pytest.raises(RuntimeError, match="solve"):
        bound_solver.to_bound()


@pytest.mark.parametrize("bits", [None, 2])
@pytest.mark.parametrize(
    "termination", [TerminationCondition.optimal, TerminationCondition.locallyOptimal]
)
def test_global_bounds_used_in_enclosing_direction(
    bits: int | None, termination: TerminationCondition
) -> None:
    bound_solver = BoundSolver(0, fractional_bits=bits, bounds=Bound(lower=-1, upper=1))
    var = bound_solver.problem.FilterTap[0]

    def endpoint(model: pyo.ConcreteModel, **kwargs: object) -> SolverResults:
        minimum = model.objective.sense == pyo.minimize
        var.set_value(
            (-1 if minimum else 1) if bits is not None else (-0.25 if minimum else 0.25)
        )
        result = SolverResults()
        result.solver.status = SolverStatus.ok
        result.solver.termination_condition = termination
        result.problem.lower_bound = -0.6 if minimum else 0.25
        result.problem.upper_bound = -0.25 if minimum else 0.6
        return result

    solver = Mock()
    solver.solve.side_effect = endpoint
    bound_solver.solve(solver)
    lower, upper = bound_solver.get_bounds()
    expected = 0.6 if bits is None else 0.5
    np.testing.assert_allclose(lower, [-expected])
    np.testing.assert_allclose(upper, [expected])


def test_local_endpoint_requires_enclosing_bound() -> None:
    bound_solver = BoundSolver(0, bounds=Bound(lower=-1, upper=1))
    bound_solver.problem.FilterTap[0].set_value(0)
    result = SolverResults()
    result.solver.status = SolverStatus.ok
    result.solver.termination_condition = TerminationCondition.locallyOptimal
    result.problem.upper_bound = 0
    solver = Mock()
    solver.solve.return_value = result
    with pytest.raises(RuntimeError, match=r"minimum.*finite lower_bound"):
        bound_solver.solve(solver)
    with pytest.raises(RuntimeError, match="solve"):
        bound_solver.to_bound()


def test_scaled_endpoint_constraints_reused_and_restored_on_failure() -> None:
    bounds = BoundSolver(2, bounds=Bound(lower=-1, upper=1))
    model = bounds.problem
    model.limit = pyo.Constraint(expr=model.FilterTap[0] <= 0.5)
    original = model.limit.expr
    expressions = []
    highs = pyo.SolverFactory("highs")

    def endpoint(model: pyo.ConcreteModel, **kwargs: object) -> SolverResults:
        expressions.append(model.limit.expr)
        if len(expressions) == 2:
            raise RuntimeError("interrupted")
        return highs.solve(model, **kwargs)

    solver = Mock()
    solver.solve.side_effect = endpoint
    with pytest.raises(RuntimeError, match="interrupted"):
        bounds.solve(solver, constraint_scale=10)
    assert expressions[0] is expressions[1]
    assert expressions[0] is not original
    assert model.limit.expr is original


@pytest.mark.parametrize("bits", [None, [2, None]])
def test_farrow_ragged_bounds_and_reuse(bits: object) -> None:
    constraints = [FarrowDCConstraint()]
    bounds = FarrowBound(
        lower=[[-0.3, 0.2, -0.1], [-0.4]], upper=[[0.4, 1, 0.6], [0.4]]
    )
    bound_solver = FarrowBoundSolver(
        [3, 1],
        constraints,
        bounds=bounds,
        fractional_bits=bits,
        tap_offsets=[0, 1],
        gain=1,
    )
    assert len(bound_solver.solve()) == 8
    lower, upper = bound_solver.get_bounds()
    # Sum(branch0)=1 and sum(branch1)=0 couple the individual intervals.
    expected_lower = [-0.3, 0.2, -0.1] if bits is None else [-0.25, 0.25, 0]
    expected_upper = [0.4, 1, 0.6] if bits is None else [0.25, 1, 0.5]
    np.testing.assert_allclose(lower[0], expected_lower, atol=1e-8)
    np.testing.assert_allclose(upper[0], expected_upper, atol=1e-8)
    np.testing.assert_allclose(lower[1], [0], atol=1e-8)
    np.testing.assert_allclose(upper[1], [0], atol=1e-8)
    designer = FarrowDesigner(
        [3, 1],
        FarrowCoefficientObjective(),
        constraints,
        bounds=bound_solver.to_bound(),
        fractional_bits=bits,
        tap_offsets=[0, 1],
    )
    assert pyo.check_optimal_termination(designer.solve())
    assert designer.objective_value == pytest.approx(1, abs=1e-7)
    lower[0][:] = 100
    assert bound_solver.get_bounds()[0][0][0] < 1


def test_farrow_quadratic_bound_solver_and_gain() -> None:
    if not pyo.SolverFactory("scip_direct").available(exception_flag=False):
        pytest.skip("No SCIP solver available")
    # |c/gain-1| <= .1 implies 1.8 <= c <= 2.2.
    bound_solver = FarrowBoundSolver(
        [1], FarrowMinimaxConstraint([0], [0], 0.1), gain=2
    )
    assert len(bound_solver.solve()) == 2
    lower, upper = bound_solver.get_bounds()
    np.testing.assert_allclose(lower[0], [1.8], atol=2e-5)
    np.testing.assert_allclose(upper[0], [2.2], atol=2e-5)


def test_farrow_symmetry_and_per_tap_bounds() -> None:
    bound_solver = FarrowBoundSolver(
        [3, 3],
        symmetry="alternating",
        fractional_bits=2,
        base_delay=1.5,
        bounds=FarrowBound(lower=-1, upper=1),
    )
    # Constraints on the non-representative taps still affect the endpoints.
    for p in (0, 1):
        bound_solver.problem.coefficients[p, 2].setlb(1)  # 0.25 in physical units
    assert len(bound_solver.solve()) == 6
    lower, upper = bound_solver.get_bounds()
    np.testing.assert_allclose(lower, [[0.25, -1, 0.25], [-1, 0, 0.25]])
    np.testing.assert_allclose(upper, [[1, 1, 1], [-0.25, 0, 1]])


def test_farrow_structural_zero_bounds_check_feasibility() -> None:
    solver = FarrowBoundSolver([1], symmetry=["odd"])
    solver.solve()
    np.testing.assert_array_equal(solver.get_bounds(), [[[0]], [[0]]])
    solver.problem.coefficients[0, 0].setlb(1)
    with pytest.raises(RuntimeError, match="Could not solve"):
        solver.solve()
    with pytest.raises(RuntimeError, match="successfully"):
        solver.get_bounds()


def test_farrow_selected_branch_array_bounds() -> None:
    designer = FarrowDesigner(
        [1, 2, 3],
        FarrowLeastSquaresObjective([0], [0]),
        bounds=FarrowBound(
            lower=[[-0.1, 0, 0.1], 0.2], upper=[[0.3, 0.4, 0.5], 0.6], subfilters=[2, 0]
        ),
    )
    assert designer.problem.coefficients[0, 0].bounds == (0.2, 0.6)
    assert designer.problem.coefficients[1, 0].bounds == (None, None)
    assert designer.problem.coefficients[2, 2].bounds == (0.1, 0.5)


@pytest.mark.parametrize(("lower", "upper"), [([[0, 0]], [[1]]), ([[0]], [[-1], [1]])])
def test_invalid_farrow_bound_shapes(lower: list, upper: list) -> None:
    with pytest.raises(ValueError, match=r"bounds must|branch bounds"):
        FarrowBoundSolver([1, 2], bounds=FarrowBound(lower=lower, upper=upper))


@pytest.mark.parametrize("padding", [-1, np.nan, np.inf])
def test_invalid_export_padding(padding: float) -> None:
    for bound_solver in (
        BoundSolver(0, bounds=Bound(lower=-1, upper=1)),
        FarrowBoundSolver([1], bounds=FarrowBound(lower=-1, upper=1)),
    ):
        bound_solver.solve()
        with pytest.raises(ValueError, match="padding"):
            bound_solver.to_bound(padding=padding)


@pytest.mark.parametrize("bits", [None, 2])
def test_native_bounds_rounding_and_export(bits: int | None) -> None:
    bounds = Bound(lower=[-0.3, 0.1], upper=[0.6, 0.9])
    bound_solver = BoundSolver(2, bounds=bounds, fractional_bits=bits, gain=3)
    expected_lower = [-0.3, 0.1] if bits is None else [-0.25, 0.25]
    expected_upper = [0.6, 0.9] if bits is None else [0.5, 0.75]
    scale = 2 ** (bits or 0)
    assert len(bound_solver.problem.constraints) == 0
    for var, low, high in zip(
        bound_solver.problem.FilterTap.values(),
        expected_lower,
        expected_upper,
        strict=True,
    ):
        np.testing.assert_allclose(var.bounds, [low * scale, high * scale])
    bound_solver.solve()
    designer = FIRDesigner(
        2,
        L1CoefficientsObjective(),
        bounds=bound_solver.to_bound(padding=0),
        fractional_bits=bits,
        gain=3,
    )
    assert pyo.check_optimal_termination(designer.solve())
    assert designer.get_impulse_response()[0] == pytest.approx(expected_lower[1])


@pytest.mark.parametrize("bits", [None, 2])
@pytest.mark.parametrize("use_l1", [False, True])
def test_bounds_fix_nonzeros_and_replace_big_m(bits: int | None, use_l1: bool) -> None:
    designer = FIRDesigner(
        4,
        L1CoefficientsObjective() if use_l1 else MaxNonzeroCoefficientsObjective(),
        MaxNonzeroCoefficientsConstraint(2),
        bounds=Bound(lower=[2, -4, 0], upper=[3, -3, 0]),
        fractional_bits=bits,
        bigM=0.1,
    )
    indicators = designer._Linf_coefficients
    assert all(v.fixed for v in indicators.values())
    assert [pyo.value(v) for v in indicators.values()] == [1, 1, 0]
    assert pyo.check_optimal_termination(designer.solve())
    assert designer.objective_value == pytest.approx(8 if use_l1 else 2)
    # The mandatory nonzeros must still count against the budget.
    designer._problem.constraints.add(pyo.quicksum(indicators.values()) <= 1)
    result = pyo.SolverFactory("highs").solve(designer._problem, load_solutions=False)
    assert result.solver.termination_condition == TerminationCondition.infeasible


def test_grid_rounding_can_force_zero_and_antisymmetric_center() -> None:
    designer = FIRDesigner(
        2,
        L1CoefficientsObjective(),
        MaxNonzeroCoefficientsConstraint(0),
        bounds=Bound(lower=-0.1, upper=0.1),
        fractional_bits=2,
        symmetry="odd",
    )
    assert all(
        v.fixed and pyo.value(v) == 0 for v in designer._Linf_coefficients.values()
    )
    assert pyo.check_optimal_termination(designer.solve())


@pytest.mark.parametrize("bits", [None, 2])
def test_one_sided_mandatory_nonzeros_need_no_fallback(bits: int | None) -> None:
    bounds = Bound(lower=[150, None], upper=[None, -150])
    target = LinearConstraint([0], [-170], [0])
    cost = MaxNonzeroCoefficientsObjective()
    # DC response requires the negative tap to extend below its explicit upper bound.
    designer = FIRDesigner(2, cost, target, bounds=bounds, fractional_bits=bits, bigM=1)
    pyo.assert_optimal_termination(designer.solve())
    assert designer.objective_value == 2
    assert designer.get_impulse_response()[0] <= -160


def test_farrow_fixed_coefficient_precedes_nonzero_budget() -> None:
    fixed = FarrowFixedCoefficientConstraint(0, 0, 150)
    constraints = [FarrowCoefficientConstraint(2, "nonzero"), fixed]
    solver = FarrowBoundSolver([2], constraints, fractional_bits=2, symmetry=["odd"])
    solver.solve()
    lower, upper = solver.get_bounds()
    np.testing.assert_array_equal(lower[0], [150, -150])
    np.testing.assert_array_equal(upper[0], lower[0])


def test_bound_solver_rechecks_explicit_endpoints_on_each_solve() -> None:
    solver = BoundSolver(0, MaxNonzeroCoefficientsConstraint(1), bigM=1)
    var = solver.problem.FilterTap[0]
    for lower, upper in [(None, 180), (-170, None), (None, None)]:
        var.setlb(lower)
        var.setub(upper)
        solver.solve()
        np.testing.assert_allclose(solver.get_bounds(), [[lower or -1], [upper or 1]])


def test_native_bounds_reuse_unbounded_entries_and_intersection() -> None:
    lower = np.array([0.2, np.nan, -np.inf])
    bounds = Bound(lower=lower, upper=[np.inf, 0.7, np.nan])
    lower[:] = 99
    designer = FIRDesigner(
        4,
        L1CoefficientsObjective(),
        bounds=bounds,
    )
    Bound(lower=-1, upper=1).apply_to(designer._coefficients)
    assert [v.bounds for v in designer._coefficients.values()] == [
        (0.2, 1),
        (-1, 0.7),
        (-1, 1),
    ]
    assert pyo.check_optimal_termination(designer.solve())


def test_mixed_intervals_allow_zero_with_nonzero_objective() -> None:
    designer = FIRDesigner(
        4,
        MaxNonzeroCoefficientsObjective(),
        LinearConstraint([0], [1], [0]),
        bounds=Bound(lower=[-2, -2, 0], upper=[2, 2, 0]),
        bigM=0.1,
    )
    assert pyo.check_optimal_termination(designer.solve())
    assert designer.objective_value == pytest.approx(1)


def test_native_bounds_reject_incompatible_shape() -> None:
    with pytest.raises(ValueError, match="broadcast"):
        BoundSolver(4, bounds=Bound(lower=[0, 0]))


def test_bounds_cannot_exclude_fixed_antisymmetric_center() -> None:
    with pytest.raises(ValueError, match="exclude fixed coefficient"):
        FIRDesigner(2, L1CoefficientsObjective(), bounds=Bound(lower=1), symmetry="odd")


@pytest.mark.parametrize("bits", [None, [2, None]])
def test_farrow_native_bounds_fix_sparsity_indicators(bits: object) -> None:
    designer = FarrowDesigner(
        [2, 1],
        FarrowCoefficientObjective("nonzero"),
        bounds=FarrowBound(lower=[[0.1, -0.1], -2], upper=[[0.9, 0.1], -1]),
        fractional_bits=bits,
        gain=3,
    )
    indicators = designer.problem.nonzero_coefficients
    assert indicators[0, 0].fixed
    assert pyo.value(indicators[0, 0]) == 1
    assert indicators[1, 0].fixed
    assert pyo.value(indicators[1, 0]) == 1
    if bits is not None:
        assert indicators[0, 1].fixed
        assert pyo.value(indicators[0, 1]) == 0
    assert pyo.check_optimal_termination(designer.solve())
    assert designer.objective_value == pytest.approx(2)
    designer.problem.constraints.add(pyo.quicksum(indicators.values()) <= 1)
    result = pyo.SolverFactory("highs").solve(designer.problem, load_solutions=False)
    assert result.solver.termination_condition == TerminationCondition.infeasible


def test_farrow_partial_bounds_are_reusable_and_copied() -> None:
    lower = [np.array([np.nan, 0.1]), np.array([-np.inf])]
    selected = [1, 0]
    bounds = FarrowBound(lower=lower, subfilters=selected)
    lower[0][:] = 100
    selected.reverse()
    for _ in range(2):
        designer = FarrowDesigner(
            [1, 2],
            FarrowLeastSquaresObjective([0], [0]),
            bounds=bounds,
            fractional_bits=[None, 2],
        )
        assert designer.problem.coefficients[0, 0].bounds == (None, None)
        assert designer.problem.coefficients[1, 0].bounds == (None, None)
        assert designer.problem.coefficients[1, 1].bounds == (1, None)
    with pytest.raises(ValueError, match="finite coefficient bounds"):
        FarrowDesigner([1, 2], FarrowCoefficientObjective("nonzero"), bounds=bounds)


@pytest.mark.parametrize("subfilters", [[], [0, 0], [2], [-1], [True]])
def test_farrow_bounds_validate_branch_selection(subfilters: list) -> None:
    with pytest.raises(ValueError, match="subfilter"):
        FarrowBoundSolver([1, 2], bounds=FarrowBound(lower=0, subfilters=subfilters))


@pytest.mark.parametrize(
    ("odd_length", "symmetry", "expected_lower", "expected_upper"),
    [
        (True, "none", [-0.2, 0.1, 0.3], [0.4, 0.5, 0.7]),
        (True, "even", [0.3, 0.1, -0.2, 0.1, 0.3], [0.7, 0.5, 0.4, 0.5, 0.7]),
        (True, "odd", [-0.7, -0.5, 0, 0.1, 0.3], [-0.3, -0.1, 0, 0.5, 0.7]),
        (
            False,
            "even",
            [0.3, 0.1, -0.2, -0.2, 0.1, 0.3],
            [0.7, 0.5, 0.4, 0.4, 0.5, 0.7],
        ),
        (
            False,
            "odd",
            [-0.7, -0.5, -0.4, -0.2, 0.1, 0.3],
            [-0.3, -0.1, 0.2, 0.4, 0.5, 0.7],
        ),
    ],
)
def test_bound_plot_whole_response(
    odd_length: bool,
    symmetry: Literal["none", "even", "odd"],
    expected_lower: list,
    expected_upper: list,
) -> None:
    bounds = Bound(
        lower=[-0.2, 0.1, 0.3],
        upper=[0.4, 0.5, 0.7],
        odd_length=odd_length,
        symmetry=symmetry,
    )
    axes = Mock()
    bounds.plot(axes, label="Bounds", linewidth=3)
    indices, lower, upper = axes.vlines.call_args.args
    np.testing.assert_array_equal(indices, np.arange(len(expected_lower)))
    np.testing.assert_allclose(lower, expected_lower)
    np.testing.assert_allclose(upper, expected_upper)
    assert axes.vlines.call_args.kwargs["label"] == "Bounds"
    # Plotting must leave stored independent intervals unchanged.
    np.testing.assert_array_equal(bounds._lower, [-0.2, 0.1, 0.3])
    np.testing.assert_array_equal(bounds._upper, [0.4, 0.5, 0.7])


@pytest.mark.parametrize("symmetry", ["even", "odd"])
def test_bound_plot_independent_coefficients(symmetry: Literal["even", "odd"]) -> None:
    bounds = Bound(lower=[-0.2, 0.1], upper=[0.4, 0.5], symmetry=symmetry)
    axes = Mock()
    bounds.plot(axes, whole=False)
    indices, lower, upper = axes.vlines.call_args.args
    np.testing.assert_array_equal(indices, [0, 1])
    np.testing.assert_allclose(lower, [-0.2 if symmetry == "even" else 0, 0.1])
    np.testing.assert_allclose(upper, [0.4 if symmetry == "even" else 0, 0.5])


def test_bound_plot_scalar_and_one_sided_endpoints() -> None:
    axes = Mock()
    bounds = Bound(lower=-1, upper=2)
    assert bounds.odd_length
    assert bounds.symmetry is Symmetry.EVEN
    with pytest.raises(ValueError, match="num_coefficients"):
        bounds.plot(axes)
    bounds.plot(axes, num_coefficients=2)
    np.testing.assert_array_equal(axes.vlines.call_args.args[1], [-1, -1, -1])
    np.testing.assert_array_equal(axes.vlines.call_args.args[2], [2, 2, 2])
    axes.reset_mock()
    Bound(
        lower=[np.nan, 0.1], upper=[1, np.inf], symmetry="odd", odd_length=False
    ).plot(axes)
    assert len(axes.vlines.call_args.args[0]) == 0
    np.testing.assert_array_equal(axes.plot.call_args_list[0].args[0], [1, 3])
    np.testing.assert_allclose(axes.plot.call_args_list[0].args[1], [-1, 0.1])
    np.testing.assert_array_equal(axes.plot.call_args_list[1].args[0], [0, 2])
    np.testing.assert_allclose(axes.plot.call_args_list[1].args[1], [-0.1, 1])


@pytest.mark.parametrize("count", [0, -1, True, 1.5])
def test_bound_plot_invalid_count(count: object) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        Bound(lower=-1, upper=1).plot(Mock(), num_coefficients=count)


def test_bound_plot_invalid_intervals() -> None:
    with pytest.raises(ValueError, match="symmetry must be"):
        Bound(symmetry=True)
    with pytest.raises(ValueError, match="lower <= upper"):
        Bound(lower=[1], upper=[0]).plot(Mock())
    with pytest.raises(ValueError, match="zero antisymmetric center"):
        Bound(lower=[1], upper=[2], symmetry="odd").plot(Mock())
    with pytest.raises(ValueError, match="finite bound"):
        Bound(lower=[np.nan], upper=[np.inf]).plot(Mock())
    with pytest.raises(ValueError, match="broadcast"):
        Bound(lower=[0, 0], upper=[1, 1, 1]).plot(Mock())


@pytest.mark.parametrize("filter_order", [2, 3])
@pytest.mark.parametrize("symmetry", ["even", "odd"])
def test_exported_bounds_preserve_plot_metadata(
    filter_order: int, symmetry: Literal["even", "odd"]
) -> None:
    solver = BoundSolver(
        filter_order, bounds=Bound(lower=-1, upper=1), symmetry=symmetry
    )
    solver.solve()
    bounds = solver.to_bound()
    assert bounds.odd_length == (filter_order % 2 == 0)
    assert bounds.symmetry is Symmetry(symmetry)
    axes = Mock()
    bounds.plot(axes)
    assert len(axes.vlines.call_args.args[0]) == filter_order + 1


@pytest.mark.parametrize("spacing", [0, 0.2])
def test_farrow_bound_plot_offsets_selection_and_ragged_lengths(spacing: float) -> None:
    bounds = FarrowBound(
        lower=[[-0.2, 0.1, 0.3], [-0.4, 0.2]],
        upper=[[0.4, 0.5, 0.7], [-0.1, 0.6]],
        subfilters=[2, 0],
        tap_offsets=[1, 0],
    )
    axes = Mock()
    bounds.plot(axes, x_offset=spacing, linewidth=3, alpha=0.5)
    first, second = axes.vlines.call_args_list
    np.testing.assert_allclose(first.args[0], np.array([1, 2, 3]) - spacing / 2)
    np.testing.assert_allclose(second.args[0], np.array([0, 1]) + spacing / 2)
    np.testing.assert_allclose(first.args[1], [-0.2, 0.1, 0.3])
    np.testing.assert_allclose(second.args[2], [-0.1, 0.6])
    assert first.kwargs == {
        "color": "C2",
        "label": "Subfilter 2",
        "linewidth": 3,
        "alpha": 0.5,
    }
    assert second.kwargs["color"] == "C0"
    assert second.kwargs["label"] == "Subfilter 0"
    axes.reset_mock()
    bounds.plot(axes, x_offset=0, tap_offsets=[0, 0])
    np.testing.assert_array_equal(axes.vlines.call_args_list[0].args[0], [0, 1, 2])
    np.testing.assert_array_equal(bounds.lower[0], [-0.2, 0.1, 0.3])
    assert bounds.tap_offsets == (1, 0)


def test_farrow_bound_plot_scalar_bounds_and_style_overrides() -> None:
    axes = Mock()
    bounds = FarrowBound(lower=-1, upper=2)
    with pytest.raises(ValueError, match="lengths is required"):
        bounds.plot(axes)
    bounds.plot(axes, lengths=[3, 1], x_offset=0, color="red", label="Bounds")
    assert len(axes.vlines.call_args_list) == 2
    np.testing.assert_array_equal(axes.vlines.call_args_list[0].args[0], [0, 1, 2])
    np.testing.assert_array_equal(axes.vlines.call_args_list[1].args[0], [0])
    for call in axes.vlines.call_args_list:
        assert call.kwargs == {"color": "red", "label": "Bounds"}
        np.testing.assert_array_equal(call.args[1], [-1] * len(call.args[0]))
        np.testing.assert_array_equal(call.args[2], [2] * len(call.args[0]))


def test_farrow_bound_plot_one_sided_and_unbounded_branches() -> None:
    bounds = FarrowBound(upper=[[1, 0.5], [np.nan]], tap_offsets=[1, 0])
    axes = Mock()
    bounds.plot(axes, x_offset=0)
    assert axes.vlines.call_count == 1
    assert len(axes.vlines.call_args.args[0]) == 0
    np.testing.assert_array_equal(axes.plot.call_args_list[1].args[0], [1, 2])
    np.testing.assert_array_equal(axes.plot.call_args_list[1].args[1], [1, 0.5])
    with pytest.raises(ValueError, match="finite bound"):
        FarrowBound(lower=[[np.nan]]).plot(Mock())


@pytest.mark.parametrize("spacing", [-0.1, np.inf, np.nan])
def test_farrow_bound_plot_invalid_spacing(spacing: float) -> None:
    with pytest.raises(ValueError, match="x_offset"):
        FarrowBound(lower=[[0]], upper=[[1]]).plot(Mock(), x_offset=spacing)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"lengths": []},
        {"lengths": [0]},
        {"lengths": [True]},
        {"lengths": [1.5]},
        {"lengths": [1, 1]},
        {"tap_offsets": [0, 1]},
        {"tap_offsets": [-1]},
        {"tap_offsets": [0.5]},
    ],
)
def test_farrow_bound_plot_invalid_layout(kwargs: dict) -> None:
    with pytest.raises(ValueError, match=r"lengths|tap_offsets|one entry"):
        FarrowBound(lower=[[0]], upper=[[1]]).plot(Mock(), **kwargs)


def test_farrow_bound_plot_invalid_selection_and_bounds() -> None:
    with pytest.raises(ValueError, match="selected subfilters"):
        FarrowBound(lower=[[0]], upper=[[1]], subfilters=[0, 1]).plot(Mock())
    with pytest.raises(ValueError, match="distinct nonnegative"):
        FarrowBound(lower=[[0], [0]], upper=1, subfilters=[0, 0]).plot(Mock())
    with pytest.raises(ValueError, match="one entry"):
        FarrowBound(lower=[[0]], upper=[[1], [1]]).plot(Mock())
    with pytest.raises(ValueError, match="lower <= upper"):
        FarrowBound(lower=[[2]], upper=[[1]]).plot(Mock())
    with pytest.raises(ValueError, match="lengths is required"):
        FarrowBound(lower=[0, 0], upper=[1, 1]).plot(Mock())


def test_farrow_export_preserves_plot_offsets() -> None:
    solver = FarrowBoundSolver(
        [3, 1], bounds=FarrowBound(lower=-1, upper=1), tap_offsets=[0, 2]
    )
    solver.solve()
    bounds = solver.to_bound()
    assert bounds.tap_offsets == (0, 2)
    axes = Mock()
    bounds.plot(axes, x_offset=0)
    np.testing.assert_array_equal(axes.vlines.call_args_list[0].args[0], [0, 1, 2])
    np.testing.assert_array_equal(axes.vlines.call_args_list[1].args[0], [2])


def test_bound_solver_rejects_invalid_design_options() -> None:
    with pytest.raises(ValueError, match="filter_order must be a nonnegative integer"):
        BoundSolver(-1)
    with pytest.raises(
        ValueError, match="fractional_bits must be a nonnegative integer"
    ):
        BoundSolver(4, fractional_bits=-1)
    with pytest.raises(ValueError, match="do not support magnitude phase modes"):
        BoundSolver(4, phase="minimum")


def test_farrow_bound_missing_last_tap() -> None:
    with pytest.raises(
        ValueError, match="branch bounds must match the subfilter length"
    ):
        FarrowBoundSolver([3, 2], bounds=FarrowBound(lower=[[-1, -1], -1]))


def test_bounds_reject_transposed_branch_limits() -> None:
    with pytest.raises(ValueError, match="lower <= upper"):
        FarrowBound(lower=0.5, upper=-0.5)
    with pytest.raises(ValueError, match="lower <= upper"):
        FarrowBoundSolver([2], bounds=FarrowBound(lower=[[0, 0.5]], upper=[[1, 0.25]]))
    with pytest.raises(ValueError, match="must contain branch scalars or arrays"):
        FarrowBound(lower=[])


def test_fir_bound_excludes_all_fixed_point_values() -> None:
    with pytest.raises(ValueError, match="no feasible grid value"):
        BoundSolver(2, fractional_bits=2, bounds=Bound(lower=0.05, upper=0.2))


def test_complex_bound_container_requires_matching_bound_family() -> None:
    with pytest.raises(TypeError, match="real and imag must be Bound objects"):
        ComplexBound(real=FarrowBound(lower=-1))
    with pytest.raises(TypeError, match="real and imag must be FarrowBound objects"):
        FarrowComplexBound(imag=Bound(upper=1))


def test_farrow_bound_excludes_previously_fixed_tap() -> None:
    designer = FarrowDesigner(
        [3], FarrowCoefficientObjective(), FarrowFixedCoefficientConstraint(0, 1, 0)
    )
    with pytest.raises(ValueError, match="Bounds exclude fixed coefficient"):
        FarrowBound(lower=[[-1, 0.25, -1]]).apply_to(
            designer.problem.coefficients, designer.fractional_bits
        )


def test_nonfinite_solver_endpoint_invalidates_export() -> None:
    bounds = BoundSolver(0, bounds=Bound(lower=-1, upper=1))
    bounds.problem.FilterTap[0].set_value(np.nan, skip_validation=True)
    result = SolverResults()
    result.solver.status = SolverStatus.ok
    result.solver.termination_condition = TerminationCondition.optimal
    solver = Mock()
    solver.solve.return_value = result
    with pytest.raises(RuntimeError, match="nonfinite coefficient endpoint"):
        bounds.solve(solver)
    with pytest.raises(RuntimeError, match="solve"):
        bounds.to_bound()
