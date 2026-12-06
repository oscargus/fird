import inspect
from unittest.mock import Mock

import numpy as np
import pyomo.environ as pyo
import pytest
from pyomo.opt import SolverResults, SolverStatus, TerminationCondition

from fird.bounder import Bound, Bounder, FarrowBound, FarrowBounder
from fird.constraint import (
    L1CoefficientsConstraint,
    LinearConstraint,
    MaxNonzeroCoefficientsConstraint,
)
from fird.designer import FarrowDesigner, FIRDesigner
from fird.farrow import (
    FarrowCoefficientObjective,
    FarrowDCConstraint,
    FarrowLeastSquaresObjective,
    FarrowResponseConstraint,
)
from fird.objective import L1CoefficientsObjective, MaxNonzeroCoefficientsObjective


def test_constructor_arguments_match_designers() -> None:
    for bounder, designer in ((Bounder, FIRDesigner), (FarrowBounder, FarrowDesigner)):
        expected = dict(inspect.signature(designer).parameters)
        expected.pop("objective")
        assert dict(inspect.signature(bounder).parameters) == expected


@pytest.mark.parametrize("fractional_bits", [None, 2])
def test_fir_physical_units_and_export(fractional_bits: int | None) -> None:
    bounder = Bounder(
        2,
        fractional_bits=fractional_bits,
        gain=3,
        bounds=Bound(lower=[-0.3, 0.1], upper=[0.6, 0.9]),
    )
    results = bounder.solve()
    assert len(results) == 4
    assert all(pyo.check_optimal_termination(result) for result in results)
    expected_lower = [-0.3, 0.1] if fractional_bits is None else [-0.25, 0.25]
    expected_upper = [0.6, 0.9] if fractional_bits is None else [0.5, 0.75]
    lower, upper = bounder.get_bounds()
    np.testing.assert_allclose(lower, expected_lower)
    np.testing.assert_allclose(upper, expected_upper)
    designer = FIRDesigner(
        2,
        L1CoefficientsObjective(),
        fractional_bits=fractional_bits,
        gain=3,
        bounds=bounder.to_bound(),
    )
    assert pyo.check_optimal_termination(designer.solve())
    assert designer.get_impulse_response()[0] == pytest.approx(
        expected_lower[1], abs=2e-7
    )
    lower[:] = 99
    np.testing.assert_allclose(bounder.get_bounds()[0], expected_lower)


def test_coupled_coefficients_are_not_fixed_between_solves() -> None:
    # |center| + |outer| <= 1: every independent coefficient spans [-1, 1].
    bounder = Bounder(2, L1CoefficientsConstraint(1))
    bounder.solve()
    lower, upper = bounder.get_bounds()
    np.testing.assert_allclose(lower, [-1, -1])
    np.testing.assert_allclose(upper, [1, 1])
    assert len(bounder.problem.constraints) == 5


@pytest.mark.parametrize("even_symmetry", [True, False])
def test_frequency_constraints_gain_cascade_period(even_symmetry: bool) -> None:
    # For order one there is one independent coefficient. A constant cascade
    # and period two yield amplitude 4*c*cos(pi*f) or 4*c*sin(pi*f).
    f = 0.25
    basis = 4 * (np.cos(np.pi * f) if even_symmetry else np.sin(np.pi * f))
    bounder = Bounder(
        1,
        LinearConstraint([f], [0.4], [0.1]),
        even_symmetry=even_symmetry,
        cascade_filter=[2],
        period=2,
        gain=3,
    )
    bounder.solve()
    lower, upper = bounder.get_bounds()
    np.testing.assert_allclose(lower, [0.3 * 3 / basis])
    np.testing.assert_allclose(upper, [0.5 * 3 / basis])


def test_antisymmetric_fixed_center_and_sparsity() -> None:
    bounder = Bounder(
        2,
        [MaxNonzeroCoefficientsConstraint(1)],
        even_symmetry=False,
        bigM=2,
        bounds=Bound(lower=-1, upper=1),
    )
    assert len(bounder.solve()) == 4
    lower, upper = bounder.get_bounds()
    np.testing.assert_allclose(lower, [0, -1])
    np.testing.assert_allclose(upper, [0, 1])


@pytest.mark.parametrize("bounds", [None, Bound(lower=1, upper=0)])
def test_infeasible_or_unbounded_has_no_export(bounds: object) -> None:
    bounder = Bounder(0, bounds=bounds)
    with pytest.raises(RuntimeError, match=r"minimum.*FilterTap"):
        bounder.solve()
    with pytest.raises(RuntimeError, match="solve"):
        bounder.get_bounds()
    with pytest.raises(RuntimeError, match="solve"):
        bounder.to_bound()


def test_export_requires_complete_success_and_resolve_clears_old_bounds() -> None:
    bounder = Bounder(0, bounds=Bound(lower=-1, upper=1))
    with pytest.raises(RuntimeError, match="solve"):
        bounder.to_bound()
    bounder.solve()
    result = SolverResults()
    result.solver.status = SolverStatus.ok
    result.solver.termination_condition = TerminationCondition.maxTimeLimit
    solver = Mock()
    solver.solve.return_value = result
    with pytest.raises(RuntimeError, match="maxTimeLimit"):
        bounder.solve(solver)
    assert bounder.results == [result]
    with pytest.raises(RuntimeError, match="solve"):
        bounder.to_bound()


@pytest.mark.parametrize("bits", [None, 2])
def test_global_bounds_used_in_enclosing_direction(bits: int | None) -> None:
    bounder = Bounder(0, fractional_bits=bits, bounds=Bound(lower=-1, upper=1))
    var = bounder.problem.FilterTap[0]

    def endpoint(model: pyo.ConcreteModel, **kwargs: object) -> SolverResults:
        minimum = model.objective.sense == pyo.minimize
        var.set_value(
            (-1 if minimum else 1) if bits is not None else (-0.25 if minimum else 0.25)
        )
        result = SolverResults()
        result.solver.status = SolverStatus.ok
        result.solver.termination_condition = TerminationCondition.optimal
        result.problem.lower_bound = -0.6 if minimum else 0.25
        result.problem.upper_bound = -0.25 if minimum else 0.6
        return result

    solver = Mock()
    solver.solve.side_effect = endpoint
    bounder.solve(solver)
    lower, upper = bounder.get_bounds()
    expected = 0.6 if bits is None else 0.5
    np.testing.assert_allclose(lower, [-expected])
    np.testing.assert_allclose(upper, [expected])


@pytest.mark.parametrize("bits", [None, [2, None]])
def test_farrow_ragged_bounds_and_reuse(bits: object) -> None:
    constraints = [FarrowDCConstraint()]
    bounds = FarrowBound(
        lower=[[-0.3, 0.2, -0.1], [-0.4]], upper=[[0.4, 1, 0.6], [0.4]]
    )
    bounder = FarrowBounder(
        [3, 1],
        constraints,
        bounds=bounds,
        fractional_bits=bits,
        tap_offsets=[0, 1],
        gain=1,
    )
    assert len(bounder.solve()) == 8
    lower, upper = bounder.get_bounds()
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
        bounds=bounder.to_bound(),
        fractional_bits=bits,
        tap_offsets=[0, 1],
    )
    assert pyo.check_optimal_termination(designer.solve())
    assert designer.objective_value == pytest.approx(1, abs=1e-7)
    lower[0][:] = 100
    assert bounder.get_bounds()[0][0][0] < 1


def test_farrow_quadratic_bound_solver_and_gain() -> None:
    if not pyo.SolverFactory("scip_direct").available(exception_flag=False):
        pytest.skip("No SCIP solver available")
    # |c/gain-1| <= .1 implies 1.8 <= c <= 2.2.
    bounder = FarrowBounder([1], FarrowResponseConstraint([0], [0], 0.1), gain=2)
    assert len(bounder.solve()) == 2
    lower, upper = bounder.get_bounds()
    np.testing.assert_allclose(lower[0], [1.8], atol=2e-5)
    np.testing.assert_allclose(upper[0], [2.2], atol=2e-5)


def test_farrow_symmetry_and_per_tap_bounds() -> None:
    bounder = FarrowBounder(
        [3, 3],
        symmetry="alternating",
        fractional_bits=2,
        base_delay=1.5,
        bounds=FarrowBound(lower=-1, upper=1),
    )
    bounder.solve()
    lower, upper = bounder.get_bounds()
    np.testing.assert_allclose(lower, [[-1, -1, -1], [-1, 0, -1]])
    np.testing.assert_allclose(upper, [[1, 1, 1], [1, 0, 1]])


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
        FarrowBounder([1, 2], bounds=FarrowBound(lower=lower, upper=upper))


@pytest.mark.parametrize("padding", [-1, np.nan, np.inf])
def test_invalid_export_padding(padding: float) -> None:
    for bounder in (
        Bounder(0, bounds=Bound(lower=-1, upper=1)),
        FarrowBounder([1], bounds=FarrowBound(lower=-1, upper=1)),
    ):
        bounder.solve()
        with pytest.raises(ValueError, match="padding"):
            bounder.to_bound(padding=padding)


@pytest.mark.parametrize("bits", [None, 2])
def test_native_bounds_rounding_and_export(bits: int | None) -> None:
    bounds = Bound(lower=[-0.3, 0.1], upper=[0.6, 0.9])
    bounder = Bounder(2, bounds=bounds, fractional_bits=bits, gain=3)
    expected_lower = [-0.3, 0.1] if bits is None else [-0.25, 0.25]
    expected_upper = [0.6, 0.9] if bits is None else [0.5, 0.75]
    scale = 2 ** (bits or 0)
    assert len(bounder.problem.constraints) == 0
    for var, low, high in zip(
        bounder.problem.FilterTap.values(), expected_lower, expected_upper, strict=True
    ):
        np.testing.assert_allclose(var.bounds, [low * scale, high * scale])
    bounder.solve()
    designer = FIRDesigner(
        2,
        L1CoefficientsObjective(),
        bounds=bounder.to_bound(padding=0),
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
    assert designer.objective_value == pytest.approx(5 if use_l1 else 2)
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
        even_symmetry=False,
    )
    assert all(
        v.fixed and pyo.value(v) == 0 for v in designer._Linf_coefficients.values()
    )
    assert pyo.check_optimal_termination(designer.solve())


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
        Bounder(4, bounds=Bound(lower=[0, 0]))


def test_bounds_cannot_exclude_fixed_antisymmetric_center() -> None:
    with pytest.raises(ValueError, match="exclude fixed coefficient"):
        FIRDesigner(
            2, L1CoefficientsObjective(), bounds=Bound(lower=1), even_symmetry=False
        )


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
        FarrowBounder([1, 2], bounds=FarrowBound(lower=0, subfilters=subfilters))
