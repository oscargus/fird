import inspect
from unittest.mock import Mock

import numpy as np
import pyomo.environ as pyo
import pytest
from pyomo.opt import SolverResults, SolverStatus, TerminationCondition

from fird.bounder import Bounder, FarrowBounder
from fird.constraint import (
    CoefficientBoundConstraint,
    L1CoefficientsConstraint,
    LinearConstraint,
    MaxNonzeroCoefficientsConstraint,
)
from fird.designer import FarrowDesigner, FIRDesigner
from fird.farrow import (
    FarrowCoefficientBoundConstraint,
    FarrowCoefficientObjective,
    FarrowDCConstraint,
    FarrowLeastSquaresObjective,
    FarrowResponseConstraint,
)
from fird.objective import L1CoefficientsObjective


def test_constructor_arguments_match_designers() -> None:
    for bounder, designer in ((Bounder, FIRDesigner), (FarrowBounder, FarrowDesigner)):
        expected = dict(inspect.signature(designer).parameters)
        expected.pop("objective")
        assert dict(inspect.signature(bounder).parameters) == expected


@pytest.mark.parametrize("fractional_bits", [None, 2])
def test_fir_physical_units_and_export(fractional_bits: int | None) -> None:
    bounder = Bounder(
        2,
        CoefficientBoundConstraint(lower=[-0.3, 0.1], upper=[0.6, 0.9]),
        fractional_bits=fractional_bits,
        gain=3,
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
        bounder.to_constraint(),
        fractional_bits=fractional_bits,
        gain=3,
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
        [
            CoefficientBoundConstraint(lower=-1, upper=1),
            MaxNonzeroCoefficientsConstraint(1),
        ],
        even_symmetry=False,
        bigM=2,
    )
    assert len(bounder.solve()) == 4
    lower, upper = bounder.get_bounds()
    np.testing.assert_allclose(lower, [0, -1])
    np.testing.assert_allclose(upper, [0, 1])


@pytest.mark.parametrize(
    "constraints", [None, CoefficientBoundConstraint(lower=1, upper=0)]
)
def test_infeasible_or_unbounded_has_no_export(constraints: object) -> None:
    bounder = Bounder(0, constraints)
    with pytest.raises(RuntimeError, match=r"minimum.*FilterTap"):
        bounder.solve()
    with pytest.raises(RuntimeError, match="solve"):
        bounder.get_bounds()
    with pytest.raises(RuntimeError, match="solve"):
        bounder.to_constraint()


def test_export_requires_complete_success_and_resolve_clears_old_bounds() -> None:
    bounder = Bounder(0, CoefficientBoundConstraint(lower=-1, upper=1))
    with pytest.raises(RuntimeError, match="solve"):
        bounder.to_constraint()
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
        bounder.to_constraint()


@pytest.mark.parametrize("bits", [None, 2])
def test_global_bounds_used_in_enclosing_direction(bits: int | None) -> None:
    bounder = Bounder(
        0, CoefficientBoundConstraint(lower=-1, upper=1), fractional_bits=bits
    )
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
    constraints = [
        FarrowDCConstraint(),
        FarrowCoefficientBoundConstraint(
            lower=[[-0.3, 0.2, -0.1], [-0.4]], upper=[[0.4, 1, 0.6], [0.4]]
        ),
    ]
    bounder = FarrowBounder(
        [3, 1], constraints, fractional_bits=bits, tap_offsets=[0, 1], gain=1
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
        [*constraints, bounder.to_constraint()],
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
        FarrowCoefficientBoundConstraint(-1, 1),
        symmetry="alternating",
        fractional_bits=2,
        base_delay=1.5,
    )
    bounder.solve()
    lower, upper = bounder.get_bounds()
    np.testing.assert_allclose(lower, [[-1, -1, -1], [-1, 0, -1]])
    np.testing.assert_allclose(upper, [[1, 1, 1], [1, 0, 1]])


def test_farrow_selected_branch_array_bounds() -> None:
    designer = FarrowDesigner(
        [1, 2, 3],
        FarrowLeastSquaresObjective([0], [0]),
        FarrowCoefficientBoundConstraint(
            lower=[[-0.1, 0, 0.1], 0.2], upper=[[0.3, 0.4, 0.5], 0.6], subfilters=[2, 0]
        ),
    )
    assert designer.problem.coefficients[0, 0].bounds == (0.2, 0.6)
    assert designer.problem.coefficients[1, 0].bounds == (None, None)
    assert designer.problem.coefficients[2, 2].bounds == (0.1, 0.5)


@pytest.mark.parametrize(("lower", "upper"), [([[0, 0]], [[1]]), ([[0]], [[-1], [1]])])
def test_invalid_farrow_bound_shapes(lower: list, upper: list) -> None:
    with pytest.raises(ValueError, match=r"bounds must|branch bounds"):
        FarrowBounder([1, 2], FarrowCoefficientBoundConstraint(lower, upper))


@pytest.mark.parametrize("padding", [-1, np.nan, np.inf])
def test_invalid_export_padding(padding: float) -> None:
    for bounder in (
        Bounder(0, CoefficientBoundConstraint(lower=-1, upper=1)),
        FarrowBounder([1], FarrowCoefficientBoundConstraint(-1, 1)),
    ):
        bounder.solve()
        with pytest.raises(ValueError, match="padding"):
            bounder.to_constraint(padding=padding)
