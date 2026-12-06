"""Numerical scaling preserves physical results and restores model expressions."""

from contextlib import nullcontext

import numpy as np
import pyomo.environ as pyo
import pytest

from fird._solver_scaling import _solver_scaling
from fird.bound import Bound, BoundSolver, FarrowBound, FarrowBoundSolver
from fird.designer import FIRDesigner
from fird.farrow import (
    FarrowDesigner,
    FarrowLeastSquaresObjective,
    FarrowMinimaxObjective,
)
from fird.joint import FIRCoefficients, FIRView, JointFIRBoundSolver, JointFIRDesigner
from fird.objective import (
    LinearObjective,
    MinimaxObjective,
    ResponseLeastSquaresObjective,
    ResponseMinimaxObjective,
)


@pytest.mark.parametrize("fail", [False, True])
def test_scale_all_active_equations_and_restore(fail: bool) -> None:
    model = pyo.ConcreteModel()
    model.x = pyo.Var(bounds=(-2, 3), initialize=0.5)
    model.objective = pyo.Objective(expr=(model.x - 1) ** 2, sense=pyo.maximize)
    model.constraints = pyo.ConstraintList()
    model.constraints.add(model.x >= -1)
    model.constraints.add(model.x <= 2)
    model.constraints.add(model.x == 0.5)
    model.constraints.add(pyo.inequality(-1, model.x**2, 4))
    model.child = pyo.Block()
    model.child.link = pyo.Constraint(expr=model.x == 0)
    model.inactive = pyo.Constraint(expr=model.x <= -2)
    model.inactive.deactivate()
    constraints = list(model.component_data_objects(pyo.Constraint, active=True))
    expressions = [c.expr for c in constraints]
    endpoints = [(pyo.value(c.lower), pyo.value(c.upper)) for c in constraints]
    bodies = [pyo.value(c.body) for c in constraints]
    equalities = [c.equality for c in constraints]
    objective = model.objective.expr
    inactive = model.inactive.expr
    with pytest.raises(RuntimeError, match="solver failed") if fail else nullcontext():
        with _solver_scaling(model, 1e4, 100):
            assert pyo.value(model.objective) == pytest.approx(2500)
            assert model.objective.sense == pyo.maximize
            assert model.x.bounds == (-2, 3)
            assert model.inactive.expr is inactive
            assert [c.equality for c in constraints] == equalities
            for c, body, (lower, upper) in zip(
                constraints, bodies, endpoints, strict=True
            ):
                assert pyo.value(c.body) == pytest.approx(100 * body)
                assert pyo.value(c.lower) == (
                    None if lower is None else pytest.approx(100 * lower)
                )
                assert pyo.value(c.upper) == (
                    None if upper is None else pytest.approx(100 * upper)
                )
            if fail:
                raise RuntimeError("solver failed")
    assert model.objective.expr is objective
    assert all(c.expr is expr for c, expr in zip(constraints, expressions, strict=True))


def _designer(kind: str) -> FIRDesigner | FarrowDesigner | JointFIRDesigner:
    if kind.startswith("fir"):
        objective = ResponseLeastSquaresObjective([0], 1 + 1j)
        if kind == "fir_minimax":
            objective = ResponseMinimaxObjective([0], 1 + 1j)
        elif kind == "fir_sum":
            objective = 2 * objective + objective
        designer = FIRDesigner(0, objective)
        coefficient = designer.coefficient_components(0)[0]
    elif kind.startswith("farrow"):
        objective = (
            FarrowMinimaxObjective([0], [0], 1 + 1j)
            if kind == "farrow_minimax"
            else FarrowLeastSquaresObjective([0], [0], 1 + 1j)
        )
        designer = FarrowDesigner([1], objective)
        coefficient = designer.coefficient(0, 0)
    else:
        bank = FIRCoefficients(0)
        view = FIRView(bank)
        objective = view.objective(LinearObjective([0], [1], [1]))
        objective = (
            2 * objective + objective
            if kind == "joint_sum"
            else MinimaxObjective([objective, 2 * objective])
        )
        designer = JointFIRDesigner({"filter": view}, objective)
        coefficient = designer.problem._joint_contexts[bank]._coefficients[0]
    designer.problem.constraints.add(pyo.inequality(-0.5, coefficient, 0.25))
    return designer


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("fir", 1.5625),
        ("fir_minimax", 1.25),
        ("fir_sum", 4.6875),
        ("farrow", 1.5625),
        ("farrow_minimax", 1.25),
        ("joint_sum", 2.25),
        ("joint_minimax", 1.5),
    ],
)
def test_scaled_solves_report_original_units(kind: str, expected: float) -> None:
    designer = _designer(kind)
    # Reuse a solver and model to catch accumulated scaling or stale solver state.
    solver = pyo.SolverFactory(
        "scip_direct" if kind in ("farrow_minimax", "fir_minimax") else "highs"
    )
    objective = designer.problem.objective.expr
    constraints = list(
        designer.problem.component_data_objects(pyo.Constraint, active=True)
    )
    expressions = [c.expr for c in constraints]
    for scale in [1e4, 1, 100]:
        pyo.assert_optimal_termination(
            designer.solve(solver, objective_scale=scale, constraint_scale=100)
        )
        assert designer.objective_value == pytest.approx(expected, abs=2e-5)
        assert designer.problem.objective.expr is objective
        assert all(
            c.expr is expr for c, expr in zip(constraints, expressions, strict=True)
        )


@pytest.mark.parametrize("kind", ["fir", "farrow", "joint"])
@pytest.mark.parametrize("fractional_bits", [None, 2])
def test_scaled_bound_solves_preserve_endpoint_units(
    kind: str, fractional_bits: int | None
) -> None:
    if kind == "fir":
        solver = BoundSolver(
            0, bounds=Bound(lower=-0.5, upper=0.25), fractional_bits=fractional_bits
        )
    elif kind == "farrow":
        solver = FarrowBoundSolver(
            [1],
            bounds=FarrowBound(lower=-0.5, upper=0.25),
            fractional_bits=fractional_bits,
        )
    else:
        bank = FIRCoefficients(
            0, bounds=Bound(lower=-0.5, upper=0.25), fractional_bits=fractional_bits
        )
        solver = JointFIRBoundSolver({"filter": FIRView(bank)})
    solver.solve(objective_scale=1000, constraint_scale=100)
    lower, upper = solver._bounds()
    np.testing.assert_allclose(lower, [-0.5], atol=1e-7)
    np.testing.assert_allclose(upper, [0.25], atol=1e-7)


@pytest.mark.parametrize("keyword", ["objective_scale", "constraint_scale"])
@pytest.mark.parametrize("value", [0, -1, np.inf, np.nan, True, "100", 1j])
def test_invalid_scale_restores_model(keyword: str, value: object) -> None:
    designer = _designer("fir")
    objective = designer.problem.objective.expr
    constraint = designer.problem.constraints[1].expr
    with pytest.raises(ValueError, match=keyword):
        designer.solve(**{keyword: value})
    assert designer.problem.objective.expr is objective
    assert designer.problem.constraints[1].expr is constraint
