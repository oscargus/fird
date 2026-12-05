from unittest.mock import Mock

import numpy as np
import pyomo.environ as pyo
import pytest
from pyomo.opt import check_available_solvers

from fird.constraint import CoefficientBoundConstraint, MaxNonzeroCoefficientsConstraint
from fird.designer import FIRDesigner
from fird.objective import LinearObjective, QuadraticObjective


@pytest.mark.parametrize("explicit_none", [False, True])
@pytest.mark.parametrize(
    ("quadratic", "fractional_bits", "sparse", "expected"),
    [
        (False, None, False, "highs"),
        (False, 2, False, "highs"),
        (False, None, True, "highs"),
        (True, None, False, "highs"),
        (True, 2, False, "scip_direct"),
        (True, None, True, "scip_direct"),
    ],
)
def test_automatic_solver_selection(
    monkeypatch: pytest.MonkeyPatch,
    explicit_none: bool,
    quadratic: bool,
    fractional_bits: int | None,
    sparse: bool,
    expected: str,
) -> None:
    objective = (
        QuadraticObjective([0, 1], [1]) if quadratic else LinearObjective([0], [1], [1])
    )
    designer = FIRDesigner(
        2,
        objective,
        MaxNonzeroCoefficientsConstraint(1) if sparse else None,
        fractional_bits=fractional_bits,
    )
    solver = Mock()
    solver.available.return_value = True
    factory = Mock(return_value=solver)
    monkeypatch.setattr(pyo, "SolverFactory", factory)
    results = designer.solve(None) if explicit_none else designer.solve()
    factory.assert_called_once_with(expected)
    solver.solve.assert_called_once_with(designer._problem)
    assert results is solver.solve.return_value


@pytest.mark.parametrize(
    "solver_name", [None, "scip_direct", "scip_persistent", "scip"]
)
def test_missing_scip_suggests_installation(
    monkeypatch: pytest.MonkeyPatch, solver_name: str | None
) -> None:
    designer = FIRDesigner(0, QuadraticObjective([0, 1], [0.3]), fractional_bits=2)
    solver = Mock()
    solver.available.return_value = False
    monkeypatch.setattr(pyo, "SolverFactory", Mock(return_value=solver))
    with pytest.raises(RuntimeError, match=r'pip install "fird\[scip\]"'):
        designer.solve(solver_name)
    solver.available.assert_called_once_with(exception_flag=False)
    solver.solve.assert_not_called()


@pytest.mark.parametrize("solver_name", ["highs", "gurobi", "cplex"])
def test_explicit_miqp_solver_is_preserved(
    monkeypatch: pytest.MonkeyPatch, solver_name: str
) -> None:
    designer = FIRDesigner(0, QuadraticObjective([0, 1], [0.3]), fractional_bits=2)
    solver = Mock()
    factory = Mock(return_value=solver)
    monkeypatch.setattr(pyo, "SolverFactory", factory)
    assert designer.solve(solver_name) is solver.solve.return_value
    factory.assert_called_once_with(solver_name)


def test_configured_miqp_solver_is_preserved(monkeypatch: pytest.MonkeyPatch) -> None:
    designer = FIRDesigner(0, QuadraticObjective([0, 1], [0.3]), fractional_bits=2)
    solver = Mock()
    factory = Mock()
    monkeypatch.setattr(pyo, "SolverFactory", factory)
    assert designer.solve(solver) is solver.solve.return_value
    factory.assert_not_called()


def test_fixed_integer_variables_do_not_require_miqp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    designer = FIRDesigner(0, QuadraticObjective([0, 1], [0.3]), fractional_bits=2)
    designer._coefficients[0].fix(1)
    factory = Mock()
    monkeypatch.setattr(pyo, "SolverFactory", factory)
    designer.solve()
    factory.assert_called_once_with("highs")


@pytest.mark.parametrize("kind", ["integer", "binary"])
def test_miqp_solver_integration(kind: str) -> None:
    # Keep ordinary test installs usable without commercial or optional solvers.
    candidates = ("scip_direct", "scip", "gurobi", "cplex")
    available = check_available_solvers(
        *(name for name in candidates if name in pyo.SolverFactory)
    )
    if not available:
        pytest.skip("No MIQP solver available; install fird[scip] to run this test")
    solver = None if available[0] == "scip_direct" else available[0]
    if kind == "integer":
        designer = FIRDesigner(
            0,
            QuadraticObjective([0, 1], [0.3]),
            CoefficientBoundConstraint(lower=-1, upper=1),
            fractional_bits=2,
        )
        assert pyo.check_optimal_termination(designer.solve(solver))
        np.testing.assert_allclose(designer.get_impulse_response(), [0.25], atol=1e-6)
        assert designer.objective_value == pytest.approx(0.0025, abs=1e-7)
        assert pyo.value(designer._coefficients[0]) == pytest.approx(1, abs=1e-6)
    else:
        designer = FIRDesigner(
            2,
            QuadraticObjective([0, 1], [1]),
            [
                CoefficientBoundConstraint(lower=-2, upper=2),
                MaxNonzeroCoefficientsConstraint(1),
            ],
        )
        assert pyo.check_optimal_termination(designer.solve(solver))
        np.testing.assert_allclose(
            designer.get_impulse_response(), [0, 1, 0], atol=1e-5
        )
        assert designer.objective_value == pytest.approx(0, abs=1e-7)
        assert (
            sum(pyo.value(var) for var in designer._Linf_coefficients.values())
            <= 1 + 1e-7
        )
