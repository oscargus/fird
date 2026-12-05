import importlib.util
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pyomo.environ as pyo
import pytest
from pyomo.opt import SolverResults, SolverStatus, TerminationCondition

from fird.designer import FarrowDesigner, FIRDesigner


@pytest.fixture(scope="module")
def runner() -> Iterator[ModuleType]:
    pytest.importorskip("matplotlib")
    path = Path(__file__).parents[2] / "benchmarks" / "run_benchmarks.py"
    spec = importlib.util.spec_from_file_location("fird_benchmarks", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    yield module
    sys.modules.pop(spec.name)


def test_benchmark_models_match_problem_classes(runner: ModuleType) -> None:
    assert {case.problem_class for case in runner.CASES} == {
        "LP",
        "MILP",
        "QP",
        "MIQP",
        "QCQP",
        "MIQCP",
    }
    for case in runner.CASES:
        designer = case.build()
        model = (
            designer.problem
            if isinstance(designer, FarrowDesigner)
            else designer._problem
        )
        integers = any(v.is_integer() for v in model.component_data_objects(pyo.Var))
        quadratic_constraints = any(
            c.body.polynomial_degree() == 2
            for c in model.component_data_objects(pyo.Constraint)
        )
        quadratic_objective = model.objective.expr.polynomial_degree() == 2
        assert integers == (case.problem_class in {"MILP", "MIQP", "MIQCP"})
        assert quadratic_constraints == (case.problem_class in {"QCQP", "MIQCP"})
        assert quadratic_objective == (case.problem_class in {"QP", "MIQP"})


def test_unsupported_solver_never_builds_model(runner: ModuleType) -> None:
    build = Mock(side_effect=AssertionError("must not construct unsupported model"))
    case = runner.BenchmarkCase("miqp", "MIQP", "MIQP", build)
    result = runner.benchmark(case, "highs", 3, 5)
    assert result["status"] == "unsupported"
    assert result["median_seconds"] is None
    build.assert_not_called()


def _result(termination: TerminationCondition) -> SolverResults:
    result = SolverResults()
    result.solver.status = SolverStatus.ok
    result.solver.termination_condition = termination
    return result


def test_fresh_instances_and_median(
    runner: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    designers = [
        Mock(spec=FIRDesigner, objective_value=0.1, _problem=Mock()) for _ in range(3)
    ]
    build = Mock(side_effect=designers)
    factory = Mock(
        side_effect=[
            Mock(solve=Mock(return_value=_result(TerminationCondition.optimal)))
            for _ in range(3)
        ]
    )
    monkeypatch.setattr(runner, "configured_solver", factory)
    ticks = iter([0, 0.1, 0.25, 1, 1.1, 1.5, 2, 2.1, 2.75])
    monkeypatch.setattr(runner.time, "perf_counter", lambda: next(ticks))
    case = runner.BenchmarkCase("qp", "QP", "QP", build)
    result = runner.benchmark(case, "highs", 3, 5)
    assert result["status"] == "optimal"
    assert result["seconds"] == [0.25, 0.5, 0.75]
    assert result["median_seconds"] == 0.5
    assert result["objectives"] == [0.1] * 3
    assert build.call_count == factory.call_count == 3
    for designer in designers:
        designer._problem.solutions.load_from.assert_called_once()


def test_unfinished_solve_is_not_successful_timing(
    runner: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    designer = Mock(spec=FIRDesigner, _problem=Mock())
    solver = Mock()
    solver.solve.side_effect = [
        _result(TerminationCondition.optimal),
        _result(TerminationCondition.maxTimeLimit),
    ]
    designer.objective_value = 0.1
    monkeypatch.setattr(runner, "configured_solver", Mock(return_value=solver))
    case = runner.BenchmarkCase("miqp", "MIQP", "MIQP", Mock(return_value=designer))
    result = runner.benchmark(case, "scip_direct", 3, 5)
    assert result["status"] == "maxTimeLimit"
    assert result["median_seconds"] is None
    assert len(result["seconds"]) == 1
    assert result["unfinished_seconds"] >= 0
    assert solver.solve.call_count == 2
    designer._problem.solutions.load_from.assert_called_once()
    assert solver.solve.call_args.kwargs == {"load_solutions": False}


def test_solver_failure_is_recorded(
    runner: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    solver = Mock()
    solver.solve.side_effect = RuntimeError("solver failed")
    monkeypatch.setattr(runner, "configured_solver", Mock(return_value=solver))
    designer = Mock(spec=FIRDesigner, _problem=Mock())
    case = runner.BenchmarkCase("qp", "QP", "QP", Mock(return_value=designer))
    result = runner.benchmark(case, "highs", 1, 5)
    assert result["status"] == "error"
    assert result["median_seconds"] is None
    assert "solver failed" in result["message"]
    designer._problem.solutions.load_from.assert_not_called()


@pytest.mark.parametrize(
    "name", ["highs", "cbc", "glpk", "scip_direct", "scip", "gurobi", "cplex"]
)
def test_solver_time_limits(
    runner: ModuleType, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    solver = Mock(options={})
    factory = Mock(return_value=solver)
    monkeypatch.setattr(runner.pyo, "SolverFactory", factory)
    assert runner.configured_solver(name, 2.5) is solver
    factory.assert_called_once_with(name)
    key = {
        "highs": "time_limit",
        "cbc": "seconds",
        "glpk": "tmlim",
        "gurobi": "TimeLimit",
        "cplex": "timelimit",
    }.get(name, "limits/time")
    assert solver.options[key] == (3 if name == "glpk" else 2.5)
