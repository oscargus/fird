"""Invoke a solver on a prepared FIR or Farrow model."""

import pyomo.environ as pyo
from pyomo.opt import OptSolver, SolverResults

from fird._solver_log import (
    LogDestination,
    _model_progress,
    _solver_logging,
    _solver_name,
)
from fird._solver_scaling import _solver_scaling
from fird._solver_select import _default_solver
from fird._solver_start import _start_solver
from fird._spt import _seed_spt


def _checked_result(
    result: SolverResults, assert_optimal: bool, *, require_optimal: bool = False
) -> SolverResults:
    # Bounds and multirate fits need an optimum even when the caller
    # does not request Pyomo's detailed termination diagnostic.
    if assert_optimal:
        pyo.assert_optimal_termination(result)
    elif require_optimal and not pyo.check_optimal_termination(result):
        raise RuntimeError(str(result.solver.termination_condition))
    return result


def _solve_model(
    model: pyo.ConcreteModel,
    solver: str | OptSolver | None,
    *,
    label: str,
    assert_optimal: bool,
    start_ids: set[int] | None,
    solver_options: dict[str, object] | None,
    max_time: float | None,
    log: LogDestination,
    verbose: bool,
    objective_scale: float,
    constraint_scale: float,
) -> SolverResults:
    if solver is None:
        solver = _default_solver(model)
    if isinstance(solver, str):
        solver = pyo.SolverFactory(solver)
    solve_options = {}
    if start_ids is not None:
        _seed_spt(model, start_ids)
        solver, solve_options = _start_solver(solver, start_ids)
    with _solver_logging(solver, log, verbose, solver_options, max_time) as progress:
        _model_progress(model, progress)
        progress.info("Solving %s model with %s", label, _solver_name(solver))
        with _solver_scaling(model, objective_scale, constraint_scale):
            result = solver.solve(model, tee=progress.tee, **solve_options)
        progress.info(
            "%s solve finished: %s", label, result.solver.termination_condition
        )
        return _checked_result(result, assert_optimal)
