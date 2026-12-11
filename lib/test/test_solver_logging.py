"""Progress routing and restoration across designers and installed solvers."""

import io
import logging
from threading import Thread
from unittest.mock import Mock

import pyomo.environ as pyo
import pytest

from fird.bound import Bound, BoundSolver, FarrowBound, FarrowBoundSolver
from fird.designer import FIRDesigner
from fird.farrow import (
    FarrowCoefficientObjective,
    FarrowDesigner,
    FarrowLeastSquaresObjective,
)
from fird.objective import (
    LinearObjective,
    MaxNonzeroCoefficientsObjective,
    SPTTermObjective,
)


def _designer(kind: str) -> object:
    if kind == "fir":
        return FIRDesigner(0, LinearObjective([0], [1], [1]))
    if kind == "farrow":
        return FarrowDesigner([1], FarrowLeastSquaresObjective([0], [0]))
    if kind == "fir_bounds":
        return BoundSolver(0, bounds=Bound(lower=0, upper=1))
    return FarrowBoundSolver([1], bounds=FarrowBound(lower=0, upper=1))


@pytest.mark.parametrize("name", ["highs", "scip_direct"])
@pytest.mark.parametrize("kind", ["fir", "farrow", "fir_bounds", "farrow_bounds"])
@pytest.mark.parametrize("destination", ["stdout", "stream", "logger"])
def test_native_output_is_routed_and_options_restored(
    name: str,
    kind: str,
    destination: str,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    solver = pyo.SolverFactory(name)
    if not solver.available(exception_flag=False):
        pytest.skip(f"{name} unavailable")
    # A caller's quiet native options must be overridden when log is enabled.
    solver.options["output_flag" if name == "highs" else "display/verblevel"] = 0
    original_options = dict(solver.options)
    original_tee = list(solver.config.tee)
    stream = io.StringIO()
    logger = logging.getLogger("fird.test.solver")
    caplog.set_level(logging.INFO, logger=logger.name)
    target = {"stdout": True, "stream": stream, "logger": logger}[destination]
    designer = _designer(kind)
    results = designer.solve(solver, log=target)
    assert (
        all(pyo.check_optimal_termination(r) for r in results)
        if isinstance(results, list)
        else pyo.check_optimal_termination(results)
    )
    captured = capsys.readouterr()
    text = (
        captured.out
        if destination == "stdout"
        else stream.getvalue()
        if destination == "stream"
        else caplog.text
    )
    assert ("HiGHS" if name == "highs" else "SCIP") in text
    if destination != "stdout":
        assert captured.out == ""
    assert not stream.closed
    assert dict(solver.options) == original_options
    assert list(solver.config.tee) == original_tee
    if kind.endswith("bounds"):
        assert "[fird] minimum" in text
        assert "[fird] maximum" in text


@pytest.mark.parametrize("name", ["highs", "scip_direct"])
@pytest.mark.parametrize("kind", ["fir", "farrow", "fir_bounds", "farrow_bounds"])
def test_quiet_overrides_native_output_and_configured_streams(
    name: str, kind: str, capsys: pytest.CaptureFixture[str]
) -> None:
    solver = pyo.SolverFactory(name)
    if not solver.available(exception_flag=False):
        pytest.skip(f"{name} unavailable")
    solver.options["output_flag" if name == "highs" else "display/verblevel"] = (
        1 if name == "highs" else 4
    )
    configured_stream = io.StringIO()
    solver.config.tee = configured_stream
    original_options = dict(solver.options)
    _designer(kind).solve(solver)
    assert capsys.readouterr().out == ""
    assert configured_stream.getvalue() == ""
    assert dict(solver.options) == original_options
    assert list(solver.config.tee) == [configured_stream]


@pytest.mark.parametrize("kind", ["fir", "farrow", "fir_bounds", "farrow_bounds"])
def test_options_and_streams_restored_after_failure(kind: str) -> None:
    solver = Mock()
    solver.name = "highs"
    solver.options = {"output_flag": False, "time_limit": 12}
    original_stream = io.StringIO()
    solver.config = {"tee": [original_stream]}
    stream = io.StringIO()

    def fail(*args: object, **kwargs: object) -> None:
        assert kwargs["tee"] is True
        assert solver.options["output_flag"] is True
        assert solver.options["log_to_console"] is True
        assert solver.options["time_limit"] == 3
        solver.config["tee"] = [stream]
        print("solver failed")
        raise ValueError("failure during solve")

    solver.solve.side_effect = fail
    with pytest.raises((ValueError, RuntimeError), match="failure during solve"):
        _designer(kind).solve(
            solver, solver_options={"time_limit": 9}, max_time=3, log=stream
        )
    assert "solver failed" in stream.getvalue()
    assert solver.options == {"output_flag": False, "time_limit": 12}
    assert solver.config["tee"] == [original_stream]
    assert not stream.closed


def test_partial_logger_line_flushed_after_failure(
    caplog: pytest.LogCaptureFixture,
) -> None:
    solver = Mock()
    solver.name = "custom_solver"
    solver.options = {}
    logger = logging.getLogger("fird.test.partial")
    caplog.set_level(logging.INFO, logger=logger.name)

    def fail(*args: object, **kwargs: object) -> None:
        print("unfinished output", end="")
        raise ValueError("failure")

    solver.solve.side_effect = fail
    with pytest.raises(ValueError, match="failure"):
        _designer("fir").solve(solver, log=logger)
    assert "unfinished output" in caplog.text


@pytest.mark.parametrize("name", ["highs", "scip_direct"])
def test_real_solver_config_restored_if_wrapper_raises(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    solver = pyo.SolverFactory(name)
    original_options = dict(solver.options)
    stream = io.StringIO()
    solver.config.tee = stream

    def fail(*args: object, **kwargs: object) -> None:
        raise RuntimeError("wrapper failed")

    monkeypatch.setattr(
        solver, "_solve" if name == "highs" else "_create_solver_model", fail
    )
    with pytest.raises(RuntimeError, match="wrapper failed"):
        _designer("fir").solve(solver, log=True)
    assert dict(solver.options) == original_options
    assert list(solver.config.tee) == [stream]


@pytest.mark.parametrize("kind", ["fir", "farrow", "fir_bounds", "farrow_bounds"])
@pytest.mark.parametrize("destination", [None, 1, "solver.log", object()])
def test_invalid_logging_destination(kind: str, destination: object) -> None:
    with pytest.raises(TypeError, match="log must be"):
        _designer(kind).solve(Mock(), log=destination)


@pytest.mark.parametrize("name", ["highs", "scip_direct"])
def test_named_solver_accepts_logging_destination(name: str) -> None:
    stream = io.StringIO()
    result = _designer("fir").solve(name, log=stream)
    assert pyo.check_optimal_termination(result)
    assert stream.getvalue()


def test_stream_capable_solver_does_not_redirect_worker_stdout(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    solver = pyo.SolverFactory("highs")
    stream = io.StringIO()
    solve = solver.solve

    def run(*args: object, **kwargs: object) -> object:
        worker = Thread(target=print, args=("unrelated output",))
        worker.start()
        worker.join()
        return solve(*args, **kwargs)

    monkeypatch.setattr(solver, "solve", run)
    _designer("fir").solve(solver, log=stream)
    assert "HiGHS" in stream.getvalue()
    assert "unrelated output" not in stream.getvalue()
    assert "unrelated output" in capsys.readouterr().out


def _bounded_designer() -> FIRDesigner:
    return FIRDesigner(
        2,
        MaxNonzeroCoefficientsObjective(),
        bounds=Bound(lower=[0, 0.25], upper=[0, 0.5]),
        fractional_bits=2,
    )


@pytest.mark.parametrize("verbose", [False, True])
def test_local_simplification_details_are_verbose(verbose: bool) -> None:
    stream = io.StringIO()
    _bounded_designer().solve(log=stream, verbose=verbose)
    text = stream.getvalue()
    assert "Coefficient bounds: 2 intervals tightened, 1 coefficients fixed" in text
    assert "FilterTapNZ fixed to 0" in text
    assert "FilterTapNZ fixed to 1" in text
    assert ("Fixed FilterTapNZ[1] = 1" in text) is verbose
    assert ("Bounds for FilterTap[1]" in text) is verbose


@pytest.mark.parametrize("verbose", [False, True])
def test_local_logger_levels(verbose: bool, caplog: pytest.LogCaptureFixture) -> None:
    logger = logging.getLogger("fird.test.local")
    caplog.set_level(logging.DEBUG, logger=logger.name)
    _bounded_designer().solve(log=logger, verbose=verbose)
    summaries = [r for r in caplog.records if "Coefficient bounds:" in r.message]
    details = [r for r in caplog.records if "Fixed FilterTapNZ" in r.message]
    assert summaries
    assert all(r.levelno == logging.INFO for r in summaries)
    assert bool(details) is verbose
    assert all(r.levelno == logging.DEBUG for r in details)


@pytest.mark.parametrize("kind", ["fir", "farrow", "fir_bounds", "farrow_bounds"])
def test_verbose_does_not_enable_quiet_logging(
    kind: str, capsys: pytest.CaptureFixture
) -> None:
    _designer(kind).solve(verbose=True)
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("kind", ["fir", "farrow", "fir_bounds", "farrow_bounds"])
def test_verbose_must_be_boolean(kind: str) -> None:
    with pytest.raises(TypeError, match="verbose must be a bool"):
        _designer(kind).solve(verbose=1)


@pytest.mark.parametrize("kind", ["fir_bounds", "farrow_bounds"])
def test_bound_endpoint_results_are_logged(kind: str) -> None:
    stream = io.StringIO()
    _designer(kind).solve(log=stream)
    assert "Computing 2 coefficient endpoints" in stream.getvalue()
    assert " = 0" in stream.getvalue()
    assert " = 1" in stream.getvalue()


def test_farrow_bound_simplifications_are_logged() -> None:
    designer = FarrowDesigner(
        [2],
        FarrowCoefficientObjective("nonzero"),
        bounds=FarrowBound(lower=[[0, 0.25]], upper=[[0, 0.5]]),
        fractional_bits=2,
    )
    stream = io.StringIO()
    designer.solve(log=stream, verbose=True)
    assert (
        "Coefficient bounds: 2 intervals tightened, 1 coefficients fixed"
        in stream.getvalue()
    )
    assert "Fixed nonzero_coefficients[0,1] = 1" in stream.getvalue()


def test_spt_model_reduction_is_logged() -> None:
    designer = FIRDesigner(
        2,
        SPTTermObjective(),
        bounds=Bound(lower=[0, 0.25], upper=[0, 0.5]),
        fractional_bits=2,
    )
    stream = io.StringIO()
    designer.solve(log=stream)
    assert (
        "SPT: 1 coefficients require no digit variables; 3 digit positions modeled"
        in stream.getvalue()
    )


def test_appsi_logging_routing_and_restoration(capsys: pytest.CaptureFixture) -> None:
    solver = pyo.SolverFactory("appsi_highs")
    solver.options["output_flag"] = True
    solver.config.stream_solver = True
    original_config = solver.config.value()
    original_options = dict(solver.options)
    stream = io.StringIO()
    designer = _designer("fir")
    designer.solve(solver, log=stream)
    assert "HiGHS" in stream.getvalue()
    assert "Solving FIR model with Highs" in stream.getvalue()
    assert capsys.readouterr().out == ""
    assert solver.config.value() == original_config
    assert dict(solver.options) == original_options
    designer.solve(solver)
    assert capsys.readouterr().out == ""
    assert solver.config.value() == original_config
    assert dict(solver.options) == original_options


@pytest.mark.parametrize(
    ("name", "message"),
    [("glpk", "whole seconds"), ("custom", "not supported for solver")],
)
def test_time_limit_rejected_before_solver_call(name: str, message: str) -> None:
    solver = Mock()
    solver.name = name
    solver.options = {}
    with pytest.raises(ValueError, match=message):
        _designer("fir").solve(solver, max_time=0.25)
    solver.solve.assert_not_called()
