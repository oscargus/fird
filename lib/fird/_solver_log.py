"""Solver-independent progress routing and temporary native logging options."""

import io
import logging
import math
from collections import Counter
from collections.abc import Iterator, MutableMapping
from contextlib import contextmanager, redirect_stdout
from threading import RLock
from typing import TextIO, TypeAlias, cast

import pyomo.environ as pyo
from pyomo.contrib.solver.common.base import LegacySolverWrapper
from pyomo.core.base.var import VarData

from fird._solution import _solution_value

LogDestination: TypeAlias = bool | TextIO | logging.Logger


class _Progress:
    """
    Local messages sharing the solver output destination.

    Parameters
    ----------
    destination : :class:`bool`, :class:`~io.TextIOBase`, or :class:`~logging.Logger`
        False suppresses messages, True writes to stdout, and a stream or
        logger receives the progress messages directly.
    verbose : :class:`bool`
        Whether to include debug messages alongside informational progress.
    """

    def __init__(self, destination: LogDestination, verbose: bool) -> None:
        if not isinstance(verbose, bool):
            raise TypeError("verbose must be a bool")
        self.destination = destination
        self.verbose = verbose
        self.enabled = destination is not False
        self.tee: bool | TextIO = self.enabled

    def _emit(self, level: int, message: str, *args: object) -> None:
        if not self.enabled or (level == logging.DEBUG and not self.verbose):
            return
        if isinstance(self.destination, logging.Logger):
            self.destination.log(level, "[fird] " + message, *args)
        else:
            stream = None if self.destination is True else self.destination
            print(
                "[fird] " + (message % args if args else message),
                file=stream,
                flush=True,
            )

    def info(self, message: str, *args: object) -> None:
        self._emit(logging.INFO, message, *args)

    def debug(self, message: str, *args: object) -> None:
        self._emit(logging.DEBUG, message, *args)


def _record_bound_change(variable: VarData, before: tuple) -> None:
    """
    Remember construction reductions until solve has an output destination.

    Parameters
    ----------
    variable : pyomo.core.base.var.VarData
        Variable whose current bounds and fixed status are inspected.
    before : :class:`tuple`
        Lower bound, upper bound, and fixed status before the reduction.
    """
    after = (*variable.bounds, variable.fixed)
    if after == before:
        return
    model = variable.model()
    if not hasattr(model, "_fird_bound_changes"):
        model._fird_bound_changes = []
    model._fird_bound_changes.append((variable.name, before, after))


def _model_progress(model: pyo.ConcreteModel, progress: _Progress) -> None:
    if not progress.enabled:
        return
    variables = list(model.component_data_objects(pyo.Var, active=True))
    fixed = [var for var in variables if var.fixed]
    constraints = sum(
        1 for _ in model.component_data_objects(pyo.Constraint, active=True)
    )
    progress.info(
        "Model: %d variables, %d fixed, %d active constraints",
        len(variables),
        len(fixed),
        constraints,
    )
    blocks = list(model.block_data_objects(active=True))
    changes = [
        (
            name
            if block is model or name.startswith(block.name + ".")
            else f"{block.name}.{name}",
            before,
            after,
        )
        for block in blocks
        for name, before, after in getattr(block, "_fird_bound_changes", [])
    ]
    if changes:
        progress.info(
            "Coefficient bounds: %d intervals tightened, %d coefficients fixed",
            sum(before[:2] != after[:2] for _, before, after in changes),
            sum(not before[2] and after[2] for _, before, after in changes),
        )
        for name, before, after in changes:
            progress.debug("Bounds for %s: %s -> %s", name, before[:2], after[:2])
    binary_groups = Counter(
        (var.parent_component().local_name, int(_solution_value(var)))
        for var in fixed
        if var.is_binary()
    )
    for (name, value), count in sorted(binary_groups.items()):
        progress.info(
            "Simplification: %d binary variables in %s fixed to %d", count, name, value
        )
    widths = [
        width
        for block in blocks
        for width in getattr(block, "_spt_widths", {}).values()
    ]
    if widths:
        progress.info(
            "SPT: %d coefficients require no digit variables; %d digit positions modeled",
            sum(width == 0 for width in widths),
            sum(widths),
        )
    if progress.verbose:
        for var in fixed:
            progress.debug("Fixed %s = %s", var.name, _solution_value(var))


class _LoggerStream(io.TextIOBase):
    def __init__(self, logger: logging.Logger) -> None:
        self._logger = logger
        self._pending = ""
        self._lock = RLock()

    def writable(self) -> bool:
        return True

    def write(self, text: str) -> int:
        with self._lock:
            self._pending += text.replace("\r", "\n")
            while "\n" in self._pending:
                line, self._pending = self._pending.split("\n", 1)
                if line.strip():
                    self._logger.info("%s", line)
        return len(text)

    def flush(self) -> None:
        with self._lock:
            if self._pending.strip():
                self._logger.info("%s", self._pending)
            self._pending = ""


def _native_options(name: str, enabled: bool) -> dict[str, int | bool | None]:
    name = name.lower()
    if "highs" in name:
        return {"output_flag": enabled, "log_to_console": enabled}
    if "scip" in name:
        return {"display/verblevel": 4 if enabled else 0}
    if "gurobi" in name:
        return {"OutputFlag": int(enabled), "LogToConsole": int(enabled)}
    if "cplex" in name:
        return {
            "mip_display": 2 if enabled else 0,
            "simplex_display": int(enabled),
            "barrier_display": int(enabled),
        }
    # Pyomo's GLPK interface represents valueless command-line flags by None.
    return {
        "cbc": {"logLevel": int(enabled)},
        "glpk": {} if enabled else {"quiet": None},
    }.get(name, {})


def _solver_name(solver: object) -> str:
    name = getattr(solver, "name", None)
    if isinstance(name, str) and name:
        return name
    # Appsi factory wrappers expose the solver class through their MRO.
    for base in type(solver).__mro__:
        if _native_options(base.__name__, False):
            return base.__name__
    return type(solver).__name__


def _validate_time_limit(max_time: float | None) -> None:
    if max_time is not None and (not math.isfinite(max_time) or max_time <= 0):
        raise ValueError("max_time must be finite and positive")


def _time_limit_options(solver: object, max_time: float | None) -> dict[str, object]:
    _validate_time_limit(max_time)
    if max_time is None:
        return {}
    name = _solver_name(solver).lower()
    if "glpk" in name:
        if not float(max_time).is_integer():
            raise ValueError("GLPK requires max_time in whole seconds")
        return {"tmlim": int(max_time)}
    for family, option in (
        ("highs", "time_limit"),
        ("scip", "limits/time"),
        ("gurobi", "TimeLimit"),
        ("cplex", "timelimit"),
        ("cbc", "seconds"),
        ("ipopt", "max_cpu_time"),
    ):
        if family in name:
            return {option: max_time}
    raise ValueError(f"max_time is not supported for solver {name!r}")


@contextmanager
def _solver_logging(
    solver: object,
    log: LogDestination,
    verbose: bool = False,
    solver_options: dict[str, object] | None = None,
    max_time: float | None = None,
) -> Iterator[_Progress]:
    """
    Route progress while restoring caller-owned solver options and streams.

    Parameters
    ----------
    solver : :class:`object`
        Solver whose native logging options are temporarily configured.
    log : :class:`bool`, :class:`~io.TextIOBase`, or :class:`~logging.Logger`
        False suppresses progress, True writes to stdout, and a stream or
        logger receives redirected solver output and local messages.
    verbose : :class:`bool`, default: False
        Whether to include local debug messages.
    solver_options : :class:`dict`, optional
        Native settings to apply temporarily for the solve.
    max_time : :class:`float`, optional
        Positive time limit in seconds per solver invocation. Overrides the
        corresponding native solver option when supplied.
    """
    logger_stream = None
    if log is True or log is False:
        stream = None
        enabled = log
    elif isinstance(log, logging.Logger):
        logger_stream = _LoggerStream(log)
        stream = logger_stream
        enabled = True
    elif callable(getattr(log, "write", None)) and callable(
        getattr(log, "flush", None)
    ):
        stream = cast("TextIO", log)
        enabled = True
    else:
        raise TypeError("log must be a bool, writable text stream, or logging.Logger")

    progress = _Progress(log, verbose)
    options = getattr(solver, "options", None)
    name = _solver_name(solver)
    settings = {
        **(solver_options or {}),
        **_native_options(name, enabled),
        **_time_limit_options(solver, max_time),
    }
    missing = object()
    saved = {}
    config = getattr(solver, "config", None)
    saved_tee = missing
    if isinstance(config, MutableMapping) and "tee" in config:
        value = config["tee"]
        saved_tee = list(value) if isinstance(value, list) else value
    try:
        if isinstance(options, MutableMapping):
            for key, value in settings.items():
                # Pyomo ConfigDict.get() returns mutable ConfigValue objects;
                # indexing retrieves their values instead of saving aliases.
                saved[key] = options[key] if key in options else missing  # noqa: SIM401 -- ConfigDict.get() returns mutable wrappers.
                options[key] = value
            if name == "glpk" and enabled and "quiet" in options:
                if "quiet" not in saved:
                    saved["quiet"] = options["quiet"]
                del options["quiet"]
        if stream is not None and isinstance(solver, LegacySolverWrapper):
            progress.tee = stream
            yield progress
        elif stream is None:
            yield progress
        else:
            with redirect_stdout(stream):
                yield progress
    finally:
        try:
            if logger_stream is not None:
                logger_stream.flush()
        finally:
            options = getattr(solver, "options", None)
            if isinstance(options, MutableMapping):
                for key, value in saved.items():
                    if value is missing:
                        if key in options:
                            del options[key]
                    else:
                        options[key] = value
            if saved_tee is not missing:
                solver.config["tee"] = saved_tee
