"""Compare solver wall times for FIR and Farrow optimization problems."""

import argparse
import json
import math
import platform
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pyomo.environ as pyo
from pyomo.opt import OptSolver, check_available_solvers

from fird.constraint import CoefficientBoundConstraint, MaxNonzeroCoefficientsConstraint
from fird.designer import FarrowDesigner, FIRDesigner
from fird.farrow import (
    FarrowCoefficientBoundConstraint,
    FarrowDCConstraint,
    FarrowMinimaxObjective,
)
from fird.objective import PiecewiseLinearObjective, QuadraticObjective

# Supported problem classes for the interfaces exercised here. In particular,
# HiGHS QP support does not extend to MIQP or quadratic constraints.
CAPABILITIES = {
    "highs": {"LP", "MILP", "QP"},
    "cbc": {"LP", "MILP"},
    "glpk": {"LP", "MILP"},
    "scip_direct": {"LP", "MILP", "QP", "MIQP", "QCQP", "MIQCP"},
    "scip": {"LP", "MILP", "QP", "MIQP", "QCQP", "MIQCP"},
    "gurobi": {"LP", "MILP", "QP", "MIQP", "QCQP", "MIQCP"},
    "cplex": {"LP", "MILP", "QP", "MIQP", "QCQP", "MIQCP"},
}


@dataclass(frozen=True)
class BenchmarkCase:
    """One reproducible model factory and its solver requirements."""

    key: str
    title: str
    problem_class: str
    build: Callable[[], FIRDesigner | FarrowDesigner]


def _linear_fir(*, fixed: bool = False, sparse: bool = False) -> FIRDesigner:
    return FIRDesigner(
        31,
        PiecewiseLinearObjective([0, 0.2, 0.3, 1], [1, 1, 0, 0]),
        MaxNonzeroCoefficientsConstraint(10) if sparse else None,
        fractional_bits=10 if fixed else None,
    )


def _quadratic_fir(*, fixed: bool = False) -> FIRDesigner:
    # Identical specification and length for the QP/MIQP comparison.
    # Finite bounds also make integer branching well behaved.
    return FIRDesigner(
        15,
        QuadraticObjective([0, 0.2, 0.3, 1], [1, 0]),
        CoefficientBoundConstraint(lower=-1, upper=1),
        fractional_bits=8 if fixed else None,
    )


def _farrow(*, fixed: bool = False) -> FarrowDesigner:
    return FarrowDesigner(
        [5, 3, 3],
        FarrowMinimaxObjective(np.linspace(0, 0.6, 13), np.linspace(-0.5, 0.5, 5)),
        [FarrowCoefficientBoundConstraint(-2, 2), FarrowDCConstraint()],
        tap_offsets=[0, 1, 1],
        symmetry="alternating",
        fractional_bits=6 if fixed else None,
    )


CASES = (
    BenchmarkCase("fir-lp", "32-tap lowpass (LP)", "LP", _linear_fir),
    BenchmarkCase(
        "fir-milp",
        "32-tap lowpass, 10 fractional bits (MILP)",
        "MILP",
        lambda: _linear_fir(fixed=True),
    ),
    BenchmarkCase(
        "fir-sparse",
        "32-tap lowpass, at most 10 nonzero taps (MILP)",
        "MILP",
        lambda: _linear_fir(sparse=True),
    ),
    BenchmarkCase("fir-qp", "16-tap least-squares lowpass (QP)", "QP", _quadratic_fir),
    BenchmarkCase(
        "fir-miqp",
        "16-tap least-squares lowpass, 8 fractional bits (MIQP)",
        "MIQP",
        lambda: _quadratic_fir(fixed=True),
    ),
    BenchmarkCase(
        "farrow-continuous",
        "Farrow [5, 3, 3], continuous coefficients (QCQP)",
        "QCQP",
        _farrow,
    ),
    BenchmarkCase(
        "farrow-fixed",
        "Farrow [5, 3, 3], 6 fractional bits (MIQCP)",
        "MIQCP",
        lambda: _farrow(fixed=True),
    ),
)


def configured_solver(name: str, time_limit: float) -> OptSolver:
    """Create a fresh solver with a per-solve time limit and quiet output."""
    solver = pyo.SolverFactory(name)
    limit_names = {
        "highs": "time_limit",
        "cbc": "seconds",
        "glpk": "tmlim",
        "gurobi": "TimeLimit",
        "cplex": "timelimit",
    }
    if name.startswith("scip"):
        solver.options["limits/time"] = time_limit
        # Also avoids Pyomo's native output-capture deadlock on Windows.
        solver.options["display/verblevel"] = 0
    else:
        solver.options[limit_names[name]] = (
            math.ceil(time_limit) if name == "glpk" else time_limit
        )
    return solver


def benchmark(
    case: BenchmarkCase, solver_name: str, repeats: int, time_limit: float
) -> dict:
    """Measure fresh solves, retaining only runs with optimal termination."""
    if case.problem_class not in CAPABILITIES[solver_name]:
        return {"status": "unsupported", "seconds": [], "median_seconds": None}
    timings = []
    objectives = []
    elapsed = None
    try:
        for _ in range(repeats):
            elapsed = None
            # Construction is outside the timer. Fresh instances prevent
            # reusing incumbents or state from a previous repetition.
            designer = case.build()
            model = (
                designer.problem
                if isinstance(designer, FarrowDesigner)
                else designer._problem
            )
            solver = configured_solver(solver_name, time_limit)
            start = time.perf_counter()
            result = solver.solve(model, load_solutions=False)
            elapsed = time.perf_counter() - start
            if not pyo.check_optimal_termination(result):
                return {
                    "status": str(result.solver.termination_condition),
                    "seconds": timings,
                    "median_seconds": None,
                    "unfinished_seconds": elapsed,
                    "objectives": objectives,
                }
            model.solutions.load_from(result)
            elapsed = time.perf_counter() - start
            objectives.append(designer.objective_value)
            timings.append(elapsed)
    except Exception as exc:
        return {
            "status": "error",
            "message": f"{type(exc).__name__}: {exc}",
            "seconds": timings,
            "median_seconds": None,
            "unfinished_seconds": elapsed,
            "objectives": objectives,
        }
    return {
        "status": "optimal",
        "seconds": timings,
        "median_seconds": statistics.median(timings),
        "objectives": objectives,
    }


def plot_results(results: list[dict], solver_names: Sequence[str], path: Path) -> None:
    """Plot median optimal solve times, labeling unavailable comparisons."""
    fig, axes = plt.subplots(
        math.ceil(len(results) / 2),
        2,
        squeeze=False,
        layout="constrained",
        figsize=(13, 3.8 * math.ceil(len(results) / 2)),
    )
    for ax, case in zip(axes.flat, results, strict=False):
        for index, name in enumerate(solver_names):
            entry = case["solvers"][name]
            if entry["status"] == "optimal":
                ax.bar(index, entry["median_seconds"], color="C0")
            else:
                ax.text(
                    index,
                    0.03,
                    entry["status"],
                    ha="center",
                    va="bottom",
                    rotation=90,
                    transform=ax.get_xaxis_transform(),
                    fontsize=8,
                )
        ax.set_xticks(range(len(solver_names)), solver_names, rotation=35, ha="right")
        ax.set(title=case["title"], ylabel="Median solve time, s", xlabel="Solver")
        ax.set_xlim(-0.6, len(solver_names) - 0.4)
        ax.set_ylim(bottom=0)
    for ax in list(axes.flat)[len(results) :]:
        ax.set_visible(False)
    fig.savefig(path)
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> None:
    """Run selected cases and write a plot and a machine-readable report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--solvers", nargs="+", choices=list(CAPABILITIES), default=list(CAPABILITIES)
    )
    parser.add_argument("--cases", nargs="+", choices=[case.key for case in CASES])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--time-limit",
        type=float,
        default=30,
        help="Solver time limit per repetition in seconds (default: 30)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("benchmark_solvers"),
        help="Output path stem for .png and .json reports",
    )
    args = parser.parse_args(argv)
    if args.repeats < 1 or not math.isfinite(args.time_limit) or args.time_limit <= 0:
        parser.error("repeats and time-limit must be positive")
    solvers = check_available_solvers(*dict.fromkeys(args.solvers))
    if not solvers:
        parser.error("none of the requested solvers is available")
    cases = [case for case in CASES if args.cases is None or case.key in args.cases]
    results = []
    for case in cases:
        entries = {}
        for name in solvers:
            entry = entries[name] = benchmark(case, name, args.repeats, args.time_limit)
            detail = (
                f"{entry['median_seconds']:.6g} s"
                if entry["status"] == "optimal"
                else entry["status"]
            )
            print(f"{case.key} / {name}: {detail}", flush=True)
        results.append(
            {
                "case": case.key,
                "title": case.title,
                "problem_class": case.problem_class,
                "solvers": entries,
            }
        )
    versions = {name: list(pyo.SolverFactory(name).version()) for name in solvers}
    report = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "solver_versions": versions,
        "repeats": args.repeats,
        "time_limit_seconds": args.time_limit,
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix(".json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    plot_results(results, solvers, args.output.with_suffix(".png"))


if __name__ == "__main__":
    main()
