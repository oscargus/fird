import timeit

import matplotlib.pyplot as plt
import pyomo.environ  # noqa: F401 -- registers Pyomo solver plugins
from pyomo.opt import check_available_solvers

solver_names = check_available_solvers(
    "highs", "cbc", "glpk", "scip_direct", "scip", "gurobi", "cplex"
)
setup_codes = [
    (
        "32-tap lowpass",
        (
            "from fird.designer import FIRDesigner",
            "from fird.objective import PiecewiseLinearObjective",
            "import math",
            "o = PiecewiseLinearObjective([0, 0.2, 0.3, 1], [1, 1, 0, 0])",
            "d = FIRDesigner(31, o)",
        ),
    ),
    (
        "32-tap lowpass, 10 fractional bits",
        (
            "from fird.designer import FIRDesigner",
            "from fird.objective import PiecewiseLinearObjective",
            "import math",
            "o = PiecewiseLinearObjective([0, 0.2, 0.3, 1], [1, 1, 0, 0])",
            "d = FIRDesigner(31, o, fractional_bits=10)",
        ),
    ),
    (
        "32-tap lowpass, 10 non-zeros",
        (
            "from fird.designer import FIRDesigner",
            "from fird.objective import PiecewiseLinearObjective",
            "from fird.constraint import MaxNonzeroCoefficientsConstraint",
            "import math",
            "o = PiecewiseLinearObjective([0, 0.2, 0.3, 1], [1, 1, 0, 0])",
            "c = MaxNonzeroCoefficientsConstraint(10)",
            "d = FIRDesigner(31, o, c)",
        ),
    ),
]


results = {}
for design_name, setup_code in setup_codes:
    partial_results = {}
    for solver_name in solver_names:
        num, timing = timeit.Timer(
            stmt="d.solve(solver=solver)",
            setup="\n".join(setup_code)
            + f";import pyomo.environ as pyo;solver = pyo.SolverFactory({solver_name!r})",
        ).autorange()
        partial_results[solver_name] = timing / num
    results[design_name] = partial_results
print(results)

fig, ax = plt.subplots(
    len(results), 1, layout="constrained", figsize=(8, 3 * len(results))
)
for i, (design_name, partial_results) in enumerate(results.items()):
    ax[i].bar(partial_results.keys(), partial_results.values())
    ax[i].set_title(design_name)
    ax[i].set_ylabel("Time, s")
    ax[i].set_xlabel("Solver")
fig.savefig("benchmark_solvers.png")
