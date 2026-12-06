"""
======================================
Feasible coefficient ranges for an FIR
======================================

Minimize and maximize each independent coefficient of a lowpass filter subject
to passband and stopband bounds. Each interval endpoint generally belongs to
a different feasible filter: choosing arbitrary values from all the intervals
does not guarantee a feasible response.
"""

import matplotlib.pyplot as plt
import numpy as np
import pyomo.environ as pyo

from fird.bound import BoundSolver
from fird.constraint import PiecewiseLinearConstraint
from fird.designer import FIRDesigner
from fird.objective import L1CoefficientsObjective

# %%
# Frequencies use Nyquist = 1. Order ten gives eleven symmetric taps, described
# by six independent coefficients ordered from the center outwards.
filter_order = 10
specification = PiecewiseLinearConstraint(
    [0, 0.25, 0.55, 1], [1, 1, 0, 0], [0.08, 0.08], points=101
)
bound_solver = BoundSolver(filter_order, specification)
bound_solver.solve()
lower, upper = bound_solver.get_bounds()
print("Lower coefficient bounds:", lower)
print("Upper coefficient bounds:", upper)

# %%
# Reuse the computed intervals when optimizing another objective. Retain the
# frequency constraints: the coefficient box alone cannot replace them.
designer = FIRDesigner(
    filter_order,
    L1CoefficientsObjective(),
    specification,
    bounds=bound_solver.to_bound(),
)
pyo.assert_optimal_termination(designer.solve())
coefficients = designer.get_impulse_response()[filter_order // 2 :]

# %%
# Plot the independently attainable ranges and one complete feasible design.
indices = np.arange(len(lower))
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.vlines(
    indices,
    lower,
    upper,
    color="C0",
    linewidth=4,
    alpha=0.6,
    label="Feasible coefficient range",
)
ax.plot(indices, lower, "_", color="C0", markersize=12)
ax.plot(indices, upper, "_", color="C0", markersize=12)
ax.scatter(indices, coefficients, color="C1", zorder=3, label="One minimum-L1 design")
ax.axhline(0, color="k", linewidth=0.7)
ax.set(
    xlabel="Independent coefficient index (center outwards)",
    ylabel="Coefficient value",
    title="Coefficient ranges for an 11-tap lowpass filter",
    xticks=indices,
)
ax.grid(axis="y", alpha=0.3)
ax.legend()
fig.tight_layout()
fig.show()
