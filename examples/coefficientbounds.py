"""
======================================
Feasible coefficient ranges for an FIR
======================================

Minimize and maximize each independent coefficient of a lowpass filter subject
to passband and stopband bounds. Each interval endpoint generally belongs to
a different feasible filter: choosing arbitrary values from all the intervals
does not guarantee a feasible response.
"""

# sphinx_gallery_tags = ["Coefficient bounds"]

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
coefficient_bounds = bound_solver.to_bound()
print("Lower coefficient bounds:", lower)
print("Upper coefficient bounds:", upper)

# %%
# Reuse the computed intervals when optimizing another objective. Retain the
# frequency constraints: the coefficient box alone cannot replace them.
designer = FIRDesigner(
    filter_order,
    L1CoefficientsObjective(),
    specification,
    bounds=coefficient_bounds,
)
pyo.assert_optimal_termination(designer.solve())
impulse_response = designer.get_impulse_response()
coefficients = impulse_response[filter_order // 2 :]

# %%
# Plot the independently attainable ranges and one complete feasible design.
indices = np.arange(len(lower))
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
ax = axes[0]
coefficient_bounds.plot(
    ax,
    whole=False,
    color="C0",
    linewidth=4,
    alpha=0.6,
    label="Feasible coefficient range",
)
ax.stem(
    indices,
    coefficients,
    linefmt="C1-",
    markerfmt="C1o",
    basefmt=" ",
    label="One minimum-L1 design",
)
ax.axhline(0, color="k", linewidth=0.7)
ax.set(
    xlabel="Independent coefficient index (center outwards)",
    ylabel="Coefficient value",
    title="Independent coefficients",
    xticks=indices,
)
ax.grid(axis="y", alpha=0.3)
ax.legend(loc="upper right")
ax = axes[1]
coefficient_bounds.plot(ax, label="Feasible coefficient range", linewidth=4, alpha=0.6)
designer.plot_impulse_response(
    ax,
    linefmt="C1-",
    markerfmt="C1o",
    basefmt=" ",
    label="One minimum-L1 design",
)
ax.axhline(0, color="k", linewidth=0.7)
ax.set(
    xlabel="Impulse-response tap index",
    ylabel="Coefficient value",
    title="Whole impulse response",
)
ax.grid(axis="y", alpha=0.3)
ax.legend(loc="upper right")
fig.suptitle("Coefficient ranges for an 11-tap lowpass filter")
fig.tight_layout()
plt.show()
