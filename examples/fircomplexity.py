"""
=========================================
FIR design with bounds and warm starts
=========================================

Minimize continuous error, bound the coefficients, then minimize fixed-point
nonzero coefficients, SPT terms, and hardware cost. Each fixed-point design
uses the same bounds and starts from the preceding solution.
"""

# sphinx_gallery_tags = ["Fixed-point", "Coefficient bounds", "Sparse filters", "Signed power of two", "Hardware cost"]

import matplotlib.pyplot as plt
import numpy as np
import pyomo.environ as pyo
from mplsignal import freqz_fir

from fird.bound import BoundSolver
from fird.designer import FIRDesigner
from fird.objective import (
    ComplexityObjective,
    MaxNonzeroCoefficientsObjective,
    PiecewiseLinearObjective,
    SPTTermObjective,
)

# %%
# Design an eleven-tap symmetric lowpass filter. Frequency is normalized to
# Nyquist. The continuous objective minimizes the largest sampled error.
order = 10
specification = PiecewiseLinearObjective([0, 0.25, 0.55, 1], [1, 1, 0, 0], points=101)
accurate = FIRDesigner(order, specification)
pyo.assert_optimal_termination(accurate.solve())
print(f"Continuous minimum error: {accurate.objective_value:.6g}")

# %%
# Compute each independent coefficient's feasible interval under a relaxed
# error bound. Individual intervals alone do not ensure response feasibility,
# so retain the response constraint in all later designs.
error_bound = 0.1
constraint = specification.to_constraint(error_bound)
bound_solver = BoundSolver(order, constraint)
bound_solver.solve()
coefficient_bounds = bound_solver.to_bound()
fig, ax = plt.subplots(layout="constrained")
coefficient_bounds.plot(ax, whole=False)
ax.set(
    xlabel="Independent coefficient index",
    ylabel="Coefficient value",
    title="Coefficient bounds",
)
plt.show()

# %%
# Inspect the signed digits allowed by these intervals on the six-bit fractional grid.
fig, ax = plt.subplots(layout="constrained")
coefficient_bounds.plot_digit_options(ax, whole=False, fractional_bits=6)
ax.set_title("Digit options before SPT minimization")
plt.show()

# %%
# Minimize the number of nonzero independent coefficients on a fixed-point
# grid, using the continuous impulse response as a warm start. Coefficients
# are projected onto the bounds and rounded to the grid.
sparse = FIRDesigner(
    order,
    MaxNonzeroCoefficientsObjective(),
    constraint,
    bounds=coefficient_bounds,
    fractional_bits=6,
)
pyo.assert_optimal_termination(
    sparse.solve(initial_coefficients=accurate.get_impulse_response())
)
print(f"Minimum nonzero independent coefficients: {sparse.objective_value:.0f}")

# %%
# Minimize SPT terms, starting from the fixed-point solution. Signed digit
# variables are initialized from the supplied coefficient values.
spt = FIRDesigner(
    order, SPTTermObjective(), constraint, bounds=coefficient_bounds, fractional_bits=6
)
pyo.assert_optimal_termination(
    spt.solve(initial_coefficients=sparse.get_impulse_response())
)
print(f"Minimum SPT terms: {spt.objective_value:.0f}")

# %%
# Minimize the default weighted adder and register cost, starting from the SPT
# solution. This is the folded direct-form cost described by
# :class:`~fird.objective.ComplexityObjective`.
complexity = FIRDesigner(
    order,
    ComplexityObjective(),
    constraint,
    bounds=coefficient_bounds,
    fractional_bits=6,
)
pyo.assert_optimal_termination(
    complexity.solve(initial_coefficients=spt.get_impulse_response())
)
print(f"Minimum weighted hardware cost: {complexity.objective_value:.0f}")

# %%
# Compare responses on a dense frequency grid. The design constraint applies
# at its sampled frequencies; this plot is not a continuous-frequency proof.
fig, ax = plt.subplots(layout="constrained")
for designer, label in [
    (accurate, "Continuous"),
    (sparse, "Nonzero"),
    (spt, "SPT"),
    (complexity, "Complexity"),
]:
    freqz_fir(
        designer.get_impulse_response(),
        freq_unit="fs",
        fs=2,
        ax=ax,
        style="magnitude",
        label=label,
    )
    ax.set_xlabel("Normalized frequency (Nyquist = 1)")
constraint.plot(ax, plot_db=True, desired_line=None, deviation_line="k--")
ax.set_ylim(-60, 5)
ax.legend()
plt.show()

# %%
fig, ax = plt.subplots(layout="constrained")
complexity.plot_impulse_response(ax)
ax.set_title("Minimum-complexity fixed-point impulse response")
plt.show()
print(
    "Final coefficients:",
    np.array2string(complexity.get_impulse_response(), precision=6),
)
