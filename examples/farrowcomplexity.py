"""
============================================
Farrow filter error and complexity tradeoffs
============================================

Jointly design a variable fractional-delay filter with unequal subfilter
lengths. First bound the coefficients, then minimize peak complex error and
trade a relaxed error limit for fewer nonzero taps. Exact DC gain holds for all
delays in both designs.
"""

import matplotlib.pyplot as plt
import numpy as np
import pyomo.environ as pyo

from fird.bound import FarrowBound, FarrowBoundSolver
from fird.designer import FarrowDesigner
from fird.farrow import (
    FarrowCoefficientObjective,
    FarrowDCConstraint,
    FarrowMinimaxObjective,
    FarrowResponseConstraint,
)

# %%
# Three polynomial branches, centered on sample 3. Branch :math:`p` multiplies :math:`\mu^p`.
# Alternating symmetry reduces the independent coefficients. The total delay
# is :math:`3+\mu` samples, with :math:`\mu\in\left[-0.5,0.5\right]`. Frequencies use Nyquist = 1.
lengths = [7, 5, 3]
offsets = [0, 1, 2]
frequencies = np.linspace(0, 0.6, 25)
delays = np.linspace(-0.5, 0.5, 9)
specification = FarrowMinimaxObjective(frequencies, delays)

# %%
# Bound each tap before either design. Use DC gain and a loose polygonal
# response constraint on a subset of the grid so that the endpoint solves
# are linear. Both designs retain these constraints.
constraints = [
    FarrowDCConstraint(),
    FarrowResponseConstraint(frequencies, delays, 0.15, method="linear"),
]
bound_solver = FarrowBoundSolver(
    lengths,
    constraints,
    bounds=FarrowBound(lower=-2, upper=2),
    tap_offsets=offsets,
    symmetry="alternating",
)
bound_solver.solve()
tap_bounds = bound_solver.to_bound()

fig, ax = plt.subplots(layout="constrained")
tap_bounds.plot(ax)
ax.set(
    xlabel="Physical tap index",
    ylabel="Coefficient value",
    title="Feasible coefficient intervals on the coarse grid",
)
ax.legend()
plt.show()

# %%
# Minimize peak error on the full design grid using the computed tap bounds.
accurate = FarrowDesigner(
    lengths,
    specification,
    constraints,
    bounds=tap_bounds,
    tap_offsets=offsets,
    symmetry="alternating",
)
# The nonlinear constraints bound sums of squares of affine response errors.
# Tell SCIP they are convex to avoid unnecessary spatial branching.
solver = pyo.SolverFactory("scip_direct")
solver.options["constraints/nonlinear/assumeconvex"] = True
pyo.assert_optimal_termination(accurate.solve(solver))
print(f"Minimum sampled peak error: {accurate.objective_value:.6g}")

# %%
# Minimize tap count under a looser complex-error requirement. This is a
# mixed-integer quadratically constrained problem, solved with SCIP.
# Symmetric copies are counted as separate nonzero taps; hardware can share
# their multipliers, so this is not a hardware-specific multiplier count.
error_bound = 1.6 * accurate.objective_value + 0.002
sparse = FarrowDesigner(
    lengths,
    FarrowCoefficientObjective("nonzero"),
    [*constraints, specification.to_constraint(error_bound)],
    bounds=tap_bounds,
    tap_offsets=offsets,
    symmetry="alternating",
    fractional_bits=5,
)
# Seed only the subfilter taps; the fixed-point design rounds each branch.
pyo.assert_optimal_termination(
    sparse.solve(solver, initial_coefficients=accurate.get_subfilters())
)
print(f"Sparse design nonzero taps: {sparse.objective_value:.0f}")
print(f"Sparse design sampled error bound: {error_bound:.6g}")

# %%
# Validate on a finer independent grid. The optimization bounds apply only at
# design points; this check measures intersample peaks rather than assuming a
# continuous-frequency or continuous-delay guarantee.
fine_frequencies = np.linspace(0, 0.6, 401)
fine_delays = np.linspace(-0.5, 0.5, 101)
target = np.exp(
    -1j * np.pi * fine_frequencies[:, None] * (accurate.base_delay + fine_delays)
)
fig, (error_ax, count_ax) = plt.subplots(1, 2, figsize=(10, 4))
for designer, label, displacement in [
    (accurate, "Minimum error", -0.18),
    (sparse, "Minimum fixed-point taps", 0.18),
]:
    errors = np.abs(designer.frequency_response(fine_frequencies, fine_delays) - target)
    print(f"{label}, dense-grid peak error: {np.max(errors):.6g}")
    error_ax.plot(fine_frequencies, np.max(errors, axis=1), label=label)
    counts = [np.count_nonzero(np.abs(c) > 1e-6) for c in designer.get_subfilters()]
    count_ax.bar(np.arange(3) + displacement, counts, width=0.36, label=label)
error_ax.axhline(error_bound, color="k", linestyle="--", label="Sparse design bound")
error_ax.set(xlabel="Frequency / Nyquist", ylabel="Peak complex error over delay")
error_ax.legend()
error_ax.grid()
count_ax.set(
    xlabel="Subfilter polynomial power", ylabel="Nonzero taps", xticks=[0, 1, 2]
)
count_ax.legend()
fig.tight_layout()
plt.show()

# %%
fig, ax = plt.subplots(layout="constrained")
sparse.plot_impulse_response(ax)
ax.set_title("Minimum-tap fixed-point Farrow subfilters")
ax.legend()
plt.show()
