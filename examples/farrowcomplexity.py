"""
============================================
Farrow filter error and complexity tradeoffs
============================================

Jointly design a variable fractional-delay filter with unequal subfilter
lengths. First minimize peak complex error without coefficient bounds. Then
bound the taps under a relaxed error limit and minimize their nonzero count.
Exact DC gain holds for all delays in both designs.
"""

# sphinx_gallery_tags = ["Farrow", "Minimax", "Coefficient bounds", "Sparse filters", "Fractional delay"]

import matplotlib.pyplot as plt
import numpy as np
import pyomo.environ as pyo
from scipy.signal import group_delay

from fird.bound import FarrowBound, FarrowBoundSolver
from fird.designer import FarrowDesigner
from fird.farrow import (
    FarrowCoefficientObjective,
    FarrowDCConstraint,
    FarrowUniformMinimaxObjective,
)

# %%
# Five polynomial branches, centered by default on sample 6. Branch :math:`p` multiplies :math:`\mu^p`.
# Alternating symmetry reduces the independent coefficients. The total delay
# is :math:`6+\mu` samples, with :math:`\mu\in\left[-0.5,0.5\right]`. Frequencies are normalized to Nyquist.
lengths = [1, 13, 13, 13, 5]
specification = FarrowUniformMinimaxObjective(
    0.6, frequency_points=45, delay_points=11, method="linear"
)

# %%
# Minimize peak error with exact DC gain but no coefficient bounds or
# prescribed error ceiling. The polygonal approximation makes this an LP.
dc = FarrowDCConstraint()
accurate = FarrowDesigner(lengths, specification, dc, symmetry="alternating")
pyo.assert_optimal_termination(accurate.solve())
print(f"Minimum polygonal peak-error bound: {accurate.objective_value:.6g}")

# %%
# For the complexity design, require the sampled error to stay below
# :math:`0.0006`. Bound each tap over the continuous feasible set; these
# intervals also enclose every feasible fixed-point design in the same box.
error_bound = 0.0006

constraints = [dc, specification.to_constraint(error_bound)]
bound_solver = FarrowBoundSolver(
    lengths,
    constraints,
    bounds=FarrowBound(lower=-2, upper=2),
    symmetry="alternating",
)
bound_solver.solve()
tap_bounds = bound_solver.to_bound()

fig, ax = plt.subplots(layout="constrained")
tap_bounds.plot(ax)
ax.set(
    xlabel="Physical tap index",
    ylabel="Coefficient value",
    title="Feasible coefficient intervals on the design grid",
)
ax.legend()
plt.show()

# %%
# Minimize tap count under a looser complex-error requirement. This is a
# mixed-integer linear problem: the response bounds are polygonal, while
# tap values remain on their fixed-point grids and the indicators stay binary.
# Each mirrored pair shares one binary indicator but counts as two nonzero
# taps when active. This counts taps rather than hardware multipliers.
sparse = FarrowDesigner(
    lengths,
    FarrowCoefficientObjective("nonzero"),
    constraints,
    bounds=tap_bounds,
    symmetry="alternating",
    fractional_bits=9,
)
# Seed only the subfilter taps; the fixed-point design rounds each branch.
pyo.assert_optimal_termination(
    sparse.solve(initial_coefficients=accurate.get_subfilters(), constraint_scale=100)
)
print(f"Sparse design nonzero taps: {sparse.objective_value:.0f}")
print(f"Sparse design sampled error bound: {error_bound:.6g}")
for power, coefficients in enumerate(sparse.get_subfilters()):
    print(
        f"Fixed-point subfilter {power}: {np.array2string(coefficients, precision=10)}"
    )

# %%
# Validate on a finer independent grid. The optimization bounds apply only at
# design points; this check measures intersample peaks rather than assuming a
# continuous-frequency or continuous-delay guarantee.
fine_frequencies = np.linspace(*specification.frequency_bounds, 401)
fine_delays = np.linspace(*specification.delay_bounds, 101)
fig, (error_ax, count_ax) = plt.subplots(1, 2, figsize=(10, 4))
for designer, label, displacement in [
    (accurate, "Minimum error", -0.18),
    (sparse, "Minimum fixed-point taps", 0.18),
]:
    errors = np.abs(designer.response_error(fine_frequencies, delays=fine_delays))
    print(f"{label}, dense-grid peak error: {np.max(errors):.6g}")
    designer.plot_response_error(
        error_ax,
        fine_frequencies,
        delays=fine_delays,
        over_delays="peak",
        label=label,
    )
    counts = [np.count_nonzero(np.abs(c) > 1e-6) for c in designer.get_subfilters()]
    count_ax.bar(
        np.arange(len(lengths)) + displacement, counts, width=0.36, label=label
    )
error_ax.axhline(error_bound, color="k", linestyle="--", label="Sparse design bound")
error_ax.set(
    xlim=specification.frequency_bounds,
    xlabel="Normalized frequency (Nyquist = 1)",
    ylabel="Peak complex error over delay",
)
error_ax.legend()
error_ax.grid()
count_ax.set(
    xlabel="Subfilter polynomial power",
    ylabel="Nonzero taps",
    xticks=np.arange(len(lengths)),
)
count_ax.legend()
fig.tight_layout()
plt.show()

# %%
# Compare group delay at the constraint delays. Each horizontal grid line
# marks an ideal total delay :math:`6+\mu`. Use the combined impulse response
# so the subfilter tap offsets are included. The constraint limits sampled
# complex-response error, not group-delay error.
fig, axes = plt.subplots(
    1, 2, sharex=True, sharey=True, figsize=(10, 5), layout="constrained"
)
delays = specification.delays
colors = plt.cm.viridis(np.linspace(0, 1, len(delays)))
for ax, designer, title in zip(
    axes,
    (accurate, sparse),
    ("Continuous minimum error", "Minimum fixed-point taps"),
    strict=True,
):
    for delay, color in zip(delays, colors, strict=True):
        taps = designer.get_impulse_response(delay)
        frequency, samples = group_delay((taps, [1]), w=fine_frequencies, fs=2)
        ax.plot(frequency, samples, color=color, label=f"{delay:.1f}")
    ax.set(
        title=title,
        xlim=specification.frequency_bounds,
        xlabel="Normalized frequency (Nyquist = 1)",
        yticks=designer.base_delay + delays,
    )
    ax.grid(axis="y", alpha=0.4)
axes[0].set_ylabel("Group delay (samples)")
axes[1].legend(title=r"$\mu$ (samples)", loc="center left", bbox_to_anchor=(1, 0.5))
plt.show()

# %%
fig, ax = plt.subplots(layout="constrained")
sparse.plot_impulse_response(ax)
ax.set_title("Minimum-tap fixed-point Farrow subfilters")
ax.legend()
plt.show()
