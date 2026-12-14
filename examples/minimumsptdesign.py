"""
============================================
Minimum-SPT design and possible-value counts
============================================

Compute fixed-point coefficient bounds for a lowpass specification. Display
possible values and statistics before minimizing signed-power-of-two (SPT) terms.
Nonadjacent signed digits give a canonical signed-digit (CSD) representation.
A per-coefficient budget can reduce the possible values before optimization.
"""

# sphinx_gallery_tags = ["Fixed-point", "Coefficient bounds", "Signed power of two"]

import matplotlib.pyplot as plt
import numpy as np
import pyomo.environ as pyo

from fird.bound import BoundSolver
from fird.constraint import PiecewiseLinearConstraint, SPTTermConstraint
from fird.designer import FIRDesigner
from fird.objective import SPTTermObjective
from fird.util import coefficient_value_statistics

# %%
# Bound each independent tap on the same grid used by the final design.
# Retain the response constraints: the coefficient box alone cannot encode
# correlations between taps. Frequencies are normalized to Nyquist = 1.
filter_order = 16
fractional_bits = 8
per_coefficient_terms = 2
unity_gain = False
passband_edge = 0.25
specification = PiecewiseLinearConstraint(
    [0, passband_edge, 0.5, 1], [1, 1, 0, 0], [0.06, 0.04], points=41
)
# Adapt gain in both stages so the statistics cover the full coefficient range.
# Set unity_gain=True in both stages to retain a fixed passband gain.
bound_solver = BoundSolver(
    filter_order, specification, fractional_bits=fractional_bits, unity_gain=unity_gain
)
for result in bound_solver.solve():
    pyo.assert_optimal_termination(result)
bounds = bound_solver.to_bound()
lower, upper = bound_solver.get_bounds()

# %%
# Intermediate statistics: show all grid values, then retain only values with
# at most two SPT terms. The counting utility uses a digit recurrence, without
# enumerating the coefficient interval. A count of one fixes that coefficient.
statistics = [
    coefficient_value_statistics(low, high, fractional_bits)
    for low, high in zip(lower, upper, strict=True)
]
limited_statistics = [
    coefficient_value_statistics(
        low, high, fractional_bits, max_spt_terms=per_coefficient_terms
    )
    for low, high in zip(lower, upper, strict=True)
]
print("Tap    Grid values    SPT-limited values    Fixed value")
for tap, (all_values, limited) in enumerate(
    zip(statistics, limited_statistics, strict=True)
):
    print(
        f"{tap:3d}    {all_values['value_count']:11d}    {limited['value_count']:18d}    {limited['fixed_value']}"
    )

indices = np.arange(len(lower))
fig, axes = plt.subplots(2, 1, figsize=(8, 6), layout="constrained")
bounds.plot(axes[0], whole=False, color="0.8", linewidth=4)
bounds.plot_values(
    axes[0],
    whole=False,
    fractional_bits=fractional_bits,
    max_spt_terms=per_coefficient_terms,
    s=14,
    color="C0",
    label=f"At most {per_coefficient_terms} SPT terms",
    zorder=3,
)
axes[0].axhline(0, color="0.5", linewidth=0.8)
axes[0].set(ylabel="Coefficient value", title="Intervals and candidate SPT values")
axes[0].legend()
axes[1].bar(
    indices - 0.2,
    [s["value_count"] for s in statistics],
    width=0.4,
    color="0.8",
    label="All grid values",
)
bottom = np.zeros(len(indices))
for field, label, color in [
    ("negative_count", "Negative", "C0"),
    ("zero_possible", "Zero", "C2"),
    ("positive_count", "Positive", "C1"),
]:
    counts = np.array([s[field] for s in limited_statistics], dtype=int)
    axes[1].bar(
        indices + 0.2, counts, width=0.4, bottom=bottom, color=color, label=label
    )
    bottom += counts
axes[1].set(
    xlabel="Independent coefficient (center outwards)",
    ylabel="Possible values",
    title=f"All grid values versus values with at most {per_coefficient_terms} SPT terms",
    xticks=indices,
)
axes[1].legend(ncol=4)
plt.show()

# %%
# Rings identify digits shared by every interval candidate under the term limit.
fig, ax = plt.subplots(layout="constrained")
bounds.plot_digit_options(
    ax,
    whole=False,
    fractional_bits=fractional_bits,
    max_spt_terms=per_coefficient_terms,
)
ax.set_title("Digit options for independent lowpass coefficients")
plt.show()

# %%
# Only after inspecting the statistics, minimize the total term count. Limits
# can also be supplied per coefficient: per_coefficient_terms=[2, 1, 2, ...].
designer = FIRDesigner(
    filter_order,
    SPTTermObjective(),
    [specification, SPTTermConstraint(per_coefficient_terms=per_coefficient_terms)],
    bounds=bounds,
    fractional_bits=fractional_bits,
    unity_gain=unity_gain,
)
pyo.assert_optimal_termination(designer.solve())
print(f"Minimum total SPT terms: {designer.objective_value:.0f}")
print(f"Adapted passband gain: {designer.gain:.6g}")
term_counts = designer.spt_term_counts

# %%
# Plot the final response on an independent grid, plus the terms used per tap.
frequencies = np.linspace(0, 1, 2049)
response = designer.frequency_response(frequencies)
magnitude_db = 20 * np.log10(np.maximum(np.abs(response), 1e-8))
fig, axes = plt.subplots(2, 1, figsize=(8, 6), layout="constrained")
passband_ax = axes[0].inset_axes([0.10, 0.17, 0.36, 0.40])
for ax in (axes[0], passband_ax):
    ax.plot(frequencies, magnitude_db)
    specification.plot(ax, plot_db=True, desired_line=None, deviation_line="r--")
passband_ax.set(xlim=(0, passband_edge), ylim=(-0.7, 0.7), title="Passband (dB)")
passband_ax.grid()
axes[0].set(
    xlim=(0, 1),
    xlabel="Normalized frequency (Nyquist = 1)",
    ylabel="Normalized magnitude (dB)",
    ylim=(-80, 3),
)
axes[0].grid()
axes[1].bar(list(term_counts), list(term_counts.values()))
axes[1].axhline(
    per_coefficient_terms, color="C1", linestyle="--", label="Per-coefficient limit"
)
axes[1].set(
    xlabel="Independent coefficient (center outwards)",
    ylabel="SPT terms",
    xticks=indices,
)
axes[1].legend()
fig.suptitle(f"Minimum-SPT lowpass: {designer.objective_value:.0f} terms")
plt.show()

# %%
fig, ax = plt.subplots(layout="constrained")
designer.plot_impulse_response(ax)
ax.set_title("Minimum-SPT design")
plt.show()
