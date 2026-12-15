"""
==============================================
FIR design with shared coefficient expressions
==============================================

Compute continuous coefficient bounds, then compare fixed-point designs with
independent CSD multipliers and three forms of subexpression sharing. Each
design selects its own coefficients under the same sampled response constraint.
All methods count multiplier and structural adders; signs and shifts are free.
"""

# sphinx_gallery_tags = ["Fixed-point", "Coefficient bounds", "Hardware cost"]

import matplotlib.pyplot as plt
import numpy as np
import pyomo.environ as pyo

from fird.bound import BoundSolver
from fird.constraint import PiecewiseLinearConstraint
from fird.designer import FIRDesigner
from fird.objective import ComplexityObjective, SharingObjective
from fird.sharing import SharingConfig
from fird.util import magnitude_response

# %%
# Find the smallest and largest feasible value of each independent tap before
# restricting coefficients to the fixed-point grid.
specification = PiecewiseLinearConstraint(
    [0, 0.2, 0.65, 1], [1, 1, 0, 0], [0.1, 0.1], points=40
)
bound_solver = BoundSolver(7, specification)
for result in bound_solver.solve():
    pyo.assert_optimal_termination(result)
coefficient_bounds = bound_solver.to_bound()
fig, ax = plt.subplots(layout="constrained")
coefficient_bounds.plot_digit_options(ax, whole=False, fractional_bits=4)
ax.set_title("CSD digit options before design")
plt.show()

# %%
# The ordered graph may use at most eight adders to form coefficient products,
# with at most three adders in series on any path. Neither limit includes the
# structural additions that sum the FIR terms. Keep the response constraint:
# choosing each tap inside its interval does not guarantee a feasible filter.
designer = FIRDesigner(
    7,
    SharingObjective(
        config=SharingConfig(approach="ordered", max_adders=8, max_depth=3)
    ),
    specification,
    fractional_bits=4,
    bounds=coefficient_bounds,
)
pyo.assert_optimal_termination(designer.solve())
h = designer.get_impulse_response()
cost = designer.hardware_cost_breakdown
print(f"Shared multiplier adders: {cost['multiplier_adders']}")
print(f"Structural adders: {cost['structural_adders']}")
print(f"Total adders with sharing: {designer.objective_value:g}")

# %%
# Optimize the filter again, this time using independent CSD multipliers.
independent = FIRDesigner(
    7,
    ComplexityObjective(register_weight=0),
    specification,
    fractional_bits=4,
    bounds=coefficient_bounds,
)
pyo.assert_optimal_termination(independent.solve())
print(f"Total adders without sharing: {independent.objective_value:g}")

# %%
# Compare the two remaining sharing models under the same graph limits.
for approach in ("csd", "hypergraph"):
    realization = FIRDesigner(
        7,
        SharingObjective(
            config=SharingConfig(approach=approach, max_adders=8, max_depth=3)
        ),
        specification,
        fractional_bits=4,
        bounds=coefficient_bounds,
    )
    pyo.assert_optimal_termination(realization.solve())
    print(f"Total adders ({approach}): {realization.objective_value:g}")

# %%
# A total-complexity objective can also price the effective delay-line length:
# ComplexityObjective(sharing=SharingConfig(), register_weight=0.25).
# Check the sampled specification on an independent, denser frequency grid.
frequencies = np.linspace(0, 1, 2001)
magnitude = magnitude_response(h, frequencies)
fig, axes = plt.subplots(2, 1, layout="constrained")
axes[0].plot(frequencies, magnitude)
specification.plot(axes[0], desired_line=None, deviation_line="r--")
axes[0].set(
    xlim=(0, 1), xlabel="Normalized frequency (Nyquist = 1)", ylabel="Magnitude"
)
designer.plot_impulse_response(axes[1])
plt.show()
