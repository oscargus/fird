"""
==============================================
FIR design with shared coefficient expressions
==============================================

Jointly select fixed-point coefficients and a topologically ordered adder graph
using :class:`~fird.objective.SharingObjective`. Compare CSD, ordered, and
unordered hypergraph realizations for the resulting coefficients. All methods
count multiplier and structural adders; signs and shifts are free.
"""

# sphinx_gallery_tags = ["Fixed-point", "Hardware cost"]

import matplotlib.pyplot as plt
import numpy as np
import pyomo.environ as pyo

from fird.bound import Bound
from fird.constraint import PiecewiseLinearConstraint
from fird.designer import FIRDesigner
from fird.objective import ComplexityObjective, SharingObjective
from fird.sharing import SharingConfig
from fird.util import magnitude_response

# %%
# Bound the direct search with eight adder slots and three stages.
specification = PiecewiseLinearConstraint(
    [0, 0.2, 0.65, 1], [1, 1, 0, 0], [0.1, 0.1], points=40
)
designer = FIRDesigner(
    7,
    SharingObjective(
        config=SharingConfig(approach="ordered", max_adders=8, max_depth=3)
    ),
    specification,
    fractional_bits=4,
    bounds=Bound(lower=-1, upper=1),
)
pyo.assert_optimal_termination(designer.solve())
h = designer.get_impulse_response()
cost = designer.hardware_cost_breakdown
print(f"Shared multiplier adders: {cost['multiplier_adders']}")
print(f"Structural adders: {cost['structural_adders']}")
print(f"Total adders with sharing: {designer.objective_value:g}")

# %%
# Evaluate independent CSD multipliers for these same coefficients.
# This comparison changes the implementation while retaining the filter.
independent_coefficients = h[3::-1]
fixed_bounds = Bound(lower=independent_coefficients, upper=independent_coefficients)
independent = FIRDesigner(
    7,
    ComplexityObjective(register_weight=0),
    fractional_bits=4,
    bounds=fixed_bounds,
)
pyo.assert_optimal_termination(independent.solve())
print(f"Total adders without sharing: {independent.objective_value:g}")

# %%
# With the coefficients fixed, each CSD digit is forced. The nonzero markers
# show the shifts used by the independent multipliers.
fig, ax = plt.subplots(layout="constrained")
fixed_bounds.plot_digit_options(ax, whole=False, fractional_bits=4)
ax.set_title("CSD digits of the selected coefficients")
plt.show()

# %%
# Compare all methods without changing the selected filter coefficients.
for approach in ("csd", "ordered", "hypergraph"):
    realization = FIRDesigner(
        7,
        SharingObjective(config=SharingConfig(approach=approach, max_depth=3)),
        fractional_bits=4,
        bounds=fixed_bounds,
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
