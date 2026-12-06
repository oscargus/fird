"""
==============================================
FIR design with shared coefficient expressions
==============================================

Jointly select fixed-point coefficients and a topologically ordered adder graph
using :class:`~fird.objective.SharingObjective`. Compare CSD, ordered, and
unordered hypergraph realizations for the resulting coefficients. All methods
count multiplier and structural adders; signs and shifts are free.
"""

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
        graph=SharingConfig(approach="ordered", max_adders=8, max_depth=3)
    ),
    specification,
    fractional_bits=4,
    bounds=Bound(lower=-1, upper=1),
)
pyo.assert_optimal_termination(designer.solve())
h = designer.get_impulse_response()
block = designer._problem.Sharing
print(f"Shared multiplier adders: {pyo.value(block.multiplier_adders):g}")
print(f"Structural adders: {pyo.value(block.structural_adders):g}")
print(f"Total adders with sharing: {designer.objective_value:g}")

# %%
# Evaluate independent CSD multipliers for these same coefficients.
# This comparison changes the implementation while retaining the filter.
independent_coefficients = h[3::-1]
independent = FIRDesigner(
    7,
    ComplexityObjective(register_weight=0),
    fractional_bits=4,
    bounds=Bound(lower=independent_coefficients, upper=independent_coefficients),
)
pyo.assert_optimal_termination(independent.solve())
print(f"Total adders without sharing: {independent.objective_value:g}")

# %%
# Compare all methods without changing the selected filter coefficients.
for approach in ("csd", "ordered", "hypergraph"):
    realization = FIRDesigner(
        7,
        SharingObjective(graph=SharingConfig(approach=approach, max_depth=3)),
        fractional_bits=4,
        bounds=Bound(lower=independent_coefficients, upper=independent_coefficients),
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
axes[0].hlines([0.9, 1.1], 0, 0.2, colors="r", linestyles="--")
axes[0].hlines(0.1, 0.65, 1, colors="r", linestyles="--")
axes[0].set(xlabel="Normalized frequency (Nyquist = 1)", ylabel="Magnitude")
axes[1].stem(h)
axes[1].set(xlabel="Tap index", ylabel="Coefficient")
plt.show()
