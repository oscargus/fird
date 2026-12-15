"""
Minimum switching on a coefficient bus
======================================

Design a small folded lowpass FIR using the two's-complement method of
:ref:`ref-gustafsson2002-hamming`. Each independent coefficient is loaded
once per traversal; the transition between traversals is not counted.
"""

# sphinx_gallery_tags = ["Fixed-point", "Coefficient bounds", "Hardware cost"]

import matplotlib.pyplot as plt
import numpy as np
import pyomo.environ as pyo

from fird.bound import BoundSolver
from fird.constraint import PiecewiseLinearConstraint
from fird.designer import FIRDesigner
from fird.objective import HammingDistanceObjective

# %%
# Tighten tap bounds before constructing the binary words. Keep the same
# response constraints in the final design.
spec = PiecewiseLinearConstraint([0, 0.2, 0.6, 1], [1, 1, 0, 0], [0.1, 0.1], points=41)
bounder = BoundSolver(8, spec, fractional_bits=5)
for result in bounder.solve():
    pyo.assert_optimal_termination(result)
designer = FIRDesigner(
    8,
    HammingDistanceObjective(whole_filter=False),
    spec,
    fractional_bits=5,
    bounds=bounder.to_bound(),
)
pyo.assert_optimal_termination(designer.solve())
print(f"Bit changes per folded traversal: {designer.objective_value:.0f}")

# %%
# Check both bands on a denser grid, independently of the optimizer.
f = np.linspace(0, 1, 2001)
response = designer.frequency_response(f)
amplitude = (response * np.exp(4j * np.pi * f)).real
print("Dense-grid peak passband error:", np.max(np.abs(amplitude[f <= 0.2] - 1)))
print("Dense-grid peak stopband magnitude:", np.max(np.abs(amplitude[f >= 0.6])))
fig, (ax, impulse) = plt.subplots(2, 1, layout="constrained")
spec.plot(ax, zero_phase=True)
designer.plot_frequency_response(ax, f, mode="signed", reference_delay=4)
ax.set_xlim(0, 1)
ax.set(xlabel="Frequency normalized to Nyquist", ylabel="Zero-phase amplitude")
designer.plot_impulse_response(impulse)
impulse.set(xlabel="Tap index", ylabel="Impulse response")
plt.show()
