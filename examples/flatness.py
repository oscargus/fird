"""
======================================
Low-pass design with endpoint flatness
======================================

Compare a minimax low-pass design with and without exact flatness at DC and
Nyquist. The response values and derivatives are hard constraints; only the
sampled band approximation error is minimized. Flatness at isolated points
does not impose a continuous-frequency ripple bound.
"""

# sphinx_gallery_tags = ["Minimax"]

import matplotlib.pyplot as plt
import numpy as np
import pyomo.environ as pyo

from fird.constraint import FlatnessConstraint, LinearConstraint
from fird.designer import FIRDesigner
from fird.objective import PiecewiseLinearObjective

# %%
# Prescribe unity DC gain and a zero at Nyquist for both designs. The flat
# design also has zero derivatives through order four at both endpoints.
# For an even-order symmetric FIR, odd derivatives already vanish there;
# the extra independent equalities constrain the second and fourth derivatives.
# Extra flatness conditions consume design freedom, trading band error for
# a locally flatter response. No flatness error variable is introduced.
endpoints = LinearConstraint([0, 1], [1, 0], [0, 0])
flatness = [FlatnessConstraint(0, order=4), FlatnessConstraint(1, order=4)]
passband_edge = 0.3
objective = PiecewiseLinearObjective([0, passband_edge, 0.5, 1], [1, 1, 0, 0])
frequencies = np.linspace(0, 1, 2001)
passband = frequencies <= passband_edge
fig, axes = plt.subplots(2, 1, figsize=(8, 7), layout="constrained")
passband_ax = axes[0].inset_axes([0.57, 0.24, 0.39, 0.40])

filter_order = 20
for label, constraints in [
    ("Endpoint values only", [endpoints]),
    ("Flat through fourth derivative", [endpoints, *flatness]),
]:
    designer = FIRDesigner(
        filter_order,
        objective,
        constraints,
    )
    pyo.assert_optimal_termination(designer.solve())
    # Remove linear phase to display the signed real amplitude.
    response = designer.frequency_response(frequencies)
    amplitude = (response * np.exp(1j * np.pi * frequencies * filter_order / 2)).real
    print(f"{label}: minimax error = {designer.objective_value:.6g}")
    axes[0].plot(frequencies, amplitude, label=label)
    passband_ax.plot(frequencies[passband], amplitude[passband])
    axes[1].plot(
        frequencies, 20 * np.log10(np.maximum(np.abs(amplitude), 1e-12)), label=label
    )

objective.plot(axes[0], frequency_scale=1, zero_phase=True, desired_line="k--")
axes[0].set(ylabel="Zero-phase amplitude", ylim=(-0.1, 1.1))
passband_ax.axhline(1, color="k", linestyle="--")
passband_ax.set(xlim=(0, passband_edge), title="Passband")
passband_ax.grid(True)
axes[1].set(ylabel="Magnitude (dB)", ylim=(-120, 5))
for ax in axes:
    ax.set(xlim=(0, 1), xlabel="Normalized frequency (Nyquist = 1)")
    ax.grid(True)
    ax.legend()
plt.show()

# %%
fig, ax = plt.subplots(layout="constrained")
designer.plot_impulse_response(ax)
ax.set_title("Design with endpoint flatness")
plt.show()
