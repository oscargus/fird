r"""
==================================
Hilbert transformer with real taps
==================================

A causal FIR Hilbert transformer approximates
:math:`D(f)=-j\,\operatorname{sgn}(f)\exp(-j\pi f\tau)` away from DC and
Nyquist. Real antisymmetric taps give opposite phase shifts on the positive
and negative frequency bands. The delay :math:`\tau=N/2` makes the
order-:math:`N` design causal.
"""

import matplotlib.pyplot as plt
import numpy as np
import pyomo.environ as pyo

from fird.designer import FIRDesigner
from fird.objective import ResponseMinimaxObjective

# %%
# A type-III filter has even order, an exactly zero center tap, and zeros at
# DC and Nyquist. Those endpoints must be excluded from the approximation band.
filter_order = 40
delay = filter_order / 2
positive_frequencies = np.linspace(0.05, 0.95, 81)
design_frequencies = np.r_[-positive_frequencies[::-1], positive_frequencies]


def desired_response(frequencies: np.ndarray) -> np.ndarray:
    """Return the delayed ideal Hilbert response on either frequency band."""
    return -1j * np.sign(frequencies) * np.exp(-1j * np.pi * frequencies * delay)


objective = ResponseMinimaxObjective(design_frequencies, desired_response)
designer = FIRDesigner(
    filter_order,
    objective,
    coefficient_domain="real",
    symmetry="odd",
)
pyo.assert_optimal_termination(designer.solve())
coefficients = designer.get_impulse_response()
print(f"Sampled peak complex error: {designer.objective_value:.6g}")
print(f"Center coefficient: {coefficients[filter_order // 2]:.6g}")

# %%
# Check a finer grid independently. Remove only the causal delay for the phase
# plot, so the positive-frequency target is visibly -90 degrees.
frequencies = np.linspace(0.05, 0.95, 2001)
response = designer.frequency_response(frequencies)
error = np.abs(response - desired_response(frequencies))
print(f"Dense-grid peak complex error: {np.max(error):.6g}")

fig, axes = plt.subplots(3, 1, figsize=(9, 8), layout="constrained")
axes[0].plot(frequencies, np.abs(response))
objective.plot(axes[0], frequency_scale=1, markersize=3, label="Target magnitude")
axes[0].set_xlim(frequencies[0], frequencies[-1])
axes[0].set(ylabel="Magnitude", title="Real FIR Hilbert transformer")
axes[0].legend()
axes[1].plot(
    frequencies, np.angle(response * np.exp(1j * np.pi * frequencies * delay), deg=True)
)
axes[1].axhline(-90, color="k", linestyle=":")
axes[1].set(
    xlabel="Frequency / Nyquist",
    ylabel="Phase after delay removal (degrees)",
    ylim=(-95, -85),
    yticks=[-95, -90, -85],
)
axes[2].stem(np.arange(len(coefficients)), coefficients)
axes[2].set(xlabel="Tap index", ylabel="Coefficient")
for ax in axes:
    ax.grid(alpha=0.3)
plt.show()
