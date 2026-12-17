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

# sphinx_gallery_tags = ["Complex response", "Minimax"]

import matplotlib.pyplot as plt
import numpy as np

from fird import CoefficientDomain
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
    coefficient_domain=CoefficientDomain.REAL,
    symmetry="odd",
)
designer.solve(assert_optimal=True)
coefficients = designer.get_impulse_response()
print(f"Sampled peak complex error: {designer.objective_value:.6g}")
print(f"Center coefficient: {coefficients[filter_order // 2]:.6g}")

# %%
# Plot the full Nyquist interval, including the transitions through zero at DC
# and Nyquist. Check the error only in the two specified bands.
frequencies = np.linspace(-1, 1, 4001)
response = designer.frequency_response(frequencies)
in_band = (np.abs(frequencies) >= 0.05) & (np.abs(frequencies) <= 0.95)
error = np.abs(response[in_band] - objective.target_response(frequencies[in_band]))
print(f"Dense-grid peak complex error: {np.max(error):.6g}")

delay_response = np.exp(-1j * np.pi * frequencies * delay)
centered_response = response * delay_response.conj()
fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True, layout="constrained")
designer.plot_frequency_response(axes[0], frequencies, label="Designed magnitude")
objective.plot(axes[0], markersize=3, label="Target magnitude")
axes[0].set(ylabel="Magnitude", title="Real FIR Hilbert transformer", xlim=(-1, 1))
axes[0].legend()
# Phase is undefined at the response zeros.
phase = np.angle(centered_response, deg=True)
phase[[0, len(phase) // 2, -1]] = np.nan
axes[1].plot(frequencies, phase)
axes[1].set(
    xlabel="Normalized frequency (Nyquist = 1)",
    ylabel="Phase after delay removal (degrees)",
    ylim=(-100, 100),
    yticks=[-90, 0, 90],
)
for ax in axes:
    ax.grid(alpha=0.3)
plt.show()

# %%
# Combining the Hilbert branch with a matched delay gives complementary
# positive- and negative-frequency filters. With
# :math:`L(f)=\exp\left(-j\pi f\tau\right)`, their responses are
# :math:`H_{\pm}(f)=\frac{1}{2}\left(L(f)\pm jH(f)\right)`.
# They sum to the delay, and each has approximately unit gain in its own band.
fig, axes = plt.subplots(2, 1, figsize=(9, 6), layout="constrained")
for sign, label in [
    (1, "Positive-frequency filter"),
    (-1, "Negative-frequency filter"),
]:
    branch = (delay_response + sign * 1j * response) / 2
    axes[0].plot(frequencies, np.abs(branch), label=label)
axes[0].set(
    xlabel="Normalized frequency (Nyquist = 1)", ylabel="Magnitude", xlim=(-1, 1)
)
axes[0].legend()
designer.plot_impulse_response(axes[1])
axes[1].set_title("Hilbert transformer impulse response")
for ax in axes:
    ax.grid(alpha=0.3)
plt.show()
