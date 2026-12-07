r"""
===================================================
Chromatic-dispersion compensation with bounded gain
===================================================

Use the analytic least-squares objective from
:ref:`Eghbali et al. <ref-chromatic-dispersion2014>` over
:math:`f\in[-0.8,0.8]`. Minimize the integrated complex response error to
:math:`D(f)=\exp[jK(\pi f)^2-j\tau\pi f]`, while bounding the magnitude
:math:`|H(f)|\leq 1.1` at design points in the remaining frequency bands.

The objective uses closed-form integrals, not a sampled approximation.
The magnitude constraints use a frequency grid. A dense independent grid
checks the resulting response between constraint points.
"""

import matplotlib.pyplot as plt
import numpy as np
import pyomo.environ as pyo

from fird.constraint import ResponseErrorConstraint
from fird.designer import FIRDesigner
from fird.objective import ChromaticDispersionObjective

# %%
# K is the dimensionless dispersion parameter in equation (1) of the paper:
# :math:`K=D_\mathrm{fiber}\lambda^2z/(4\pi cT^2)`.
# Use consistent SI units when converting physical fiber parameters.
# A small diagonal regularizer follows equation (17), reducing sensitivity to
# the poorly determined tap combinations of a band-limited objective.
dispersion = 1.5
filter_order = 32
delay = filter_order / 2
regularization = 1e-7
magnitude_limit = 1.1
# Leave a small safety margin for numerical tolerances and intersample peaks.
# This margin is not a continuous-band certificate; validate independently.
design_limit = magnitude_limit - 1e-3
outside_band = np.r_[np.linspace(-1, -0.8, 101), np.linspace(0.8, 1, 101)]
# Ordinary even tap symmetry makes magnitude even in frequency. Constrain only
# the positive half; the independent dense-grid check below covers both signs.
constraint_frequencies = np.linspace(0.8, 1, 101)
objective = ChromaticDispersionObjective(
    dispersion, (-0.8, 0.8), delay=delay, regularization=regularization
)
designer = FIRDesigner(
    filter_order,
    objective,
    ResponseErrorConstraint(constraint_frequencies, 0, design_limit),
    coefficient_domain="complex",
    symmetry="even",
)
pyo.assert_optimal_termination(designer.solve())
coefficients = designer.get_impulse_response()
regularization_cost = regularization * np.sum(np.abs(coefficients) ** 2)
print(
    f"Analytic integrated squared error: {designer.objective_value - regularization_cost:.6g}"
)
print(f"Regularization penalty: {regularization_cost:.6g}")

# %%
# The even dispersion phase and centered causal delay permit ordinary complex
# tap symmetry. This is not conjugate symmetry: the tap values remain complex.
# A zero target in ResponseErrorConstraint bounds response magnitude directly.
frequencies = np.linspace(-1, 1, 10001)
response = designer.frequency_response(frequencies)
desired = np.exp(
    1j * dispersion * (np.pi * frequencies) ** 2 - 1j * delay * np.pi * frequencies
)
inside = np.abs(frequencies) <= 0.8
outside = np.abs(frequencies) >= 0.8
peak_outside = np.max(np.abs(response[outside]))
print(
    f"Dense-grid peak error in compensation band: {np.max(abs(response[inside] - desired[inside])):.6g}"
)
print(f"Dense-grid peak magnitude outside compensation band: {peak_outside:.8g}")
print(f"Dense-grid overshoot above 1.1: {max(0, peak_outside - magnitude_limit):.3g}")
if peak_outside > magnitude_limit:
    raise RuntimeError(
        "Dense-grid magnitude limit exceeded; refine the constraint grid or safety margin"
    )

fig, axes = plt.subplots(4, 1, figsize=(9, 10), layout="constrained")
axes[0].plot(frequencies, np.abs(response), label="Designed magnitude")
axes[0].plot(
    outside_band,
    np.full(len(outside_band), magnitude_limit),
    "k.",
    markersize=2,
    label="Requested magnitude limit",
)
axes[0].axvspan(-0.8, 0.8, alpha=0.1, color="green", label="Compensation band")
axes[0].set(ylabel="Magnitude", title="Chromatic-dispersion compensation")
axes[0].legend()
axes[1].plot(frequencies[inside], np.abs(response[inside] - desired[inside]))
axes[1].set(xlabel="Frequency / Nyquist", ylabel="Complex-error magnitude")
# Anchor the unwrapped phase at DC, where the target phase is zero.
band_frequencies = frequencies[inside]
phase = np.unwrap(np.angle(response[inside]))
dc = np.argmin(abs(band_frequencies))
phase -= 2 * np.pi * np.rint(phase[dc] / (2 * np.pi))
axes[2].plot(band_frequencies, phase, label="Designed phase")
objective.plot(axes[2], frequency_scale=1, linestyle="--", label="Target phase")
axes[2].set(xlabel="Frequency / Nyquist", ylabel="Phase (rad)")
axes[2].legend()
indices = np.arange(len(coefficients))
axes[3].plot(indices, coefficients.real, "o-", label="Real")
axes[3].plot(indices, coefficients.imag, "s-", label="Imaginary")
axes[3].set(xlabel="Tap index", ylabel="Coefficient")
axes[3].legend()
for ax in axes:
    ax.grid(alpha=0.3)
plt.show()
