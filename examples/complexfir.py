r"""
================================
General complex-coefficient FIR
================================

Design a one-sided bandpass filter with independently optimized complex taps.
The positive-frequency passband has a delayed unit target,
:math:`D(f)=\exp(-j\pi f\tau)`, while negative frequencies are suppressed.
Such a response cannot be obtained with real taps, which would require
:math:`H(-f)=H(f)^*`.

For constrained complex least-squares and minimax design, see
:ref:`Liang et al. <ref-complex2006>`, equations (4)-(5). This example uses a
quadratic least-squares objective and a conservative polygon approximation of
the circular stopband bounds.
"""

import matplotlib.pyplot as plt
import numpy as np
import pyomo.environ as pyo

from fird.constraint import ResponseErrorConstraint
from fird.designer import FIRDesigner
from fird.objective import ResponseLeastSquaresObjective

# %%
# Every tap has independently optimized real and imaginary parts. Transition
# bands are left unspecified. The circular stopband magnitude constraint is
# conservatively approximated by a 16-sided inscribed polygon, leaving a QP
# with linear constraints that can use HiGHS.
filter_order = 32
delay = filter_order / 2
passband = np.linspace(0.2, 0.6, 121)
stopband = np.r_[np.linspace(-1, 0.05, 161), np.linspace(0.75, 1, 61)]
frequencies = np.r_[stopband, passband]
desired = np.r_[np.zeros(len(stopband)), np.exp(-1j * np.pi * passband * delay)]
weights = np.r_[np.full(len(stopband), 5.0), np.ones(len(passband))]

objective = ResponseLeastSquaresObjective(frequencies, desired, weights)
limit = ResponseErrorConstraint(stopband, 0, 0.03, method="linear")
designer = FIRDesigner(
    filter_order,
    objective,
    limit,
    coefficient_domain="complex",
    symmetry="none",
)
pyo.assert_optimal_termination(designer.solve())
coefficients = designer.get_impulse_response()
print(f"Sampled weighted squared error: {designer.objective_value:.6g}")

# %%
# Specifications apply at the design points. A separate dense grid checks both
# the positive-frequency passband and the negative-frequency rejection.
validation = np.linspace(-1, 1, 8001)
response = designer.frequency_response(validation)
pass_mask = (validation >= 0.2) & (validation <= 0.6)
stop_mask = (validation <= 0.05) | (validation >= 0.75)
pass_target = np.exp(-1j * np.pi * validation[pass_mask] * delay)
print(
    f"Dense-grid passband peak error: {np.max(abs(response[pass_mask] - pass_target)):.6g}"
)
print(f"Dense-grid stopband peak magnitude: {np.max(abs(response[stop_mask])):.6g}")

fig, axes = plt.subplots(3, 1, figsize=(9, 8), layout="constrained")
axes[0].plot(validation, np.abs(response))
objective.plot(axes[0], frequency_scale=1, markersize=3, label="Target magnitude")
axes[0].plot(
    stopband,
    limit.error_bounds / limit.weights,
    "k.",
    markersize=2,
    label="Sampled stopband limit",
)
axes[0].set(
    xlabel="Frequency / Nyquist",
    ylabel="Magnitude",
    title="One-sided complex FIR bandpass",
)
axes[0].legend()
axes[1].plot(
    validation[pass_mask],
    np.angle(
        response[pass_mask] * np.exp(1j * np.pi * validation[pass_mask] * delay),
        deg=True,
    ),
)
axes[1].set(xlabel="Frequency / Nyquist", ylabel="Phase error (degrees)", ylim=(-1, 1))
taps = np.arange(len(coefficients))
axes[2].stem(
    taps - 0.15, coefficients.real, linefmt="C0-", markerfmt="C0o", label="Real"
)
axes[2].stem(
    taps + 0.15, coefficients.imag, linefmt="C1-", markerfmt="C1s", label="Imaginary"
)
axes[2].set(xlabel="Tap index", ylabel="Coefficient")
axes[2].legend()
for ax in axes:
    ax.grid(alpha=0.3)
plt.show()
