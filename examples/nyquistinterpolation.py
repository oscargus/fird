r"""
Fixed-point Nyquist interpolation by three
==========================================

Upsampling inserts two zeros after each input sample. A constant input of one
therefore has mean :math:`\frac{1}{3}` at the higher rate. A low-pass filter
with DC gain three restores the original level while rejecting the spectral
images. Its ideal cutoff is :math:`\frac{1}{3}` of the output Nyquist frequency.

There is a second benefit to choosing three as the gain of a third-band
Nyquist filter: its center tap is exactly one, rather than
:math:`\frac{1}{3}`, which cannot be represented exactly on a binary
fixed-point grid. Every third tap on either side is zero. Consequently,
one output phase copies the input exactly, apart from delay, and needs
no multipliers. Only the two intermediate samples require interpolation.
"""

# sphinx_gallery_tags = ["Multirate", "Fixed-point", "Minimax", "Time-domain constraints"]

import matplotlib.pyplot as plt
import numpy as np
import pyomo.environ as pyo
from scipy.signal import freqz

from fird.constraint import LinearConstraint, NyquistConstraint
from fird.designer import FIRDesigner
from fird.objective import PiecewiseLinearObjective

# %%
# The designer normalizes frequency specifications by its gain, so the
# passband target is one, not three. Enforce that target exactly at DC.
# Elsewhere, minimize the largest absolute zero-phase amplitude error on the
# sampled passband and stopband, leaving the transition unconstrained.
# Optimize the taps directly on the six-fractional-bit grid rather than
# rounding a continuous solution.
factor = 3
order = 24
pass_edge, stop_edge = 0.25, 2 / factor - 0.25
objective = PiecewiseLinearObjective(
    [0, pass_edge, stop_edge, 1], [1, 1, 0, 0], points=101
)
designer = FIRDesigner(
    order,
    objective,
    [NyquistConstraint(factor), LinearConstraint([0], [1], [0])],
    gain=factor,
    fractional_bits=6,
)
pyo.assert_optimal_termination(designer.solve())
taps = designer.get_impulse_response()
lags = np.arange(order + 1) - order // 2
copy_phase = lags % factor == 0
np.testing.assert_allclose(taps[copy_phase], lags[copy_phase] == 0, atol=1e-8)
np.testing.assert_allclose(taps.sum(), factor)

# %%
# Remove the linear-phase delay to compare the realized taps with the zero-phase amplitude
# target. The dense-grid error is a numerical check, not a bound between
# samples.
f = np.unique(np.r_[np.linspace(0, 1, 8193), pass_edge, stop_edge])
_, response = freqz(taps, worN=f, fs=2)
amplitude = (response * np.exp(1j * np.pi * f * order / 2)).real / factor
peak = max(
    abs(amplitude[f <= pass_edge] - 1).max(), abs(amplitude[f >= stop_edge]).max()
)
print(f"Design-grid peak error: {designer.objective_value:.6f}")
print(f"Dense-grid peak error:  {peak:.6f}")

fig, ax = plt.subplots(layout="constrained")
designer.plot_frequency_response(
    ax, f, mode="signed", reference_delay=order / 2, label="Fixed-point design"
)
objective.plot(ax, zero_phase=True, desired_line="k--")
ax.set_xlim(0, 1)
ax.set(xlabel="Frequency (output Nyquist = 1)", ylabel="Zero-phase amplitude / 3")
ax.legend()
plt.show()

# %%
# Center the impulse response on the delay so the copy phase is easy to see.
fig, ax = plt.subplots(layout="constrained")
designer.plot_impulse_response(ax, x_shift=-order // 2)
ax.set(xlabel="Output samples relative to filter delay", ylabel="Tap value")
plt.show()
