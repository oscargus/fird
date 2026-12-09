"""
============================================
Minimize the stopband squared-error integral
============================================

Design a lowpass filter with a passband ripple bound of 0.01 and minimum
integrated stopband energy. The passband uses a :class:`~fird.constraint.LinearConstraint`, while the
:class:`~fird.objective.PiecewiseQuadraticObjective` integrates the stopband error analytically without a grid.

The passband has a uniform peak-error bound, as in an equiripple design.
Minimizing stopband energy does not require every passband extremum to have
equal height.
"""

# sphinx_gallery_tags = ["Least squares"]

import matplotlib.pyplot as plt
import numpy as np
import pyomo.environ as pyo
from mplsignal import freqz_fir

from fird.constraint import LinearConstraint
from fird.designer import FIRDesigner
from fird.objective import PiecewiseQuadraticObjective

# %%
# Specify a unity passband up to 0.3 times Nyquist and a stopband from 0.5 to 1.
# Only the passband constraint is sampled. The stopband objective is exactly
# the integral of :math:`\left|H\left(f\right)\right|^2` from 0.5 to 1, with no transition-band penalty.
# As with any sampled LinearConstraint, inspect the response between the
# supplied passband frequencies when strict ripple control is required.
passband_edge = 0.3
stopband_edge = 0.5
ripple = 0.01
passband_frequencies = np.linspace(0, passband_edge, 301)
passband = LinearConstraint(
    passband_frequencies,
    np.ones_like(passband_frequencies),
    np.full_like(passband_frequencies, ripple),
)
stopband = PiecewiseQuadraticObjective([stopband_edge, 1], [0])
designer = FIRDesigner(24, stopband, passband)
pyo.assert_optimal_termination(designer.solve())
impulse_response = designer.get_impulse_response()
print(f"Integrated stopband squared error: {designer.objective_value:.6g}")
print(
    "Stopband RMS magnitude: "
    f"{np.sqrt(designer.objective_value / (1 - stopband_edge)):.6g}"
)

# %%
# Plot the response in decibels and show the uniform passband ripple limits.
fig, ax = plt.subplots(figsize=(8.5, 5))
freqz_fir(impulse_response, freq_unit="fs", fs=2, ax=ax, style="magnitude")
ax.set_xlabel("Normalized frequency (Nyquist = 1)")
stopband.plot(ax, frequency_scale=1, desired_line=None, plot_range=True)
ax.set_ylim(-140, 5)
ax.set_title("Minimum stopband energy with bounded passband ripple")
passband_ax = ax.inset_axes([0.12, 0.2, 0.48, 0.32])
freqz_fir(
    impulse_response,
    freq_unit="fs",
    fs=2,
    ax=passband_ax,
    style="magnitude",
    magnitude_scale="linear",
)
passband.plot(passband_ax, frequency_scale=1)
passband_ax.set_xlim(0, passband_edge)
passband_ax.set_ylim(1 - 1.2 * ripple, 1 + 1.2 * ripple)
passband_ax.set_xlabel("")
passband_ax.set_ylabel("")
passband_ax.set_xticks(
    [0, passband_edge / 2, passband_edge],
    ["0", "0.15", "0.3"],
)
passband_ax.tick_params(labelsize=9)
plt.show()

# %%
fig, ax = plt.subplots(layout="constrained")
designer.plot_impulse_response(ax)
ax.set_title("Minimum stopband energy")
plt.show()
