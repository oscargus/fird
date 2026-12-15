"""
=============================
Maximize stopband attenuation
=============================

Often one wants to maximize the stopband attenuation of a filter subject to a given passband ripple and filter order.
This can be done by minimizing the approximation error in the stopband subject to a constraint on the passband ripple.
This example shows how to do this.
"""

# sphinx_gallery_tags = ["Minimax"]

import matplotlib.pyplot as plt

from fird.constraint import PiecewiseLinearConstraint
from fird.designer import FIRDesigner
from fird.objective import PiecewiseLinearObjective

# %%
# Create a constraint for the passband ripple of maximum 0.01 and an objective to minimize the approximation error in the stopband.
# First, design a filter minimizing the approximation error using a filter order of 30.
c = PiecewiseLinearConstraint([0, 0.3], [1, 1], [0.01])
o = PiecewiseLinearObjective([0.5, 1], [0, 0])
d = FIRDesigner(31, o, c)
d.solve()
fig, (mag_ax, phase_ax) = plt.subplots(2, 1, sharex=True, layout="constrained")
d.plot_frequency_response(mag_ax, mode="db")
mag_ax.set_ylabel("Magnitude (dB)")
mag_ax.set_ylim(-100, 5)
d.plot_frequency_response(phase_ax, mode="phase")
phase_ax.set_ylabel("Phase (rad)")
phase_ax.set_xlim(0, 1)
phase_ax.set_xlabel("Normalized frequency (Nyquist = 1)")
c.plot(mag_ax, plot_db=True, deviation_line="r--")
o.plot(mag_ax, desired_line=None, plot_range=True)
plt.show()

# %%
fig, ax = plt.subplots(layout="constrained")
d.plot_impulse_response(ax)
ax.set_title("Minimum stopband peak")
plt.show()
