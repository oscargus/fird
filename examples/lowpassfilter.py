"""
============================
Simple lowpass filter design
============================
"""

# sphinx_gallery_tags = ["Minimax"]

import matplotlib.pyplot as plt

from fird.designer import FIRDesigner
from fird.objective import PiecewiseLinearObjective

# %%
# First, design a filter minimizing the approximation error using a filter order of 30.
o = PiecewiseLinearObjective([0, 0.3, 0.5, 1], [1, 1, 0, 0])
d = FIRDesigner(30, o)
d.solve()
fig, (mag_ax, phase_ax) = plt.subplots(2, 1, sharex=True, layout="constrained")
d.plot_frequency_response(mag_ax, mode="db")
mag_ax.set_ylabel("Magnitude (dB)")
d.plot_frequency_response(phase_ax, mode="phase")
phase_ax.set_ylabel("Phase (rad)")
phase_ax.set_xlim(0, 1)
phase_ax.set_xlabel("Normalized frequency (Nyquist = 1)")
o.plot(mag_ax, plot_db=True, plot_range=True)
plt.show()

# %%
# Increase the filter order to 31.
d = FIRDesigner(31, o)
d.solve()
fig, (mag_ax, phase_ax) = plt.subplots(2, 1, sharex=True, layout="constrained")
d.plot_frequency_response(mag_ax, mode="db")
mag_ax.set_ylabel("Magnitude (dB)")
d.plot_frequency_response(phase_ax, mode="phase")
phase_ax.set_ylabel("Phase (rad)")
phase_ax.set_xlim(0, 1)
phase_ax.set_xlabel("Normalized frequency (Nyquist = 1)")
o.plot(mag_ax, plot_db=True, plot_range=True)
plt.show()

# %%
fig, ax = plt.subplots(layout="constrained")
d.plot_impulse_response(ax)
ax.set_title("Order-31 lowpass filter")
plt.show()
