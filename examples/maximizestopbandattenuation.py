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
from mplsignal import freqz_fir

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
h30 = d.get_impulse_response()
fig = freqz_fir(h30, freq_unit="fs", fs=2)
fig.axes[-1].set_xlabel("Normalized frequency (Nyquist = 1)")
c.plot(fig.axes[0], frequency_scale=1, plot_db=True, deviation_line="r--")
o.plot(fig.axes[0], frequency_scale=1, desired_line=None, plot_range=True)
plt.show()

# %%
fig, ax = plt.subplots(layout="constrained")
d.plot_impulse_response(ax)
ax.set_title("Minimum stopband peak")
plt.show()
