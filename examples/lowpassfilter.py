"""
============================
Simple lowpass filter design
============================
"""

# sphinx_gallery_tags = ["Minimax"]

import matplotlib.pyplot as plt
from mplsignal import freqz_fir

from fird.designer import FIRDesigner
from fird.objective import PiecewiseLinearObjective

# %%
# First, design a filter minimizing the approximation error using a filter order of 30.
o = PiecewiseLinearObjective([0, 0.3, 0.5, 1], [1, 1, 0, 0])
d = FIRDesigner(30, o)
d.solve()
h30 = d.get_impulse_response()
fig = freqz_fir(h30, freq_unit="fs", fs=2)
fig.axes[-1].set_xlabel("Normalized frequency (Nyquist = 1)")
o.plot(fig.axes[0], frequency_scale=1, plot_db=True, plot_range=True)
plt.show()

# %%
# Increase the filter order to 31.
d = FIRDesigner(31, o)
d.solve()
h31 = d.get_impulse_response()
fig = freqz_fir(h31, freq_unit="fs", fs=2)
fig.axes[-1].set_xlabel("Normalized frequency (Nyquist = 1)")
o.plot(fig.axes[0], frequency_scale=1, plot_db=True, plot_range=True)
plt.show()

# %%
fig, ax = plt.subplots(layout="constrained")
d.plot_impulse_response(ax)
ax.set_title("Order-31 lowpass filter")
plt.show()
