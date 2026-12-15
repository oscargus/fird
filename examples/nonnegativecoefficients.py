"""
=========================
Non-negative coefficients
=========================

To illustrate how bounds can be put on coefficients,
a filter without negative coefficients is designed.
"""

# sphinx_gallery_tags = ["Coefficient bounds"]

import matplotlib.pyplot as plt

from fird.bound import Bound
from fird.designer import FIRDesigner
from fird.objective import PiecewiseLinearObjective

o = PiecewiseLinearObjective([0, 0.2, 0.5, 1], [1, 1, 0, 0], [1, 10])
c = Bound(lower=0)
d = FIRDesigner(21, o, bounds=c)
d.solve()
fig, ax = plt.subplots(2, 1, layout="constrained")
d.plot_frequency_response(ax=ax[0], mode="db")
ax[0].set_ylim(-100, 5)
ax[0].set_xlim(0, 1)
ax[0].set(xlabel="Normalized frequency (Nyquist = 1)", ylabel="Magnitude (dB)")
o.plot(ax[0], plot_db=True, plot_range=True)
d.plot_impulse_response(ax[1])
plt.show()

# %%
# This given quite bad results, but for narrow-band filters it can
# be possible to get decent results.

o = PiecewiseLinearObjective([0, 0.05, 0.3, 1], [1, 1, 0, 0], [1, 10])
c = Bound(lower=0)
d = FIRDesigner(21, o, bounds=c)
d.solve()
fig, ax = plt.subplots(2, 1, layout="constrained")
d.plot_frequency_response(ax=ax[0], mode="db")
ax[0].set_ylim(-100, 5)
ax[0].set_xlim(0, 1)
ax[0].set(xlabel="Normalized frequency (Nyquist = 1)", ylabel="Magnitude (dB)")
o.plot(ax[0], plot_db=True, plot_range=True)
d.plot_impulse_response(ax[1])
plt.show()
