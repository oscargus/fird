"""
========================
Finite wordlength design
========================

It is almost always better to design filters taking the finite wordlength of the coefficients into account compared to rounding the coefficients after design.
"""

# sphinx_gallery_tags = ["Minimax", "Fixed-point"]

import matplotlib.pyplot as plt
import numpy as np
import pyomo.environ as pyo

from fird.designer import FIRDesigner
from fird.objective import PiecewiseLinearObjective
from fird.util import magnitude_response

# %%
# First, design a filter minimizing the approximation error using a filter order of 31 and continuous coefficients as reference.
o = PiecewiseLinearObjective([0, 0.3, 0.5, 1], [1, 1, 0, 0])
continuous = FIRDesigner(31, o)
pyo.assert_optimal_termination(continuous.solve())
h31 = continuous.get_impulse_response()

# %%
# Use the continuous taps as a partial start. The designer rounds them to
# the ten-fractional-bit grid; the solver supplies the error variable and
# can improve the taps rather than treating them as fixed.

fractional_bits = 10
d = FIRDesigner(31, o, fractional_bits=fractional_bits)
pyo.assert_optimal_termination(d.solve(initial_coefficients=h31))

# %%
# Plot the resulting filters, including the rounded version of the continuous design.
#
# As seen, the optimized finite wordlength design is better than the rounded continuous design.

h31_rounded = np.round(h31 * 2**fractional_bits) / 2**fractional_bits

frequencies = np.linspace(0, 1, 1025)

with np.errstate(divide="ignore"):
    rounded_db = 20 * np.log10(magnitude_response(h31_rounded, frequencies))

fig, ax = plt.subplots()
d.plot_frequency_response(ax, frequencies, mode="db", label="Optimized")
ax.plot(frequencies, rounded_db, label="Rounded")
continuous.plot_frequency_response(ax, frequencies, mode="db", label="Continuous")
ax.set_xlim(0, 1)
ax.set(xlabel="Normalized frequency (Nyquist = 1)", ylabel="Magnitude (dB)")
ax.set_ylim(-80, 5)
ax.legend()
axins = ax.inset_axes([0.1, 0.1, 0.3, 0.5])
d.plot_frequency_response(axins, frequencies, mode="db", label="Optimized")
axins.plot(frequencies, rounded_db, label="Rounded")
continuous.plot_frequency_response(axins, frequencies, mode="db", label="Continuous")
o.plot(axins, plot_db=True, desired_line="k--")
axins.set_xlim(0, 0.3)
axins.set_ylim(-0.04, 0.04)
axins.xaxis.label.set_visible(False)
axins.yaxis.label.set_visible(False)
ax.indicate_inset_zoom(axins, edgecolor="black")
plt.show()

# %%
# It is also possible to obtain the coefficients as an APyTypes fixed-point array.

d.get_impulse_response(apytypes=True)

# %%
fig, ax = plt.subplots(layout="constrained")
d.plot_impulse_response(ax)
ax.set_title("Optimized fixed-point taps")
plt.show()
