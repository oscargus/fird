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
from mplsignal import freqz_fir

from fird.designer import FIRDesigner
from fird.objective import PiecewiseLinearObjective

# %%
# First, design a filter minimizing the approximation error using a filter order of 31 and continuous coefficients as reference.
o = PiecewiseLinearObjective([0, 0.3, 0.5, 1], [1, 1, 0, 0])
d = FIRDesigner(31, o)
pyo.assert_optimal_termination(d.solve())
h31 = d.get_impulse_response()

# %%
# Use the continuous taps as a partial start. The designer rounds them to
# the ten-fractional-bit grid; the solver supplies the error variable and
# can improve the taps rather than treating them as fixed.

fractional_bits = 10
d = FIRDesigner(31, o, fractional_bits=fractional_bits)
pyo.assert_optimal_termination(d.solve(initial_coefficients=h31))
h31_q = d.get_impulse_response()

# %%
# Plot the resulting filters, including the rounded version of the continuous design.
#
# As seen, the optimized finite wordlength design is better than the rounded continuous design.

h31_rounded = np.round(h31 * 2**fractional_bits) / 2**fractional_bits

fig, ax = plt.subplots()
freqz_fir(h31_q, freq_unit="fs", fs=2, ax=ax, label="Optimized", style="magnitude")
freqz_fir(h31_rounded, freq_unit="fs", fs=2, ax=ax, label="Rounded", style="magnitude")
freqz_fir(h31, freq_unit="fs", fs=2, ax=ax, label="Continuous", style="magnitude")
ax.set_xlabel("Normalized frequency (Nyquist = 1)")
ax.set_ylim(-80, 5)
ax.legend()
axins = ax.inset_axes([0.1, 0.1, 0.3, 0.5])
freqz_fir(h31_q, freq_unit="fs", fs=2, ax=axins, label="Optimized", style="magnitude")
freqz_fir(
    h31_rounded, freq_unit="fs", fs=2, ax=axins, label="Rounded", style="magnitude"
)
freqz_fir(h31, freq_unit="fs", fs=2, ax=axins, label="Continuous", style="magnitude")
o.plot(axins, frequency_scale=1, plot_db=True, desired_line="k--")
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
