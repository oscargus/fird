"""
===========================
Raised cosine filter design
===========================

Design raised cosine and root raised cosine filters with a rolloff of 0.3,
minimizing either the peak error or the integrated squared error.
"""

# sphinx_gallery_tags = ["Least squares", "Minimax", "Pulse shaping"]

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
from mplsignal import freqz_fir

from fird.designer import FIRDesigner
from fird.objective import RaisedCosineLinearObjective

o = RaisedCosineLinearObjective(0.3)
d = FIRDesigner(22, o)
d.solve()
h = d.get_impulse_response()
fig, ax = plt.subplots()
o.plot(ax, frequency_scale=1, label="Desired")
freqz_fir(h, freq_unit="fs", fs=2, ax=ax, magnitude_scale="linear", style="magnitude")
ax.set_xlabel("Normalized frequency (Nyquist = 1)")
ax.legend()
plt.show()

# %%
# Display the impulse response. As expected every other coefficient is close to zero and the middle coefficient is close to 0.5.
print(h)
fig, ax = plt.subplots()
d.plot_impulse_response(ax)
plt.show()

# %%
# To make the coefficients exactly as expected, add a
# :class:`~fird.constraint.NyquistConstraint`.

from fird.constraint import NyquistConstraint  # noqa: E402

c = NyquistConstraint(2)
d = FIRDesigner(22, o, c)
d.solve()
h = d.get_impulse_response()
fig, ax = plt.subplots()
o.plot(ax, frequency_scale=1, label="Desired")
freqz_fir(h, freq_unit="fs", fs=2, ax=ax, magnitude_scale="linear", style="magnitude")
ax.set_xlabel("Normalized frequency (Nyquist = 1)")
ax.legend()
plt.show()

# %%
# Now, the every other coefficient is exactly zero.
print(h)
fig, ax = plt.subplots()
d.plot_impulse_response(ax)
plt.show()

# %%
# It is also possible to design root raised cosine filters

from fird.objective import RootRaisedCosineLinearObjective  # noqa: E402

o = RootRaisedCosineLinearObjective(0.3)
d = FIRDesigner(12, o)
d.solve()
h = d.get_impulse_response()
fig, ax = plt.subplots()
o.plot(ax, frequency_scale=1, label="Desired")
freqz_fir(h, freq_unit="fs", fs=2, ax=ax, magnitude_scale="linear", style="magnitude")
ax.set_xlabel("Normalized frequency (Nyquist = 1)")
ax.legend()
plt.show()

# %%
# Here, the filter is not a Nyquist filter, but the convolution with itself should be.

fig, ax = plt.subplots(2, 1)
d.plot_impulse_response(ax[0], label="Root-raised cosine")
ax[0].legend()
ax[1].xaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))
ax[1].stem(np.convolve(h, h), label="Convolved with itself")
ax[1].legend()
plt.show()

# %%
# Quadratically minimized raised cosine error
# -------------------------------------------
# :class:`~fird.objective.RaisedCosineQuadraticObjective` minimizes the
# integrated squared amplitude error over :math:`\left[0,1\right]`.
# The target is integrated analytically, without a frequency grid. Use the
# same rolloff and filter order as above to compare with the minimax design.

from fird.objective import RaisedCosineQuadraticObjective  # noqa: E402

o = RaisedCosineQuadraticObjective(0.3)
d = FIRDesigner(22, o)
d.solve()
h = d.get_impulse_response()
print(f"Raised cosine integrated squared error: {d.objective_value:.6g}")
fig, ax = plt.subplots(2, 1)
o.plot(ax[0], frequency_scale=1, label="Desired")
freqz_fir(
    h, freq_unit="fs", fs=2, ax=ax[0], magnitude_scale="linear", style="magnitude"
)
ax[0].set_xlabel("Normalized frequency (Nyquist = 1)")
ax[0].legend()
d.plot_impulse_response(ax[1])
fig.tight_layout()
plt.show()

# %%
# The same quadratic objective can be combined with a
# :class:`~fird.constraint.NyquistConstraint` to enforce the zero coefficients
# and center coefficient exactly while minimizing the remaining squared error.

c = NyquistConstraint(2)
d = FIRDesigner(22, o, c)
d.solve()
h = d.get_impulse_response()
print(f"Nyquist raised cosine integrated squared error: {d.objective_value:.6g}")
fig, ax = plt.subplots(2, 1)
o.plot(ax[0], frequency_scale=1, label="Desired")
freqz_fir(
    h, freq_unit="fs", fs=2, ax=ax[0], magnitude_scale="linear", style="magnitude"
)
ax[0].set_xlabel("Normalized frequency (Nyquist = 1)")
ax[0].legend()
d.plot_impulse_response(ax[1])
fig.tight_layout()
plt.show()

# %%
# Quadratically minimized root raised cosine error
# ------------------------------------------------
# :class:`~fird.objective.RootRaisedCosineQuadraticObjective` analytically
# integrates the squared error against the root raised cosine amplitude.
# As above, inspect the self-convolution: it approximates a Nyquist pulse,
# but exact Nyquist coefficients are not imposed by this objective.

from fird.objective import RootRaisedCosineQuadraticObjective  # noqa: E402

o = RootRaisedCosineQuadraticObjective(0.3)
d = FIRDesigner(12, o)
d.solve()
h = d.get_impulse_response()
print(f"Root raised cosine integrated squared error: {d.objective_value:.6g}")
fig, ax = plt.subplots()
o.plot(ax, frequency_scale=1, label="Desired")
freqz_fir(h, freq_unit="fs", fs=2, ax=ax, magnitude_scale="linear", style="magnitude")
ax.set_xlabel("Normalized frequency (Nyquist = 1)")
ax.legend()
plt.show()

fig, ax = plt.subplots(2, 1)
d.plot_impulse_response(ax[0], label="Root-raised cosine (least squares)")
ax[0].legend()
ax[1].xaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))
ax[1].stem(np.convolve(h, h), label="Convolved with itself")
ax[1].legend()
fig.tight_layout()
plt.show()
