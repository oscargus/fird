"""
===========================
Raised cosine filter design
===========================

Design a raised cosine filter with a rolloff of 0.3.
"""

import matplotlib.pyplot as plt
from fird.designer import FIRDesigner
from fird.objective import RaisedCosineLinearObjective
from mplsignal import freqz_fir

o = RaisedCosineLinearObjective(0.3)
d = FIRDesigner(23, o)
d.solve()
h = d.get_impulse_response()
freqz_fir(h).show()

# %%
# Display the impulse response. As expected every other coefficient is close to zero and the middle coefficient is close to 0.5.
print(h)
fig, ax = plt.subplots()
ax.stem(range(-11, 12), h)
fig.show()

# %%
# To make the coefficients exactly as expected, add a :class:`NyquistConstraint`

from fird.constraint import NyquistConstraint  # noqa: E402

c = NyquistConstraint(2)
d = FIRDesigner(23, o, c)
d.solve()
h = d.get_impulse_response()
fig, ax = plt.subplots(2, 1)
freqz_fir(h, ax=ax).show()

# %%
# Now, the every other coefficient is exactly zero.
print(h)
fig, ax = plt.subplots()
ax.stem(range(-11, 12), h)
fig.show()

# %%
# It is also possible to design root raised cosine filters

from fird.objective import RootRaisedCosineLinearObjective  # noqa: E402

o = RootRaisedCosineLinearObjective(0.3)
d = FIRDesigner(13, o)
d.solve()
h = d.get_impulse_response()
fig, ax = plt.subplots(2, 1)
freqz_fir(h, ax=ax).show()

# %%
# Here, the filter is not a Nyquist filter, but the convolution with itself should be.

import numpy as np  # noqa: E402

fig, ax = plt.subplots(2, 1)
ax[0].stem(h, label="Root-raised cosine")
ax[0].legend()
ax[1].stem(np.convolve(h, h), label="Convolved with itself")
ax[1].legend()
fig.show()
