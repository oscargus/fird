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
