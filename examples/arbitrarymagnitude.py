"""
=======================================
FIR filter with magnitude from function
=======================================
"""

import math

import matplotlib.pyplot as plt
import numpy as np
from fird.designer import FIRDesigner
from fird.objective import FunctionLinearObjective
from mplsignal import freqz_fir

# %%
# First, design a filter minimizing the approximation error when approximating cos in the range 0 to 0.3:math:`\pi`.
o = FunctionLinearObjective([0, 0.3], lambda f: (1 - math.sin(f * math.pi), 1))
d = FIRDesigner(15, o)
d.solve()
fig, ax = plt.subplots()
r = np.linspace(0, 0.3 * np.pi, 1000)
ax.plot(r, 1 - np.sin(r), label="Reference")
ax.legend()
freqz_fir(
    d.get_impulse_response(), ax=ax, magnitude_scale="linear", style="magnitude"
).show()

# %%
# To avoid that the magnitude becomes large in the band that we do not care about,
# add a constraint

from fird.constraint import PiecewiseLinearConstraint  # noqa: E402

o = FunctionLinearObjective([0, 0.3], lambda f: (1 - math.sin(f * math.pi), 1))
c = PiecewiseLinearConstraint([0.3, 1], [0, 0], [1])
d = FIRDesigner(15, o, c)
d.solve()
fig, ax = plt.subplots()
ax.plot(r, 1 - np.sin(r), label="Reference")
ax.legend()
freqz_fir(
    d.get_impulse_response(), ax=ax, magnitude_scale="linear", style="magnitude"
).show()
