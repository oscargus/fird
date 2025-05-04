"""
=========================
Multi-stage interpolation
=========================

Design a two-stage interpolation with a total interpolation factor of four.
"""

import matplotlib.pyplot as plt
import numpy as np
from mplsignal import freqz_fir

from fird.constraint import PiecewiseLinearConstraint
from fird.designer import FIRDesigner
from fird.objective import PiecewiseLinearObjective
from fird.util import insert_zeros

# %%
# Obtimize stopband attentation, while keeping passband ripple below 0.01
total_objective = PiecewiseLinearObjective([0.3, 0.7, 0.8, 1], [0, 0, 0, 0], [1, 1])
total_constraint = PiecewiseLinearConstraint([0, 0.2], [1, 1], [0.01])

# %%
# Design first stage filter, keep passband ripple to half
firststage_objective = PiecewiseLinearObjective([0.6, 1], [0, 0], [1])
firststage_constraint = PiecewiseLinearConstraint([0, 0.4], [1, 1], [0.01 / 2])
firststage_designer = FIRDesigner(31, firststage_objective, firststage_constraint)
firststage_designer.solve()
h1 = firststage_designer.get_impulse_response()
upsampled_h1 = insert_zeros(h1, 1)

fig, ax = plt.subplots()
freqz_fir(h1, ax=ax, style="magnitude")
fig.show()

# %%
# Design second stage filter subject to the first
secondstage_designer = FIRDesigner(
    17, total_objective, total_constraint, cascade_filter=upsampled_h1
)
secondstage_designer.solve()
h2 = secondstage_designer.get_impulse_response()

fig, ax = plt.subplots()
freqz_fir(upsampled_h1, ax=ax, style="magnitude")
freqz_fir(h2, ax=ax, style="magnitude")
freqz_fir(np.convolve(upsampled_h1, h2), ax=ax, style="magnitude")
fig.show()

# %%
# Now redesign the first stage subject to the second stage

firststage_redesigner = FIRDesigner(
    31, total_objective, total_constraint, cascade_filter=h2, period=2
)
firststage_redesigner.solve()
h1_new = firststage_redesigner.get_impulse_response()
upsampled_h1_new = insert_zeros(h1_new, 1)

fig, ax = plt.subplots()
freqz_fir(h1_new, ax=ax, style="magnitude")
fig.show()

# %%
# Leading to an improved total response.

fig, ax = plt.subplots()
freqz_fir(upsampled_h1_new, ax=ax, style="magnitude")
freqz_fir(h2, ax=ax, style="magnitude")
freqz_fir(np.convolve(upsampled_h1_new, h2), ax=ax, style="magnitude")
fig.show()
