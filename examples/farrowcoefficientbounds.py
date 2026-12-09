"""
======================================
Farrow coefficient bounds by subfilter
======================================

Compute the feasible range of every local tap in three unequal Farrow
subfilters. :meth:`~fird.bound.FarrowBound.plot` uses separate colors and
optional horizontal separation to distinguish overlapping branch intervals.
"""

# sphinx_gallery_tags = ["Farrow", "Coefficient bounds"]

import matplotlib.pyplot as plt
import numpy as np

from fird.bound import FarrowBound, FarrowBoundSolver
from fird.farrow import FarrowDCConstraint, FarrowMinimaxConstraint

# %%
# Align the branch centers at tap two. The response constraint's linear
# polygon approximation keeps all endpoint optimizations linear.
solver = FarrowBoundSolver(
    [5, 3, 3],
    [
        FarrowDCConstraint(),
        FarrowMinimaxConstraint(
            [0, 0.3, 0.6],
            [-0.5, 0, 0.5],
            0.25,
            method="linear",
            projection_count=16,
        ),
    ],
    bounds=FarrowBound(lower=-2, upper=2),
    tap_offsets=[0, 1, 1],
    symmetry="alternating",
)
solver.solve()
bounds = solver.to_bound()

# %%
# The exported bounds remember physical tap offsets. x_offset controls only
# the visual spacing: zero aligns branches, while 0.18 separates them around
# each physical tap. The values and branch lengths are identical in both views.
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
for ax, spacing, title in zip(
    axes, [0, 0.18], ["Aligned intervals", "Separated intervals"], strict=True
):
    bounds.plot(ax, x_offset=spacing, linewidth=3, alpha=0.8)
    ax.axhline(0, color="0.5", linewidth=0.8)
    ax.set(
        xlabel="Physical tap index",
        ylabel="Coefficient value",
        title=title,
        xticks=np.arange(5),
    )
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="lower left")
fig.show()
