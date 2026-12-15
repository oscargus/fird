"""
========================================
Savitzky-Golay smoothing with a stopband
========================================

A centered :ref:`Savitzky-Golay smoother <ref-savgol1964>` reproduces local
polynomials while minimizing output variance for white input noise. Compare
the classical cubic smoother with a design that also limits stopband amplitude.
"""

# sphinx_gallery_tags = ["Time-domain constraints"]

import matplotlib.pyplot as plt
import numpy as np
import pyomo.environ as pyo
from scipy.signal import savgol_coeffs

from fird.constraint import (
    FlatnessConstraint,
    LinearConstraint,
    PiecewiseLinearConstraint,
)
from fird.designer import FIRDesigner
from fird.objective import L2CoefficientsObjective

# %%
# Unity DC gain and zero derivatives of the centered response through degree
# three reproduce constants, slopes, quadratics, and cubics at the center.
# For unit-variance white noise the output variance is the sum of squared taps.
# The stopband mask is an extension, not part of the classical construction.
length = 15
degree = 3
moments = [LinearConstraint([0], [1], [0]), FlatnessConstraint(0, order=degree)]
stopband = PiecewiseLinearConstraint([0.45, 1], [0, 0], [0.04], points=201)
grid = np.linspace(0, 1, 4001)
fig, axes = plt.subplots(2, 1, layout="constrained")
for label, solver, constraints in [
    ("Classical", "highs", moments),
    ("Stopband-limited", "scip_direct", [*moments, stopband]),
]:
    designer = FIRDesigner(length - 1, L2CoefficientsObjective(), constraints)
    # Use SCIP for the densely sampled QP; keep the original mask and grid.
    pyo.assert_optimal_termination(designer.solve(solver))
    taps = designer.get_impulse_response()
    if label == "Classical":
        np.testing.assert_allclose(taps, savgol_coeffs(length, degree), atol=1e-7)
    else:
        design_samples = np.linspace(0.45, 1, 201)
        assert (
            np.max(np.abs(designer.frequency_response(design_samples))) <= 0.04 + 1e-6
        )
    centered = np.arange(length) - length // 2
    for power in range(degree + 1):
        np.testing.assert_allclose(taps @ centered**power, int(power == 0), atol=1e-7)
    peak = np.max(np.abs(designer.frequency_response(grid[grid >= 0.45])))
    print(
        f"{label}: output variance {taps @ taps:.5f}; dense-grid stopband peak {peak:.5f}"
    )
    designer.plot_frequency_response(axes[0], grid, label=label)

stopband.plot(axes[0], desired_line=None)
axes[0].set_xlim(0, 1)
axes[0].set(xlabel="Normalized frequency (Nyquist = 1)", ylabel="Magnitude")
axes[0].legend()
designer.plot_impulse_response(axes[1])
axes[1].set_title("Stopband-limited smoother")
plt.show()
