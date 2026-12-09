r"""
============================
Minimum-phase lowpass design
============================

Specify only magnitude and recover real minimum-phase taps. Following
:ref:`Wu et al. <ref-wu1998>`, equations (1.5)-(1.6), the designer optimizes
autocorrelations before spectral factorization. The target phase is not
prescribed, and the resulting phase need not be linear.
"""

# sphinx_gallery_tags = ["Magnitude-only", "Minimax"]

import matplotlib.pyplot as plt
import numpy as np
import pyomo.environ as pyo

from fird.constraint import PiecewiseLinearMagnitudeBoundsConstraint
from fird.designer import FIRDesigner
from fird.objective import PiecewiseLinearMagnitudeMinimaxObjective

# %%
# Band endpoints specify a flat passband and stopband, with an unspecified
# transition. Weights multiply amplitude error. The positive power floor
# :math:`10^{-8}` excludes exact spectral zeros and limits attenuation.
bands = [0, 0.3, 0.55, 1]
mask = PiecewiseLinearMagnitudeBoundsConstraint(
    bands, lower=[0.97, 0.97, 0, 0], upper=[1.03, 1.03, 0.02, 0.02], points=[101, 151]
)
designer = FIRDesigner(
    16,
    PiecewiseLinearMagnitudeMinimaxObjective(
        bands, [1, 1, 0, 0], weights=[1, 5], points=[101, 151]
    ),
    mask,
    symmetry="none",
    phase="minimum",
)
pyo.assert_optimal_termination(designer.solve())
taps = designer.get_impulse_response()
print(f"Weighted sampled magnitude error: {designer.objective_value:.6g}")
print(f"Largest zero radius: {np.max(np.abs(np.roots(taps))):.6g}")
print(f"Convex optimization: {designer.is_convex()} (quasiconvex bisection)")

# %%
# Independently check the recovered filter between design points. This dense
# check is not a continuous-frequency mask certificate. Figure creation,
# formatting and display stay in this block for Sphinx Gallery.
frequencies = np.linspace(0, 1, 8001)
response = designer.frequency_response(frequencies)
passband = frequencies <= 0.3
stopband = frequencies >= 0.55
print(f"Dense passband magnitude error: {np.max(abs(abs(response[passband]) - 1)):.6g}")
print(f"Dense stopband magnitude: {np.max(abs(response[stopband])):.6g}")
assert np.max(abs(abs(response[passband]) - 1)) < 0.031
assert np.max(abs(response[stopband])) < 0.021

fig, axes = plt.subplots(3, 1, figsize=(8, 8), layout="constrained")
axes[0].plot(frequencies, 20 * np.log10(np.maximum(abs(response), 1e-8)))
mask.plot(axes[0], frequency_scale=1, plot_db=True, markersize=2)
axes[0].legend()
axes[0].set(
    xlim=(0, 1),
    xlabel="Normalized frequency (Nyquist = 1)",
    ylabel="Magnitude (dB)",
    ylim=(-90, 2),
)
axes[1].plot(frequencies[passband], np.unwrap(np.angle(response[passband])))
axes[1].set(
    xlim=(0, 1),
    xlabel="Normalized frequency (Nyquist = 1)",
    ylabel="Passband phase (rad)",
)
designer.plot_impulse_response(axes[2])
for ax in axes:
    ax.grid(True)
plt.show()
