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

from fird import MagnitudeFormulation, Phase
from fird.designer import FIRDesigner
from fird.objective import PiecewiseLinearMagnitudeMinimaxObjective

# %%
# Band endpoints specify a flat passband and stopband, with an unspecified
# transition. Weights multiply amplitude error. The positive power floor
# :math:`10^{-8}` excludes exact spectral zeros and limits attenuation.
bands = [0, 0.3, 0.55, 1]
objective = PiecewiseLinearMagnitudeMinimaxObjective(
    bands, [1, 1, 0, 0], weights=[1, 5], points=[101, 151]
)
designer = FIRDesigner(
    16,
    objective,
    symmetry="none",
    phase=Phase.MINIMUM,
    magnitude_formulation=MagnitudeFormulation.AUTOCORRELATION,
)
designer.solve(assert_optimal=True)
taps = designer.get_impulse_response()
print(f"Weighted sampled magnitude error: {designer.objective_value:.6g}")
print(f"Largest zero radius: {np.max(np.abs(np.roots(taps))):.6g}")
print(f"Convex optimization: {designer.is_convex()} (quasiconvex bisection)")

# %%
# Check how much the weighted magnitude error grows between design points.
frequencies = np.linspace(0, 1, 8001)
response = designer.frequency_response(frequencies)
passband = frequencies <= bands[1]
stopband = frequencies >= bands[2]
print(f"Dense passband magnitude error: {np.max(abs(abs(response[passband]) - 1)):.6g}")
print(f"Dense stopband magnitude: {np.max(abs(response[stopband])):.6g}")

fig, axes = plt.subplots(3, 1, figsize=(8, 8), layout="constrained")
designer.plot_frequency_response(axes[0], frequencies, mode="db", label="Response")
objective.plot(axes[0], plot_db=True, label="Target")
axes[0].legend(loc="upper right")
axes[0].set(
    xlim=(0, 1),
    xlabel="Normalized frequency (Nyquist = 1)",
    ylabel="Magnitude (dB)",
    ylim=(-90, 2),
)
passband_ax = axes[0].inset_axes([0.08, 0.18, 0.32, 0.43])
designer.plot_frequency_response(passband_ax, frequencies[passband], mode="db")
objective.plot(passband_ax, plot_db=True)
passband_ax.set(xlim=bands[:2], ylim=(-0.3, 0.3), xlabel="", title="Passband (dB)")
passband_ax.grid(True)

designer.plot_frequency_response(axes[1], frequencies[passband], mode="phase")
axes[1].set(
    xlim=(0, 1),
    xlabel="Normalized frequency (Nyquist = 1)",
    ylabel="Passband phase (rad)",
)
designer.plot_impulse_response(axes[2])
for ax in axes:
    ax.grid(True)
plt.show()
