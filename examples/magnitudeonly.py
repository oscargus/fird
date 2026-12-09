r"""
====================================
Magnitude-only power-response design
====================================

Design an asymmetric real FIR without a phase target. Piecewise-linear
power targets offer a convex least-squares problem in autocorrelations;
this criterion differs from least squares in magnitude. See
:ref:`Wu et al. <ref-wu1998>`, equation (1.6).
"""

# sphinx_gallery_tags = ["Magnitude-only", "Least squares"]

import matplotlib.pyplot as plt
import numpy as np
import pyomo.environ as pyo

from fird.constraint import PiecewiseLinearMagnitudeBoundsConstraint
from fird.designer import FIRDesigner
from fird.objective import PiecewiseLinearPowerLeastSquaresObjective

# %%
# Interpolate the target in power, with a corner at normalized frequency
# :math:`0.4`. Shared endpoints retain both samples. The magnitude mask is
# specified in amplitude. Unrestricted phase permits any factor; the current
# backend selects a causal minimum-phase factor, as it does in minimum mode.
objective = PiecewiseLinearPowerLeastSquaresObjective(
    [0, 0.4, 0.4, 1], [1, 0.8, 0.8, 0.25], points=101
)
designer = FIRDesigner(
    10,
    objective,
    PiecewiseLinearMagnitudeBoundsConstraint([0, 1], lower=0.4, upper=1.1),
    symmetry="none",
    phase="unrestricted",
    gain=2,
)
assert designer.is_convex()
pyo.assert_optimal_termination(designer.solve())
print(f"Sampled weighted power error: {designer.objective_value:.6g}")
taps = designer.get_impulse_response()

# %%
# Compare normalized power directly against the specified power target.
# Returned taps retain the coefficient gain. The phase plot demonstrates that
# independent real taps need not have linear phase.
frequencies = np.linspace(0, 1, 4001)
response = designer.frequency_response(frequencies)
assert np.min(abs(response)) > 0.4 - 1e-5
assert np.max(abs(response)) < 1.1 + 1e-5

fig, axes = plt.subplots(3, 1, figsize=(8, 8), layout="constrained")
designer.plot_frequency_response(axes[0], frequencies, mode="power", label="Designed")
objective.plot(
    axes[0], frequency_scale=1, markersize=2, linewidth=0.6, label="Target power"
)
axes[0].set(
    xlim=(0, 1), xlabel="Normalized frequency (Nyquist = 1)", ylabel="Normalized power"
)
axes[0].legend()
designer.plot_frequency_response(axes[1], frequencies, mode="phase")
axes[1].set(
    xlim=(0, 1), xlabel="Normalized frequency (Nyquist = 1)", ylabel="Phase (rad)"
)
designer.plot_impulse_response(axes[2])
axes[2].set(xlabel="Tap index", ylabel="Coefficient (gain included)")
for ax in axes:
    ax.grid(True)
plt.show()
