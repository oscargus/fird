r"""
====================================
Magnitude-only power-response design
====================================

Design an asymmetric real FIR without a phase target. Piecewise-linear
power targets offer a convex least-squares problem in autocorrelations;
this criterion differs from least squares in magnitude. See
:ref:`Wu et al. <ref-wu1998>`, equation (1.6).
"""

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
designer = FIRDesigner(
    10,
    PiecewiseLinearPowerLeastSquaresObjective(
        [0, 0.4, 0.4, 1], [1, 0.8, 0.8, 0.25], points=101
    ),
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
# Compare normalized magnitude against the square root of the power target.
# Returned taps retain the coefficient gain. The phase plot demonstrates that
# independent real taps need not have linear phase.
frequencies = np.linspace(0, 1, 4001)
power_target = np.interp(frequencies, [0, 0.4, 1], [1, 0.8, 0.25])
response = designer.frequency_response(frequencies)
assert np.min(abs(response)) > 0.4 - 1e-5
assert np.max(abs(response)) < 1.1 + 1e-5

fig, axes = plt.subplots(3, 1, figsize=(8, 8), layout="constrained")
axes[0].plot(frequencies, abs(response), label="Designed")
axes[0].plot(frequencies, np.sqrt(power_target), "--", label="Target magnitude")
axes[0].set(xlabel="Frequency / Nyquist", ylabel="Normalized magnitude")
axes[0].legend()
axes[1].plot(frequencies, np.unwrap(np.angle(response)))
axes[1].set(xlabel="Frequency / Nyquist", ylabel="Phase (rad)")
axes[2].stem(np.arange(len(taps)), taps)
axes[2].set(xlabel="Tap index", ylabel="Coefficient (gain included)")
for ax in axes:
    ax.grid(True)
plt.show()
