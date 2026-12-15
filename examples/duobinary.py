"""
=================================
Duobinary partial-response pulses
=================================

Instead of eliminating all interference between symbols, prescribe exactly
one neighboring symbol's contribution. Following the prescribed-tap approach
of :ref:`Liang et al. <ref-nyquist1985>`, minimize stopband leakage with the
remaining taps. This is a partial-response design, not a Nyquist pulse.
"""

# sphinx_gallery_tags = ["Time-domain constraints", "Minimax", "Pulse shaping"]

import matplotlib.pyplot as plt
import numpy as np
import pyomo.environ as pyo

from fird.designer import FIRDesigner
from fird.objective import PiecewiseLinearObjective

# %%
# With four samples per symbol, prescribe two unit samples four taps apart.
# They straddle the symmetry center, so only the first half of the symbol
# instants need constraints. All other symbol-spaced taps must be zero.
order = 28
spacing = 4
first_peak = 12
objective = PiecewiseLinearObjective([0.32, 1], [0, 0], points=250)
designer = FIRDesigner(order, objective)
for n in range(0, order // 2 + 1, spacing):
    real, _ = designer.coefficient_components(n)
    designer.problem.constraints.add(real == int(n == first_peak))
pyo.assert_optimal_termination(designer.solve())
taps = designer.get_impulse_response()
grid = np.linspace(0, 1, 4097)
peak = np.max(np.abs(designer.frequency_response(grid[grid >= 0.32])))
print(f"Dense-grid stopband peak: {peak:.5g}")

# %%
# At decision instants the received value is :math:`a_k+a_{k-1}`. Include
# the first and last decisions by treating symbols outside the burst as zero.
symbols = np.array([1, 1, -1, 1, -1, -1])
upsampled = np.zeros(1 + spacing * (len(symbols) - 1))
upsampled[::spacing] = symbols
received = np.convolve(upsampled, taps)
instants = first_peak + spacing * np.arange(len(symbols) + 1)
expected = np.convolve(symbols, [1, 1])
np.testing.assert_allclose(received[instants], expected, atol=1e-8)

fig, axes = plt.subplots(3, 1, figsize=(7, 8), layout="constrained")
designer.plot_frequency_response(axes[0], grid)
objective.plot(axes[0])
axes[0].set_xlim(0, 1)
axes[0].set(xlabel="Normalized frequency (Nyquist = 1)", ylabel="Magnitude")
designer.plot_impulse_response(axes[1])
axes[2].plot(received, label="Pulse-shaped sequence")
axes[2].plot(instants, expected, "o", label="Expected decisions")
axes[2].set(xlabel="Sample", ylabel="Amplitude")
axes[2].legend()
plt.show()
