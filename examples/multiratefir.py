"""
FIR design with an internal slow clock
======================================

Combine a delayed bypass with a correction filtered at half the input rate.
Fit the desired lowpass transfer while penalizing leakage from the other
input spectral copy. This is a sampled approximation, not a
perfect-reconstruction requirement.
"""

# sphinx_gallery_tags = ["Multirate", "Least squares"]

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from fird.multirate import MultirateComponentQuadraticDesigner, MultirateSignal

x = MultirateSignal()
design = MultirateComponentQuadraticDesigner()
taps = [design.coefficient() for _ in range(5)]
slow = x.fir([0.25, 0.5, 0.25]).downsample(2).fir(taps)
path = x.delay(6).fir([0.25]) + slow.upsample(2).fir([0.5, 1, 0.5])

grid = np.linspace(0, 1, 61)
grid = grid[(grid <= 0.35) | (grid >= 0.55)]
target = np.where(grid <= 0.35, np.exp(-6j * np.pi * grid), 0)
design.add_response(path, grid, target)
design.add_response(path, grid, np.zeros_like(grid), alias=1)
print(f"Design-grid sum of squared errors: {design.solve():.6g}")

# %%
# Inspect both transfers on an independent grid. The two impulse responses
# are aligned relative to their input impulses; differences indicate aliasing.
frequencies = np.linspace(0, 1, 1001)
desired, alias = path.alias_responses(frequencies)
fig, axes = plt.subplots(3, 1, layout="constrained")
axes[0].plot(frequencies, abs(desired), label="Desired path")
axes[0].plot(frequencies, abs(alias), label="Alias path")
axes[0].set(
    xlim=(0, 1), xlabel="Normalized frequency (Nyquist = 1)", ylabel="Magnitude"
)
axes[0].legend()
for phase, row in enumerate(path.phase_responses()):
    lags = sorted(row)
    axes[phase + 1].xaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))
    axes[phase + 1].stem(lags, design.tap_values(row[lag] for lag in lags))
    axes[phase + 1].set(xlabel="Lag (input samples)", ylabel=f"Phase {phase}")
plt.show()
