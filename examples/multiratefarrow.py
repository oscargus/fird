"""
Adjustable fractional delay on a half-rate clock
================================================

Split the even and odd input samples onto two half-rate paths. Apply the
same adjustable FIR to both and interleave their outputs. The shared filter
acts on every other full-rate sample, so the two relative impulse responses
agree for every setting. This topology has no alias transfer, but its sparse
full-rate impulse response limits the useful approximation band.
"""

# sphinx_gallery_tags = ["Farrow", "Multirate", "Complex response", "Least squares", "Fractional delay"]

import matplotlib.pyplot as plt
import numpy as np
import pyomo.environ as pyo
from matplotlib.ticker import MaxNLocator

from fird.multirate import MultirateSignal

model = pyo.ConcreteModel()
model.h = pyo.Var(range(3), range(5))
branches = [[model.h[p, n] for n in range(5)] for p in range(3)]
x = MultirateSignal()
even, odd = x.downsample(2), x.downsample(2, phase=1)


def adjustable_path(delta: float) -> MultirateSignal:
    """Build the full-rate path for a setting measured in input samples."""
    mu = delta / 2
    return even.farrow(branches, mu).upsample(2) + odd.farrow(branches, mu).upsample(
        2, phase=1
    )


# %%
# A nominal delay of two slow samples is four input samples. Minimize
# complex response error across settings using a single set of subfilters.
loss = 0
for delta in np.linspace(-0.5, 0.5, 5):
    path = adjustable_path(delta)
    for f in np.linspace(0, 0.35, 25):
        real, imag = path.alias_components(f)
        target = np.exp(-1j * np.pi * f * (4 + delta))
        loss += (real - target.real) ** 2 + (imag - target.imag) ** 2
model.error = pyo.Objective(expr=loss)
pyo.assert_optimal_termination(pyo.SolverFactory("highs").solve(model))

# %%
# Inspect the signal flow at a setting between design points. Both half-rate
# Farrow paths use the same subfilter coefficients.
delta = 0.375
path = adjustable_path(delta)
path  # noqa: B018 -- display the signal-flow diagram in the gallery

# %%
# Compare with the full-rate target and check the other spectral copy separately.
frequencies = np.linspace(0, 0.35, 501)
desired, alias = path.alias_responses(frequencies)
target = np.exp(-1j * np.pi * frequencies * (4 + delta))
print(f"Dense-grid peak error: {np.max(abs(desired - target)):.3g}")
print(f"Dense-grid peak alias: {np.max(abs(alias)):.3g}")
row = path.phase_responses()[0]
lags = np.arange(max(row) + 1)
fig, axes = plt.subplots(2, 1, layout="constrained")
axes[0].plot(frequencies, abs(desired - target))
axes[0].set(
    xlim=(frequencies[0], frequencies[-1]),
    xlabel="Normalized frequency (input Nyquist = 1)",
    ylabel="Complex-error magnitude",
)
axes[1].xaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))
axes[1].stem(lags, [pyo.value(row.get(n, 0)) for n in lags])
axes[1].set(xlabel="Lag (input samples)", ylabel="Impulse response")
plt.show()
