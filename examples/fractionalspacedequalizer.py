r"""
Fractionally spaced receiver equalization
=========================================

Why does receiver clock phase matter more for a symbol-spaced equalizer?
As in :ref:`Ungerboeck <ref-ungerboeck1976>`, compare equalizer spacings
at different sampling phases. This finite, known-channel experiment fits
each receiver directly; it does not simulate adaptive clock recovery.
"""

# sphinx_gallery_tags = ["Multirate", "Least squares", "Equalization"]

import matplotlib.pyplot as plt
import numpy as np
import pyomo.environ as pyo

from fird.designer import FIRDesigner
from fird.objective import RootRaisedCosineLinearObjective

# %%
# Use a fine grid to represent sixteen possible clock phases. The channel
# adds a delayed echo to a fixed, unit-energy, optimized RRC transmitter.
# Independent symbols have unit variance. At the receiver sampling instants
# assume independent white noise with variance 0.01 per sample.
sps = 16
objective = RootRaisedCosineLinearObjective(0.35, sps=sps, points=513)
designer = FIRDesigner(8 * sps, objective)
pyo.assert_optimal_termination(designer.solve())
tx = designer.get_impulse_response()
tx /= np.linalg.norm(tx)
echo = np.zeros(13)
echo[[0, -1]] = [1, 0.65]
channel = np.convolve(tx, echo)
variance = 0.01

# %%
# Both equalizers span six symbols; the half-symbol receiver includes every
# observation used by the symbol-spaced one. For each phase, build the matrix
# whose columns give the symbol-spaced channel response at successive taps.
# With target impulse :math:`d`, minimize
# :math:`\left\|Ah-d\right\|_2^2+\sigma^2\left\|h\right\|_2^2`.
# The first term includes gain error and residual ISI; the second is filtered
# noise. Rows cover the entire finite cascade, including its tails.
delay = 7
phases = np.arange(sps)
fig, axes = plt.subplots(2, 1, figsize=(8, 6), layout="constrained")
errors = []
for step, label in [(sps, "Symbol spaced"), (sps // 2, "Half-symbol spaced")]:
    offsets = np.arange(0, 6 * sps + 1, step)
    symbols = np.arange((len(channel) - 1 + offsets[-1]) // sps + 1)
    target = (symbols == delay).astype(float)
    mse = []
    for phase in phases:
        sample = symbols[:, None] * sps + phase - offsets
        matrix = np.interp(sample, np.arange(channel.size), channel, left=0, right=0)
        system = np.vstack([matrix, np.sqrt(variance) * np.eye(len(offsets))])
        rhs = np.r_[target, np.zeros(len(offsets))]
        taps = np.linalg.lstsq(system, rhs, rcond=None)[0]
        mse.append(
            np.linalg.norm(matrix @ taps - target) ** 2 + variance * (taps @ taps)
        )
        if phase == sps // 2:
            color = "C0" if step == sps else "C1"
            axes[1].stem(
                offsets / sps,
                taps,
                linefmt=color + "-",
                markerfmt=color + "o",
                label=label,
            )
    axes[0].plot(
        phases / sps, 10 * np.log10(mse), "o-", label=f"{label} ({len(offsets)} taps)"
    )
    errors.append(mse)
np.testing.assert_array_less(errors[1], np.asarray(errors[0]) + 1e-12)
axes[0].set(xlabel="Sampling phase (symbols)", ylabel="Decision MSE (dB)")
axes[1].set(xlabel="Tap delay (symbols)", ylabel="RX taps at half-symbol phase")
for ax in axes:
    ax.legend()
plt.show()
