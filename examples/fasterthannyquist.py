r"""
Faster-than-Nyquist signaling with a finite pulse
=================================================

:ref:`Mazo <ref-mazo1975>` compared binary sequences by the distance
between their transmitted waveforms (equations (11) and (15)), not by the largest individual ISI
sample. Shorten the symbol interval without changing the transmitter or its
matched receiver. Compare the ideal sinc experiment with a realizable,
optimized root-raised-cosine (RRC) pair. The RRC uses excess bandwidth;
it is not a reproduction of the sinc bandwidth or the Mazo limit.
"""

# sphinx_gallery_tags = ["Pulse shaping"]

from itertools import product

import matplotlib.pyplot as plt
import numpy as np
import pyomo.environ as pyo
from scipy.linalg import toeplitz

from fird.designer import FIRDesigner
from fird.objective import RootRaisedCosineLinearObjective

# %%
# For binary symbols of opposite signs, half the difference sequence has
# entries in :math:`\{-1,0,1\}`. Its squared waveform distance relative to a
# single-symbol error is :math:`e^\mathsf{T} G e`, where :math:`G` is the
# Gram matrix of shifted unit-energy pulses. Enumerate *all* events spanning
# up to eight symbols: fix the first entry positive by sign symmetry and
# allow trailing zeros for shorter events.
length = 8
events = np.array([(1, *tail) for tail in product((-1, 0, 1), repeat=length - 1)])
sps = 20
design = FIRDesigner(8 * sps, RootRaisedCosineLinearObjective(0.25, sps, points=601))
pyo.assert_optimal_termination(design.solve())
tx = design.get_impulse_response()
tx /= np.linalg.norm(tx)
matched = np.convolve(tx, tx[::-1])
positive_lags = matched[tx.size - 1 :]
steps = np.arange(11, sps + 1)
event_lags = np.arange(length)

# %%
# An ideal unit-energy sinc pulse has sinc autocorrelation. For the finite
# FIR, read the same lags from its actual matched cascade. Measure nearest
# neighbor ISI separately from the minimum distance over the event set.
# A finite search yields an upper bound on the unrestricted minimum.
fig, axes = plt.subplots(3, 1, figsize=(8, 8), layout="constrained")
for label in ["Ideal sinc", "Optimized RRC"]:
    distances = []
    neighbor_isi = []
    for step in steps:
        if label == "Ideal sinc":
            row = np.sinc(event_lags * step / sps)
        else:
            row = positive_lags[event_lags * step]
        gram = toeplitz(row)
        squared = np.sum((events @ gram) * events, axis=1)
        distances.append(squared.min())
        neighbor_isi.append(abs(row[1]))
        if label == "Optimized RRC":
            # Independently synthesize the closest event and measure its energy.
            impulses = np.zeros((length - 1) * step + 1)
            impulses[::step] = events[np.argmin(squared)]
            difference = np.convolve(impulses, tx)
            np.testing.assert_allclose(difference @ difference, distances[-1])
    axes[0].plot(steps / sps, neighbor_isi, "o-", label=label)
    axes[1].plot(steps / sps, distances, "o-", label=label)
    if label == "Ideal sinc":
        np.testing.assert_allclose(distances[-1], 1)
axes[0].set(ylabel="Nearest-neighbor ISI amplitude")
axes[1].set(ylabel="Normalized squared distance")
for ax in axes[:2]:
    ax.set_xlabel("Symbol interval / nominal interval")
    ax.legend()
axes[2].stem((np.arange(tx.size) - (tx.size - 1) / 2) / sps, tx)
axes[2].set(xlabel="Time (nominal symbol periods)", ylabel="Finite TX pulse")
plt.show()
