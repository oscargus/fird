r"""
=========================================
Receiver pulse shaping under interference
=========================================

A matched root-raised-cosine (RRC) receiver is a useful reference in white
noise. What if a strong adjacent channel leaks into the receiver instead?
Inspired by :ref:`Sevillano, Velez, and Irizar <ref-sevillano2005>`, this
example keeps the transmitter fixed and trades RRC fidelity for rejection
in a known blocker band. The band, orders, and weighting are illustrative,
not a reproduction of the paper's numerical design.
"""

# sphinx_gallery_tags = ["Least squares", "Pulse shaping"]

import matplotlib.pyplot as plt
import numpy as np
import pyomo.environ as pyo
from scipy.signal import freqz

from fird.designer import FIRDesigner
from fird.objective import (
    PiecewiseQuadraticObjective,
    RootRaisedCosineQuadraticObjective,
)

# %%
# Use two samples per symbol and the same order for both receivers. Design
# the transmitter by fitting a unit-passband RRC, then normalize its energy:
# the matched receiver now gives exactly unit gain at the decision instant.
order = 32
sps = 2
rrc = RootRaisedCosineQuadraticObjective(0.35, sps=sps)
baseline = FIRDesigner(order, rrc)
pyo.assert_optimal_termination(baseline.solve())
prototype = baseline.get_impulse_response()
tx = prototype / np.linalg.norm(prototype)
matched = tx[::-1]

# %%
# The blocker has flat power spectral density over :math:`[0.69,0.87]`
# and its negative-frequency mirror. Its output power is proportional to the
# integral of the squared receiver magnitude over that band. Add this
# integral to the RRC fitting cost with a weight of 1000. Enforce the same
# center decision gain so that attenuation cannot be bought by scaling down
# the entire receiver. The designer gain normalizes the RRC fitting target
# to the passband gain of the energy-normalized prototype.
band = (0.69, 0.87)
leakage = PiecewiseQuadraticObjective(band, [0])
receiver = FIRDesigner(order, rrc + 1000 * leakage, gain=1 / np.linalg.norm(prototype))
center = sum(
    tx[order - n] * receiver.coefficient_components(n)[0] for n in range(order + 1)
)
receiver.problem.constraints.add(center == 1)
pyo.assert_optimal_termination(receiver.solve())
rx = receiver.get_impulse_response()

# %%
# Compare mean blocker power gain on a separate dense band grid, and measure
# residual ISI from the off-center symbol-spaced taps of the TX/RX cascade.
# For independent unit-variance symbols their squared sum is the ISI power.
grid = np.linspace(0, 1, 4097)
blocker_grid = np.linspace(*band, 4097)
fig, axes = plt.subplots(2, 1, layout="constrained")
rrc.plot(axes[0], frequency_scale=1, plot_db=True)
axes[0].lines[0].set_label("Ideal normalized RRC")
leakage.plot(axes[0], frequency_scale=1, desired_line=None, plot_range=True)
axes[0].patches[-1].set_label("Blocker band")
for label, taps in [("Matched", matched), ("Blocker-aware", rx)]:
    response = freqz(taps, worN=np.pi * grid)[1] * np.linalg.norm(prototype)
    axes[0].plot(grid, 20 * np.log10(np.maximum(abs(response), 1e-8)), label=label)
    blocker = freqz(taps, worN=np.pi * blocker_grid)[1]
    power = np.trapezoid(abs(blocker) ** 2, blocker_grid) / (band[1] - band[0])
    pulse = np.convolve(tx, taps)[::sps]
    np.testing.assert_allclose(pulse[order // sps], 1, atol=1e-7)
    isi = np.sum(np.delete(pulse, order // sps) ** 2)
    print(
        f"{label}: mean blocker gain {10 * np.log10(power):.1f} dB, ISI power {isi:.3g}"
    )
axes[0].set(
    xlabel="Normalized frequency (Nyquist = 1)",
    ylabel="Normalized gain (dB)",
    ylim=(-100, 5),
)
axes[0].legend()
axes[1].stem(rx)
axes[1].set(xlabel="Fast-clock sample", ylabel="Blocker-aware RX tap")
plt.show()
