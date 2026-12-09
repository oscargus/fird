r"""
=====================================
Equalizing a nonminimum-phase channel
=====================================

For a fixed channel :math:`C(z)=1-1.25z^{-1}`, a causal stable exact inverse
does not exist. Give an FIR equalizer more decision delay and see how closely
the cascade approximates a delayed impulse. We apply the complex-error
approximation of :ref:`Chen and Parks <ref-complex1987>` to the cascade, not
to an unweighted inverse-channel target.
"""

# sphinx_gallery_tags = ["Complex response", "Minimax", "Equalization"]

import matplotlib.pyplot as plt
import numpy as np
import pyomo.environ as pyo
from scipy.signal import freqz

from fird.designer import FIRDesigner
from fird.objective import ResponseMinimaxObjective

# %%
# The real channel and delayed-impulse target have conjugate symmetry, so
# positive frequencies suffice. Do not impose tap symmetry on the equalizer.
#
# Error versus decision delay
# ---------------------------
# Write :math:`w=z^{-1}` and :math:`a=0.8`. At the channel zero in the
# :math:`w` plane, any FIR equalizer leaves error :math:`E(a)=-a^d` for
# decision delay :math:`d`. By the maximum modulus principle the peak on the
# unit circle cannot be smaller than :math:`a^d`. The polynomial equalizer
#
# .. math::
#
#    Q(w)=\frac{w^d-a^d}{1-1.25w}
#
# attains the bound: the numerator cancels the denominator's zero, leaving a
# polynomial of degree :math:`d-1`. Its cascade is exactly :math:`w^d-a^d`.
# Thus only sample zero differs from the target impulse. The flat residual
# is special to this channel and these delays, not a generic minimax property.
channel = [1, -1.25]
order = 16
samples = np.linspace(0, 1, 121)
grid = np.linspace(0, 1, 4001)
delays = np.arange(1, order + 2)
peak_errors = []
energies = []
for delay in delays:
    objective = ResponseMinimaxObjective(
        samples, np.exp(-1j * np.pi * samples * delay), method="linear"
    )
    designer = FIRDesigner(order, objective, cascade_filter=channel, symmetry="none")
    pyo.assert_optimal_termination(designer.solve())
    taps = designer.get_impulse_response()
    cascade = np.convolve(channel, taps)
    response = freqz(cascade, worN=np.pi * grid)[1]
    residual = response - np.exp(-1j * np.pi * grid * delay)
    np.testing.assert_allclose(residual, -(0.8**delay), atol=1e-7)
    peak_errors.append(np.max(np.abs(residual)))
    energies.append(taps @ taps)

# %%
# Additional delay buys an exponential reduction in error, but increases the
# equalizer's output noise variance for unit-variance white noise at its input.
fig, axes = plt.subplots(3, 1, figsize=(7, 8), layout="constrained")
axes[0].semilogy(delays, 0.8**delays, label="Exact minimum")
axes[0].semilogy(delays, peak_errors, "o", label="Dense-grid measurement")
axes[0].set(xlabel="Decision delay (samples)", ylabel="Peak cascade error")
axes[0].legend()
axes[1].plot(delays, energies, "o-")
axes[1].set(xlabel="Decision delay (samples)", ylabel="Output noise variance")
designer.plot_impulse_response(axes[2])
axes[2].set_title(f"Equalizer at delay {delays[-1]}")
plt.show()
