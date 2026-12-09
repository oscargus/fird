r"""
Orthogonal finite matched pulses
================================

A filter matched to a transmit pulse maximizes signal-to-noise ratio in white
noise, but need not eliminate intersymbol interference (ISI). Following the
ideal-channel orthogonality condition (9a) of :ref:`Davidson et al. <ref-davidson2000>`,
design the *autocorrelation* first. At two samples per symbol, require
:math:`r[2k]=\delta[k]`. These are linear constraints on the matched cascade,
not on the individual transmitter taps. Unlike the paper's semidefinite
program, this example uses a sampled linear program and checks the factor.
"""

# sphinx_gallery_tags = ["Time-domain constraints", "Pulse shaping"]

import matplotlib.pyplot as plt
import numpy as np
import pyomo.environ as pyo
from scipy.signal import freqz, minimum_phase

from fird.constraint import NyquistConstraint, PiecewiseLinearConstraint
from fird.designer import FIRDesigner
from fird.objective import PiecewiseLinearObjective, RootRaisedCosineLinearObjective

# %%
# Minimize peak stopband power. In gain-normalized units the ideal passband
# height is one. Leave a small positive margin at the sampled frequencies:
# a signed Nyquist response that becomes negative cannot be a power spectrum.
order = 15
rolloff = 0.35
edge = (1 + rolloff) / 2
stopband = PiecewiseLinearObjective([edge, 1], [0, 0], points=201)
mask = PiecewiseLinearConstraint([0, 1], [0.5, 0.5], [0.4999], points=1001)
design = FIRDesigner(2 * order, stopband, [NyquistConstraint(2), mask], gain=2)
pyo.assert_optimal_termination(design.solve())
correlation = design.get_impulse_response()
tx = minimum_phase(correlation, n_fft=65536)
rx = tx[::-1]
cascade = np.convolve(tx, rx)
np.testing.assert_allclose(cascade, correlation, atol=1e-7)
lags = np.arange(-order, order + 1)
np.testing.assert_allclose(
    cascade[lags % 2 == 0], (lags[lags % 2 == 0] == 0), atol=1e-7
)

# %%
# Compare with a center-truncated RRC and a sampled minimax RRC. All three
# transmitters have sixteen taps and unit energy; each uses its own matched
# receiver. The RRC fit optimizes amplitude error, not decision-sample ISI.
rrc = RootRaisedCosineLinearObjective(rolloff)
baseline = FIRDesigner(order, rrc)
pyo.assert_optimal_termination(baseline.solve())
optimized = baseline.get_impulse_response()
t = (np.arange(order + 1) - order / 2) / 2
truncated = (
    np.sin(np.pi * (1 - rolloff) * t)
    + 4 * rolloff * t * np.cos(np.pi * (1 + rolloff) * t)
) / (np.pi * t * (1 - (4 * rolloff * t) ** 2))

grid = np.linspace(0, 1, 8193)
fig, axes = plt.subplots(3, 1, figsize=(8, 8), layout="constrained")
stopband.plot(axes[0], frequency_scale=1, desired_line=None, plot_range=True)
for label, taps in [
    ("Truncated RRC", truncated / np.linalg.norm(truncated)),
    ("Optimized RRC", optimized / np.linalg.norm(optimized)),
    ("Orthogonal", tx),
]:
    power = abs(freqz(taps, worN=np.pi * grid)[1]) ** 2
    axes[0].plot(grid, 10 * np.log10(np.maximum(power / 2, 1e-12)), label=label)
    pulse = np.correlate(taps, taps, mode="full")
    isi = np.max(abs(pulse[(lags != 0) & (lags % 2 == 0)]))
    print(
        f"{label}: peak decision ISI {isi:.3g}, dense stopband power {power[grid >= edge].max():.3g}"
    )
axes[0].set(
    xlabel="Normalized frequency (Nyquist = 1)", ylabel="Power / 2 (dB)", ylim=(-90, 3)
)
axes[0].legend()
axes[1].stem(tx, label="TX")
axes[1].stem(
    np.arange(rx.size) + 0.15, rx, linefmt="C1-", markerfmt="C1s", label="Matched RX"
)
axes[1].set(xlabel="Tap index (RX offset for visibility)", ylabel="Coefficient")
axes[1].legend()
axes[2].stem(lags, cascade)
axes[2].plot(lags[lags % 2 == 0], cascade[lags % 2 == 0], "C1s", label="Decisions")
axes[2].set(xlabel="Lag (samples)", ylabel="Matched cascade")
axes[2].legend()
plt.show()
