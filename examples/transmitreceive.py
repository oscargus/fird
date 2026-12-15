r"""
==========================================
Unequal-order transmit and receive filters
==========================================

Upsample symbols by two, filter at the transmitter, filter at the receiver,
and downsample by two. With an ideal channel and correct timing, zero
intersymbol interference (ISI) requires a unit center sample and zero
symbol-spaced neighbors in the *cascade*, not in either filter alone.
Compare with the :ref:`raised-cosine example <sphx_glr_examples_raisedcosine.py>`:
two ideal root-raised-cosine (RRC) responses multiply to a raised cosine (RC),
but independently truncating them changes the decision samples.
Here we compare two ways to obtain the same finite stage lengths: truncate
each ideal RRC independently, or fit the two stages to the ideal RC cascade
by alternating least squares.
For equal matched factors with multirate stages, see the
:ref:`two-stage Nyquist example <sphx_glr_examples_twostagenyquist.py>`.
For a fixed transmitter in the presence of a strong adjacent channel, see the
:ref:`receiver interference example <sphx_glr_examples_interferencerrc.py>`.
"""

# sphinx_gallery_tags = ["Multirate", "Least squares", "Joint design", "Pulse shaping"]

import matplotlib.pyplot as plt
import numpy as np
import pyomo.environ as pyo
from scipy.signal import freqz, upfirdn

from fird.constraint import LinearConstraint
from fird.designer import FIRDesigner
from fird.objective import RaisedCosineLeastSquaresObjective

# %%
# Fix the TX and RX orders at 12 and 20. Both pairs have the same delay,
# rolloff, and hardware budget. With two samples per symbol, an RC spectrum
# of height two has a center tap of one. Give each stage DC gain
# :math:`\sqrt{2}` to remove the arbitrary reciprocal scaling of the stages.
tx_order, rx_order = 12, 20
delay = (tx_order + rx_order) // 2
rolloff = 0.35

objective = RaisedCosineLeastSquaresObjective(
    rolloff, np.linspace(0, 1, 129), delay=delay, amplitude=2
)
stage_dc = LinearConstraint([0], [np.sqrt(2)], [0])


def truncated_rrc(order: int) -> np.ndarray:
    """Center-truncate a densely sampled inverse transform of the RRC spectrum."""
    grid = np.linspace(0, 1, 8193)
    periodic = np.fft.irfft(np.sqrt(abs(objective.target_response(grid))))
    taps = periodic[np.arange(-order // 2, order // 2 + 1)]
    return taps * np.sqrt(2) / taps.sum()


tx_ref, rx_ref = truncated_rrc(tx_order), truncated_rrc(rx_order)


def fit_stage(order: int, other: np.ndarray) -> np.ndarray:
    """Fit one symmetric stage to the delayed RC target with its partner fixed."""
    designer = FIRDesigner(
        order, objective, designed_constraints=stage_dc, cascade_filter=other
    )
    pyo.assert_optimal_termination(designer.solve())
    return designer.get_impulse_response()


# %%
# Fitting the cascade is bilinear in the two tap vectors but least squares
# in either one alone. Start from the comparison pair and alternate six
# times. This optimizes both filters but does not certify a global optimum.
# The criterion is noiseless pulse fidelity, not receiver SNR or a TX mask.
tx, rx = tx_ref, rx_ref
for _ in range(6):
    tx = fit_stage(tx_order, rx)
    rx = fit_stage(rx_order, tx)

# %%
# Compare the fast-clock responses and run a burst through both rate changes.
# Slice decisions at the total group delay and keep the same gain for both
# designs (no post-hoc amplitude correction). The largest off-center
# symbol-spaced tap measures interference from a single neighboring symbol.
grid = np.linspace(0, 1, 4097)
symbols = np.random.default_rng(42).choice([-1, 1], size=64)
fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
for label, transmit, receive in [
    ("Truncated RRC", tx_ref, rx_ref),
    ("Optimized", tx, rx),
]:
    pulse = np.convolve(transmit, receive)
    amplitude = (
        freqz(pulse, worN=np.pi * grid)[1] * np.exp(1j * np.pi * grid * delay)
    ).real
    transmitted = upfirdn(transmit, symbols, up=2)
    received = upfirdn(receive, transmitted, down=2)
    symbol_pulse = pulse[::2]
    np.testing.assert_allclose(received, np.convolve(symbols, symbol_pulse), atol=1e-10)
    decisions = received[delay // 2 : delay // 2 + len(symbols)]
    isi = np.max(abs(np.delete(symbol_pulse, delay // 2)))
    rms = np.sqrt(np.mean((decisions - symbols) ** 2))
    print(
        f"{label}: center {pulse[delay]:.5f}, peak ISI {isi:.5f}, RMS decision error {rms:.5f}"
    )
    axes[0, 0].plot(grid, amplitude, label=label)
    axes[0, 1].plot(grid, amplitude - abs(objective.target_response(grid)), label=label)
objective.plot(axes[0, 0], color="k", markersize=2, label="Ideal RC")
axes[0, 0].set_xlim(0, 1)
axes[0, 0].set(
    xlabel="Normalized fast-clock frequency", ylabel="Cascade zero-phase amplitude"
)
axes[0, 0].legend()
axes[0, 1].set_xlim(0, 1)
axes[0, 1].set(xlabel="Normalized fast-clock frequency", ylabel="Error from ideal RC")
axes[0, 1].legend()
for ax, taps, title in [
    (axes[1, 0], tx, "Optimized transmitter"),
    (axes[1, 1], rx, "Optimized receiver"),
]:
    ax.stem(taps)
    ax.set(title=title, xlabel="Fast-clock sample", ylabel="Tap value")
plt.show()
