r"""
=======================================
Two-stage Nyquist pulse shaping filters
=======================================

:ref:`Eghbali, Saramäki, and Johansson <ref-twostagenyquist>` consider both
the Nyquist response and the multiplication rate of its equal linear-phase
spectral factors. Here the transmitter interpolates first by three and then
by two. The matched receiver reverses those stages and decimates. The two
*rate-changing stages* are not the transmitter and receiver themselves.

This example fits a root-raised-cosine (RRC) target at fixed orders, rather
than reproducing the paper's constrained minimum-cost search. Compare it
with the :ref:`unequal-order pair <sphx_glr_examples_transmitreceive.py>`,
which does not require the receiver to match the transmitter.
"""

# sphinx_gallery_tags = ["Multirate", "Multistage", "Least squares", "Pulse shaping"]

import matplotlib.pyplot as plt
import numpy as np
import pyomo.environ as pyo
from scipy.signal import freqz, upfirdn

from fird.designer import FIRDesigner
from fird.objective import ResponseLeastSquaresObjective

# %%
# At :math:`L` samples per symbol, a unit-energy ideal root pulse has
# passband amplitude :math:`\sqrt{L}`. Its squared magnitude rolls from
# :math:`L` to zero across the raised-cosine transition. Include the causal
# delay in each complex-response fit.
rolloff = 0.35
first_rate, second_rate = 3, 2
rate = first_rate * second_rate
first_order, second_order = 48, 12
full_order = second_rate * first_order + second_order
grid = np.linspace(0, 1, 513)


def root_target(f: np.ndarray, samples_per_symbol: int, order: int) -> np.ndarray:
    """Return a delayed root-raised-cosine frequency response."""
    transition = np.clip((samples_per_symbol * f - 1 + rolloff) / (2 * rolloff), 0, 1)
    amplitude = np.sqrt(samples_per_symbol) * np.cos(np.pi * transition / 2)
    return amplitude * np.exp(-0.5j * np.pi * f * order)


first_target = ResponseLeastSquaresObjective(
    grid, root_target(grid, first_rate, first_order)
)
first = FIRDesigner(first_order, first_target)
pyo.assert_optimal_termination(first.solve())
h1 = first.get_impulse_response()

# %%
# On the final clock the first stage has a zero between adjacent taps.
# Fit the short second stage with this known cascade; it must suppress the
# interpolation image as well as preserve the desired baseband pulse.
# Fit a direct single-stage pulse with the same delay for comparison.
expanded = upfirdn([1.0], h1, up=second_rate)
target = ResponseLeastSquaresObjective(grid, root_target(grid, rate, full_order))
second = FIRDesigner(second_order, target, cascade_filter=expanded)
pyo.assert_optimal_termination(second.solve())
h2 = second.get_impulse_response()
root = np.convolve(expanded, h2)
direct = FIRDesigner(full_order, target)
pyo.assert_optimal_termination(direct.solve())
baseline = direct.get_impulse_response()

# %%
# Count real multiplications per input symbol for a polyphase transmitter,
# skipping inserted zeros but not exploiting coefficient symmetry. Each
# first-stage tap is used once per symbol, each second-stage tap three times.
# The matched decimator has the same count in reverse. Compare the saving
# with the error at the decision instants: an ideal matched pulse has unit
# response at lag zero and vanishes at every other symbol lag.
dense = np.linspace(0, 1, 4097)
fig, (spectrum, decisions) = plt.subplots(2, 1, layout="constrained")
for label, taps, cost in [
    ("Direct", baseline, len(baseline)),
    ("Two-stage", root, len(h1) + first_rate * len(h2)),
]:
    response = freqz(taps, worN=np.pi * dense)[1]
    spectrum.plot(dense, abs(response), label=label)
    pulse = np.correlate(taps, taps, mode="full")
    lags = np.arange(-(full_order // rate), full_order // rate + 1)
    samples = pulse[full_order + rate * lags]
    peak_isi = np.max(abs(samples[lags != 0]))
    print(
        f"{label}: {cost} multiplications/symbol (TX), "
        f"center {pulse[full_order]:.6f}, peak off-center sample {peak_isi:.6f}"
    )
    if label == "Two-stage":
        decisions.stem(lags, samples)
target.plot(spectrum, color="k", markersize=2, label="RRC target")
spectrum.set_xlim(0, 1)
spectrum.set(xlabel="Frequency normalized to final Nyquist", ylabel="Root magnitude")
spectrum.legend()
decisions.set(xlabel="Lag (symbols)", ylabel="Two-stage matched pulse")
plt.show()

# %%
# The long shaping filter runs at the lower rate, while only a short
# image-suppression filter runs at the final rate.
fig, axes = plt.subplots(2, 1, layout="constrained")
for ax, taps, title in zip(
    axes, (h1, h2), ("First stage", "Second stage"), strict=True
):
    ax.stem(taps)
    ax.set(title=title, xlabel="Stage-local sample", ylabel="Tap value")
plt.show()
