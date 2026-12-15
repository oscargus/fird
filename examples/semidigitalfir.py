"""
=========================================
Semi-digital FIR DAC with integer weights
=========================================

Minimize the number of unit current sources in a semi-digital FIR DAC,
following the magnitude-constrained formulations in Sections 7.1 and 7.2 of
:ref:`Sadeghifar, Gustafsson, and Wikner <ref-sdfir2019>`. Compare fixed and
adapted coefficient gain with integer tap weights, accounting for the DAC
zero-order hold and second-order sigma-delta noise shaping.

This example uses an illustrative flat stopband emission mask, rather than
the communication-standard mask in the paper. It demonstrates the
formulations, and does not reproduce the paper's tables or reported savings.
"""

# sphinx_gallery_tags = ["Fixed-point", "Hardware cost"]

import matplotlib.pyplot as plt
import numpy as np
import pyomo.environ as pyo

from fird.constraint import LinearConstraint
from fird.designer import FIRDesigner
from fird.objective import L1CoefficientsObjective
from fird.util import magnitude_response

# %%
# Frequencies are normalized to Nyquist, so the DAC pulse response is
# :math:`P(f) = \operatorname{sinc}(f/2)`, and
# :math:`|\mathrm{NTF}(f)| = |1 - e^{-j\pi f}|^2`.
# As in the paper's magnitude examples, use OSR = 128 and 0.2 dB passband
# ripple. For this demonstration, choose nominal gain 2**12 and a flat
# -40 dB mask instead of the paper's communication-standard emission mask.
# Here 0.2 dB denotes the total peak-to-peak passband ripple.
filter_order = 12
osr = 128
nominal_gain = 2**12
passband_edge = 1 / osr
stopband_edge = 0.6
passband_ripple_db = 0.2
stopband_level_db = -40
amplitude_ratio = 10 ** (passband_ripple_db / 20)
passband_ripple = (amplitude_ratio - 1) / (amplitude_ratio + 1)
stopband_limit = 10 ** (stopband_level_db / 20)

passband_frequencies = np.linspace(0, passband_edge, 41)
stopband_frequencies = np.linspace(stopband_edge, 1, 401)
passband_pulse = np.sinc(passband_frequencies / 2)
stopband_pulse = np.sinc(stopband_frequencies / 2)
stopband_ntf = (2 * np.sin(np.pi * stopband_frequencies / 2)) ** 2

# %%
# The signal path uses :math:`H_R P`, whereas the shaped-noise path uses
# :math:`H_R |\mathrm{NTF}| P`. Absorb these positive frequency-dependent factors into
# the desired values and deviations instead of using one shared cascade.
# In particular, the NTF must not appear in the signal passband constraint.
passband = LinearConstraint(
    passband_frequencies,
    1 / passband_pulse,
    passband_ripple / passband_pulse,
)
stopband = LinearConstraint(
    stopband_frequencies,
    np.zeros_like(stopband_frequencies),
    stopband_limit / (stopband_ntf * stopband_pulse),
)

# %%
# With fractional_bits=0, each tap is an integer number of unit sources.
# Count the complete impulse response, including both members of each
# symmetric pair, using the default whole_filter=True. Setting
# whole_filter=False would count each independent coefficient once.
# Gain normalizes the response constraints, but does not scale the cost.
# The order is held fixed to isolate the effect of adapting gain.
#
# ``unity_gain=False`` introduces a continuous gain multiplier in
# :math:`\left[\frac{2}{3},\frac{4}{3}\right]`. This is fird's supported
# interval; the paper uses :math:`\left[0.7,1.4\right]`. All response
# bounds remain relative to the adapted gain and the problem remains an MILP.
# Any source-count reduction here depends on this illustrative mask and gain
# interval; it is not the percentage reduction reported in the paper.
designs = []
for label, unity_gain in [("Fixed gain", True), ("Adapted gain", False)]:
    designer = FIRDesigner(
        filter_order,
        L1CoefficientsObjective(whole_filter=True),
        [passband, stopband],
        fractional_bits=0,
        gain=nominal_gain,
        unity_gain=unity_gain,
    )
    pyo.assert_optimal_termination(designer.solve())
    taps = designer.get_impulse_response()
    unit_sources = np.sum(np.abs(taps))
    print(
        f"{label}: gain={designer.gain:.6g}, "
        f"s={designer.gain / nominal_gain:.6g}, "
        f"unit sources={unit_sources:.0f}"
    )
    np.testing.assert_allclose(unit_sources, designer.objective_value)
    designs.append((label, taps, designer.gain))

# %%
# Compare the FIR alone with the noise transfer function (NTF) before
# including the DAC pulse. The second-order NTF suppresses noise near DC
# but amplifies it near Nyquist, where the FIR must provide attenuation.
# The logarithmic frequency axis omits DC, where the NTF is exactly zero.
frequencies = np.geomspace(passband_edge / 10, 1, 20001)
fig, ax = plt.subplots(figsize=(8.5, 4), layout="constrained")
for label, taps, gain in designs:
    fir = magnitude_response(taps, frequencies) / gain
    ax.semilogx(
        frequencies, 20 * np.log10(np.maximum(fir, 1e-12)), label=f"FIR: {label}"
    )
ntf = (2 * np.sin(np.pi * frequencies / 2)) ** 2
ax.semilogx(frequencies, 20 * np.log10(ntf), "k--", label="Second-order NTF")
ax.axvspan(
    frequencies[0], passband_edge, color="tab:green", alpha=0.1, label="Passband"
)
ax.axvspan(stopband_edge, 1, color="tab:red", alpha=0.1, label="Stopband")
ax.set(
    xlim=(frequencies[0], 1),
    xlabel="Normalized frequency (Nyquist = 1)",
    ylabel="Magnitude (dB)",
)
ax.grid(True)
ax.legend()
plt.show()

# %%
# Inspect a denser grid, since sampled constraints alone do not guarantee
# a continuous-frequency mask. Report any between-sample excess explicitly.
# The noise response is a transfer magnitude, not an absolute noise PSD.
check_passband = np.linspace(0, passband_edge, 2001)
check_stopband = np.linspace(stopband_edge, 1, 20001)
fig, axes = plt.subplots(2, 1, figsize=(8.5, 7), layout="constrained")
for label, taps, gain in designs:
    signal = magnitude_response(taps, check_passband) / gain
    signal *= np.sinc(check_passband / 2)
    noise = magnitude_response(taps, check_stopband) / gain
    noise *= np.sinc(check_stopband / 2)
    noise *= (2 * np.sin(np.pi * check_stopband / 2)) ** 2
    passband_excess = max(0.0, np.max(np.abs(signal - 1)) - passband_ripple)
    stopband_excess = max(0.0, np.max(noise) - stopband_limit)
    print(
        f"{label}: dense-grid excess over amplitude bounds: "
        f"passband={passband_excess:.3g}, stopband={stopband_excess:.3g}"
    )
    axes[0].plot(check_passband, 20 * np.log10(signal), label=label)
    axes[1].plot(
        check_stopband,
        20 * np.log10(np.maximum(noise, 1e-12)),
        label=label,
    )

for limit in [1 - passband_ripple, 1 + passband_ripple]:
    axes[0].axhline(20 * np.log10(limit), color="k", linestyle="--")
axes[0].set(
    title="Signal path including DAC pulse (passband)",
    ylabel="Magnitude (dB)",
    xlim=(0, passband_edge),
)
axes[1].axhline(stopband_level_db, color="k", linestyle="--", label="Noise mask")
axes[1].set(
    title="Noise path including NTF and DAC pulse (stopband)",
    xlim=(stopband_edge, 1),
    ylabel="Magnitude (dB)",
    ylim=(-140, stopband_level_db + 10),
)
for ax in axes:
    ax.set(xlabel="Normalized frequency (Nyquist = 1)")
    ax.legend()
    ax.grid(True)
plt.show()

# %%
fig, ax = plt.subplots(layout="constrained")
designer.plot_impulse_response(ax)
ax.set_title("Gain-adapted integer coefficients")
plt.show()
