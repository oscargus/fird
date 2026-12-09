r"""
Nyquist pulse design for a microwave emission mask
==================================================

Can a transmitter limit its out-of-channel power while its matched receiver
has zero intersymbol interference (ISI)? :ref:`Samueli <ref-samueli1991>`
designs Nyquist filters for digital microwave radio masks, including
nonnegative responses that can be split into matched pairs. Here we design
the matched cascade in one sampled linear program, rather than using the
paper's iterative linear-equation algorithm. The channel parameters and order
below illustrate the method; they are not reported values from the paper.
"""

# sphinx_gallery_tags = ["Pulse shaping", "Time-domain constraints", "Minimax", "Joint design"]

import matplotlib.pyplot as plt
import numpy as np
import pyomo.environ as pyo
from scipy.integrate import cumulative_trapezoid
from scipy.signal import minimum_phase

from fird.constraint import FunctionLinearConstraint, NyquistConstraint
from fird.designer import FIRDesigner
from fird.objective import PiecewiseLinearObjective
from fird.util import magnitude_response

# %%
# Use the above-15-GHz digital modulation mask in
# :ref:`47 CFR § 101.111(a)(2)(ii) <ref-fcc-microwave-mask>`. Between 50 and
# 250 percent offset from the carrier, the required attenuation in a 1 MHz
# measurement band, relative to total mean power, is
#
# .. math::
#
#    A(P)=\min\left(56,\max\left(11,11+0.4(P-50)+10\log_{10} B\right)\right).
#
# Here :math:`B` is authorized bandwidth in MHz and :math:`P` is the offset
# as a percentage of that bandwidth. Use the relative limit without the
# absolute-power relaxation. Model only the digital baseband to Nyquist,
# not DAC images or a complete RF compliance test.
bandwidth = 30.0  # MHz
symbol_rate = 20.0  # Mbaud
sps = 4
nyquist = symbol_rate * sps / 2  # MHz
measurement_bw = 1.0  # MHz
order = 48  # matched cascade order
center = order // 2
pass_edge = 7.0 / nyquist


def attenuation(offset: float) -> float:
    """Return the relative mask attenuation in dB at a carrier offset in MHz."""
    percent = 100 * offset / bandwidth
    return float(np.clip(11 + 0.4 * (percent - 50) + 10 * np.log10(bandwidth), 11, 56))


# %%
# For independent symbols and a unit-energy transmit pulse, the normalized
# cascade response :math:`C(f)=\frac{|H_{\rm TX}(f)|^2}{L}`, with :math:`L`
# samples per symbol, is the transmit power density multiplied by the symbol
# rate (density expressed relative to total power). To bound power integrated
# over a measurement band, bound the density everywhere in it by the allowed
# power divided by its width. Use the strictest mask of any band containing
# each frequency. This pointwise design is conservative relative to integration.
floor = 1e-5
mask_start = (bandwidth - measurement_bw) / (2 * nyquist)


def limits(frequency: float) -> tuple[float, float]:
    """Return the midpoint and half-width of the allowed cascade response."""
    offset = nyquist * frequency
    upper = 1.0
    if frequency >= mask_start:
        strictest_center = offset + measurement_bw / 2
        upper = (
            symbol_rate / measurement_bw * 10 ** (-attenuation(strictest_center) / 10)
        )
    return (upper + floor) / 2, (upper - floor) / 2


# %%
# Require a positive cascade spectrum on the design grid so it can be
# factored. Include the mask onset explicitly. The Nyquist constraint fixes
# the central correlation sample to one and its symbol-spaced neighbors to
# zero. Among pulses satisfying both constraints, minimize peak passband droop.
mask = FunctionLinearConstraint(
    [0, mask_start, mask_start, 1], limits, points=[501, 1001]
)
passband = PiecewiseLinearObjective([0, pass_edge], [1, 1], points=201)
design = FIRDesigner(order, passband, [mask, NyquistConstraint(sps)], gain=sps)
pyo.assert_optimal_termination(design.solve())
correlation = design.get_impulse_response()
tx = minimum_phase(correlation, n_fft=65536)
rx = tx[::-1]
cascade = np.convolve(tx, rx)
lags = np.arange(order + 1) - center
np.testing.assert_allclose(cascade, correlation, atol=1e-7)
np.testing.assert_allclose(
    cascade[lags % sps == 0], lags[lags % sps == 0] == 0, atol=1e-7
)

# %%
# Check the realized transmitter, not just the optimization variables.
# Integrate its two-sided power density over sliding 1 MHz bands on an
# independent grid. Report the worst margin for bands lying inside the
# modeled spectrum; this numerical check is not a continuous certificate.
offsets = np.linspace(0, nyquist, 32769)
power = magnitude_response(tx, offsets / nyquist) ** 2 / sps
integral = cumulative_trapezoid(power / symbol_rate, offsets, initial=0)
half_width = measurement_bw / 2
centers = np.linspace(bandwidth / 2, nyquist - half_width, 4097)
measured = np.interp(centers + half_width, offsets, integral) - np.interp(
    centers - half_width, offsets, integral
)
mask_db = -np.array([attenuation(offset) for offset in centers])
measured_db = 10 * np.log10(measured)
margin = np.min(mask_db - measured_db)
print(f"Worst dense-grid measurement-band margin: {margin:.3f} dB")
assert margin >= 0

fig, axes = plt.subplots(3, 1, figsize=(8, 8), layout="constrained")
mask.plot(axes[0], frequency_scale=nyquist, desired_line=None, deviation_line="r:")
axes[0].lines[0].set_label("Design bounds")
passband.plot(axes[0], frequency_scale=nyquist, label="Passband target")
design.plot_frequency_response(
    ax=axes[0], frequencies=offsets, fs=2 * nyquist, label="Designed matched cascade"
)
# The cascade, its target, and its bounds represent power, not amplitude.
for line in axes[0].lines:
    line.set_ydata(10 * np.log10(line.get_ydata()))
axes[0].relim()
axes[0].autoscale_view()
axes[0].set(xlabel="Carrier offset (MHz)", ylabel="Normalized power density (dB)")
axes[1].plot(centers, mask_db, label="1 MHz mask")
axes[1].plot(centers, measured_db, label="Realized TX")
axes[1].set(xlabel="Measurement-band center offset (MHz)", ylabel="Power / total (dB)")
design.plot_impulse_response(
    ax=axes[2], x_shift=-center, label="Designed matched cascade"
)
axes[2].plot(
    lags[lags % sps == 0], cascade[lags % sps == 0], "C1s", label="Decision samples"
)
axes[2].set(xlabel="Lag (samples)", ylabel="Pulse coefficient")
for ax in axes:
    ax.legend()
plt.show()
