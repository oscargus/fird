"""
============================
Sharpening a low-pass filter
============================

Design a short symmetric low-pass prototype, then reduce its passband ripple
and stopband leakage by reusing its coefficients three times. This is the
cubic sharpener of :ref:`ref-kaiser-hamming1977`: it requires no second
optimization, but triples the filter order and group delay.
"""

import matplotlib.pyplot as plt
import numpy as np
import pyomo.environ as pyo

from fird.designer import FIRDesigner
from fird.joint import JointFIRDesigner
from fird.objective import CompoundObjective, PiecewiseLinearObjective
from fird.structures import sharpened_fir

# %%
# Minimize the largest sampled signed-amplitude error across the two bands,
# leaving the transition unconstrained. An even prototype order gives the
# integer group delay needed to align the sharpening branches.
pass_edge, stop_edge = 0.3, 0.5
target = PiecewiseLinearObjective(
    [0, pass_edge, stop_edge, 1], [1, 1, 0, 0], points=101
)
prototype = FIRDesigner(12, target)
pyo.assert_optimal_termination(prototype.solve())

# %%
# Ordinary cascading suppresses stopband leakage but also raises the passband
# amplitude to a power. Instead, the sharpener maps the prototype's signed amplitude
# :math:`A` to :math:`P(A)=3A^2-2A^3`. Its slope vanishes at both zero and
# one, so small amplitude errors in either band become second-order errors.
# Pass the designed taps as a fixed stage; no coefficients remain to fit.
network = sharpened_fir(prototype.get_impulse_response())
filters = JointFIRDesigner(network.filters, CompoundObjective([]))

# %%
# Compare the two responses on a finer grid than the design grid. The left
# panel shows stopband attenuation; the right removes each filter's own delay
# so the residual passband ripple is visible on a linear scale. The printed
# peaks are sampled measurements, not continuous-frequency guarantees.
frequency = np.linspace(0, 1, 5001)
passband = frequency <= pass_edge
stopband = frequency >= stop_edge
fig, (full, zoom) = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
for name, label in [("prototype", "Prototype"), ("total", "Sharpened")]:
    response = filters.frequency_response(name, frequency)
    delay = network.filters[name].group_delay
    amplitude = (response * np.exp(1j * np.pi * frequency * delay)).real
    ripple = np.max(np.abs(amplitude[passband] - 1))
    peak = np.max(np.abs(response[stopband]))
    print(
        f"{label}: delay {delay:g} samples, passband error {ripple:.5f}, stopband peak {peak:.5f}"
    )
    full.plot(frequency, 20 * np.log10(np.maximum(abs(response), 1e-8)), label=label)
    zoom.plot(frequency[passband], amplitude[passband])
target.plot(zoom, frequency_scale=1, plot_db=False, desired_line="k--")
full.set(
    xlabel="Frequency normalized to Nyquist", ylabel="Magnitude (dB)", ylim=(-80, 3)
)
full.legend()
zoom.set(
    xlabel="Frequency normalized to Nyquist",
    ylabel="Signed amplitude",
    xlim=(0, pass_edge),
    ylim=(1 - 0.06, 1 + 0.06),
)
plt.show()

# %%
# The sharpened impulse response is longer but remains symmetric about its
# new group delay.
fig, ax = plt.subplots(layout="constrained")
filters.plot_impulse_response(ax, "total")
ax.set_title("Sharpened low-pass impulse response")
plt.show()
