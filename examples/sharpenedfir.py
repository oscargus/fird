"""
============================
Sharpening a low-pass filter
============================

Design a minimax low-pass prototype, then apply the cubic sharpener of
:ref:`ref-kaiser-hamming1977`. Compare that sequential design with a joint
redesign that fits the final response while retaining one shared tap bank.
"""

# sphinx_gallery_tags = ["Multistage", "Minimax", "Joint design"]

import matplotlib.pyplot as plt
import numpy as np
import pyomo.environ as pyo
from matplotlib.ticker import MaxNLocator

from fird.bound import Bound
from fird.designer import FIRDesigner
from fird.joint import FIRCoefficients, FIRView, JointFIRDesigner
from fird.objective import CompoundObjective, PiecewiseLinearObjective
from fird.structures import sharpened_fir

# %%
# Minimize the largest weighted zero-phase amplitude error at the design points,
# weighting stopband errors three times as strongly as passband errors.
# Leave the transition unconstrained. An even prototype order gives the
# integer group delay needed to align the sharpening branches.
pass_edge, stop_edge = 0.25, 0.65
target = PiecewiseLinearObjective(
    [0, pass_edge, stop_edge, 1], [1, 1, 0, 0], weights=[1, 3], points=31
)
order = 6
prototype = FIRDesigner(order, target)
pyo.assert_optimal_termination(prototype.solve())

# %%
# Ordinary cascading suppresses stopband leakage but also raises the passband
# amplitude to a power. Instead, the sharpener maps the prototype's zero-phase amplitude
# :math:`A` to :math:`P(A)=3A^2-2A^3`. Its slope vanishes at both zero and
# one, so small amplitude errors in either band become second-order errors.
# Pass the designed taps as a fixed stage; no coefficients remain to fit.
taps = prototype.get_impulse_response()
fixed = sharpened_fir(taps)
sequential = JointFIRDesigner(fixed.filters, CompoundObjective([]))

# %%
# Build the same structure with a tunable prototype. The diagram shows the
# repeated filter and the delayed bypass used to form its complement.
network = sharpened_fir(FIRView(FIRCoefficients(order), name="proto"))
network.total  # noqa: B018 -- Display the signal-flow graph in the gallery.

# %%
# Bind the minimax objective to the total, not the prototype. All three uses
# of the prototype now change together. Start with the separate design in
# center-out coefficient order and bound the taps for the nonlinear solver.
bank = network.banks["prototype"]
joint = JointFIRDesigner(
    network.filters,
    network.total.objective(target),
    bounds={bank: Bound(lower=-1, upper=1)},
)
pyo.assert_optimal_termination(
    joint.solve(initial_coefficients={bank: taps[order // 2 :]})
)

# %%
# Compare the two prototypes and their sharpened responses on a finer grid
# than the design grid. Shading marks the bands included in the objective;
# the insets compare passband ripple on the same dB scale.
# The printed peaks are sampled measurements, not
# continuous-frequency guarantees.
# Refitting trades some stopband attenuation for less passband ripple:
# it minimizes the larger of the two weighted errors, not each independently.
frequency = np.linspace(0, 1, 5001)
passband = frequency <= pass_edge
stopband = frequency >= stop_edge
designs = [(sequential, "Before refit", "C0"), (joint, "After refit", "C1")]
panels = [("prototype", "Prototype"), ("total", "Sharpened")]
fig, axes = plt.subplots(
    1, 2, sharex=True, sharey=True, figsize=(9, 3.5), layout="constrained"
)
for ax, (name, title) in zip(axes, panels, strict=True):
    inset = ax.inset_axes([0.11, 0.19, 0.44, 0.34])
    delay = network.filters[name].group_delay
    for design, label, color in designs:
        response = design.frequency_response(name, frequency)
        amplitude = (response * np.exp(1j * np.pi * frequency * delay)).real
        ripple = np.max(np.abs(amplitude[passband] - 1))
        peak = np.max(np.abs(response[stopband]))
        print(
            f"{title} ({label}): passband error {ripple:.5f}, stopband peak {peak:.5f}"
        )
        magnitude_db = 20 * np.log10(np.maximum(abs(response), 1e-8))
        ax.plot(frequency, magnitude_db, label=label, color=color)
        inset.plot(frequency[passband], magnitude_db[passband], color=color)
    target.plot(ax, plot_db=True, desired_line="k--", plot_range=True)
    target.plot(inset, plot_db=True, desired_line="k--")
    inset.set(
        xlim=(0, pass_edge), ylim=(-1, 1), xticks=[0, pass_edge], yticks=[-1, 0, 1]
    )
    inset.tick_params(labelsize=8)
    ax.indicate_inset_zoom(inset, edgecolor="black")
    ax.set(
        title=title,
        xlim=(0, 1),
        xlabel="Normalized frequency (Nyquist = 1)",
        ylim=(-70, 3),
    )
    ax.legend(loc="lower right")
axes[0].set_ylabel("Magnitude (dB)")
plt.show()

# %%
# Compare taps on the same amplitude scale. Each pair of stems is offset
# slightly around its integer sample index so both designs remain visible.
fig, axes = plt.subplots(1, 2, sharey=True, figsize=(9, 3.5), layout="constrained")
for ax, (name, title) in zip(axes, panels, strict=True):
    for (design, label, color), offset in zip(designs, [-0.08, 0.08], strict=True):
        taps = design.get_impulse_response(name)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))
        ax.stem(
            np.arange(len(taps)) + offset,
            taps,
            linefmt=color,
            markerfmt=f"{color}o",
            basefmt=" ",
            label=label,
        )
    ax.axhline(0, color="0.5", linewidth=0.8, zorder=0)
    ax.set(title=title, xlabel="Sample index")
    ax.legend()
axes[0].set_ylabel("Impulse response")
plt.show()
