"""
Half-band and fourth-band filters from one tap bank
===================================================

How much stopband attenuation do we give up by reusing taps? As in
:ref:`sphx_glr_examples_jointfir.py`, coefficient decimation gives two
responses from one FIR prototype. Here both responses must also satisfy
exact Nyquist tap conditions. Compare their joint minimax design with two
independently optimized filters of the same respective orders.
"""

# sphinx_gallery_tags = ["Joint design", "Minimax", "Time-domain constraints"]

import matplotlib.pyplot as plt
import numpy as np
import pyomo.environ as pyo

from fird.constraint import NyquistConstraint
from fird.designer import FIRDesigner
from fird.joint import FIRCoefficients, FIRView, JointFIRDesigner
from fird.objective import MinimaxObjective, PiecewiseLinearObjective

# %%
# The fourth-band filter uses all 61 taps; the half-band filter takes every
# second tap, including the center. Every fourth tap away from the prototype
# center is zero, so every second tap away from the half-band center is zero.
# Both views share the physical center tap :math:`\frac{1}{4}`. Giving the half-band
# view a gain of :math:`\frac{1}{2}` makes its *normalized* center tap :math:`\frac{1}{2}`
# without changing any stored coefficients.
prototype = FIRCoefficients(60)
views = {
    "Half-band": FIRView(prototype.decimate(2), gain=0.5),
    "Fourth-band": FIRView(prototype),
}
nyquist = {"Half-band": NyquistConstraint(2), "Fourth-band": NyquistConstraint(4)}

# %%
# The Nyquist tap conditions link the passband to the stopband. For a Nyquist
# factor :math:`M`, the gain-normalized, zero-phase amplitude :math:`A` obeys
#
# .. math::
#
#    \sum_{k=0}^{M-1} A\!\left(f+\frac{2k}{M}\right) = 1.
#
# Summing the shifted responses cancels all taps except those at multiples of
# :math:`M` from the center, and only the center tap is nonzero among those.
# In each passband below, all the other terms fall in the stopband after
# folding into the Nyquist interval. Thus the half-band deviation from unity
# is the negative of one stopband amplitude; the fourth-band deviation is
# the negative sum of three. Suppressing the stopbands therefore controls
# passband ripple without a separate passband specification.
#
# Target zero in both stopbands and minimize the larger of their sampled
# peak errors, with equal weight.
stopband_edges = {"Half-band": 0.60, "Fourth-band": 0.30}
stopbands = {
    name: PiecewiseLinearObjective([edge, 1], [0, 0], points=401)
    for name, edge in stopband_edges.items()
}
joint = JointFIRDesigner(
    views,
    MinimaxObjective([view.objective(stopbands[name]) for name, view in views.items()]),
    [view.constraint(nyquist[name]) for name, view in views.items()],
)
pyo.assert_optimal_termination(joint.solve())
np.testing.assert_array_equal(
    joint.get_impulse_response("Half-band"),
    joint.get_impulse_response("Fourth-band")[::2],
)

# %%
# Remove just the sharing requirement. Each standalone design keeps its
# view's order, gain, Nyquist condition and sampled stopband objective.
separate = {}
for name, view in views.items():
    order = len(view.coefficients) - 1
    design = FIRDesigner(order, stopbands[name], nyquist[name], gain=view.gain)
    pyo.assert_optimal_termination(design.solve())
    separate[name] = design

# %%
# Compare the normalized magnitudes, shading the stopband used in each
# optimization. The printed peaks are measured on a finer grid, not bounds
# on the error between samples.
grid = np.linspace(0, 1, 4001)
fig, axes = plt.subplots(2, 1, sharex=True, sharey=True, layout="constrained")
for ax, name in zip(axes, views, strict=True):
    stopbands[name].plot(ax=ax, desired_line=None, plot_range=True)
    joint.plot_frequency_response(
        name, grid, ax=ax, normalized=True, mode="db", label="Shared taps"
    )
    separate[name].plot_frequency_response(
        ax=ax, frequencies=grid, mode="db", linestyle="--", label="Separate design"
    )
    stop_grid = grid[grid >= stopband_edges[name]]
    shared_peak = np.max(
        abs(joint.frequency_response(name, stop_grid, normalized=True))
    )
    separate_peak = np.max(abs(separate[name].frequency_response(stop_grid)))
    print(
        f"{name} peak stopband magnitude: shared {shared_peak:.5g}, separate {separate_peak:.5g}"
    )
    ax.set(title=name, ylabel="Magnitude (dB)", xlim=(0, 1), ylim=(-90, 3))
    ax.legend()
    ax.label_outer()
axes[-1].set_xlabel("Normalized frequency (Nyquist = 1)")
plt.show()

# %%
# Zoom in around unity gain (0 dB) to compare the resulting passband ripple.
passband_edges = {"Half-band": 0.4, "Fourth-band": 0.2}
fig, axes = plt.subplots(2, 1, layout="constrained")
for ax, (name, edge) in zip(axes, passband_edges.items(), strict=True):
    pass_grid = np.linspace(0, edge, 1001)
    joint.plot_frequency_response(
        name, pass_grid, ax=ax, normalized=True, mode="db", label="Shared taps"
    )
    separate[name].plot_frequency_response(
        ax=ax, frequencies=pass_grid, mode="db", linestyle="--", label="Separate design"
    )
    ax.set(title=f"{name} passband", ylabel="Magnitude (dB)", xlim=(0, edge))
    ax.legend()
axes[-1].set_xlabel("Normalized frequency (Nyquist = 1)")
plt.show()

# %%
# In physical tap units the shared coefficients are identical. Mark the taps
# retained by the half-band view at their original prototype positions.
fig, ax = plt.subplots(layout="constrained")
joint.plot_impulse_response("Fourth-band", ax=ax, label="Fourth-band prototype")
halfband = joint.get_impulse_response("Half-band")
ax.plot(2 * np.arange(len(halfband)), halfband, "C1x", label="Retained by half-band")
ax.set(xlabel="Prototype tap index", ylabel="Coefficient")
ax.legend()
plt.show()
