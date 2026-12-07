"""
===========================================
Continuous-coefficient Farrow filter design
===========================================

Jointly optimize real-valued subfilter coefficients for a variable fractional
delay. Overlay the group delay and complex-error magnitude for the same delay
values reported below. Frequencies are normalized to Nyquist = 1.
"""

import matplotlib.pyplot as plt
import numpy as np
import pyomo.environ as pyo

from fird.designer import FarrowDesigner
from fird.farrow import FarrowDCConstraint, FarrowMinimaxObjective

# %%
# A cubic polynomial in mu gives a continuously adjustable total delay of
# 4 + mu samples. Align the unequal subfilters on sample four; even polynomial
# powers have even symmetry and odd powers have odd symmetry. Leaving
# fractional_bits=None makes every coefficient continuous-valued.
base_delay = 4
design_frequencies = np.linspace(0, 0.8, 41)
design_delays = np.linspace(-0.5, 0.5, 11)
designer = FarrowDesigner(
    [9, 7, 7, 5],
    FarrowMinimaxObjective(design_frequencies, design_delays),
    FarrowDCConstraint(),
    tap_offsets=[0, 1, 1, 2],
    fractional_bits=None,
    symmetry="alternating",
    base_delay=base_delay,
)
pyo.assert_optimal_termination(designer.solve())
print(f"Minimum sampled peak complex error: {designer.objective_value:.6g}")
for power, coefficients in enumerate(designer.get_subfilters()):
    print(f"Subfilter {power}: {np.array2string(coefficients, precision=8)}")

# %%
# Evaluate at five representative delays, including delays between design
# points. Each printed row corresponds to one curve in each plot. Complex
# error is :math:`|H(f, \mu) - e^{-j\pi f(4 + \mu)}|`, including phase and gain error.
frequencies = np.linspace(0, 0.8, 801)
delays = np.linspace(-0.5, 0.5, 5)
responses = designer.frequency_response(frequencies, delays)
desired = np.exp(-1j * np.pi * frequencies[:, None] * (base_delay + delays))
errors = np.abs(responses - desired)

# For H(w) = sum h[n] exp(-j*w*n), group delay is
# Re{sum n*h[n]*exp(-j*w*n) / H(w)}. This analytic derivative avoids
# finite-difference errors at the endpoints of the plotted frequency grid.
taps = np.arange(len(designer.get_impulse_response(0)))
basis = np.exp(-1j * np.pi * frequencies[:, None] * taps)
fig, (delay_ax, error_ax) = plt.subplots(
    2, 1, figsize=(9, 7), sharex=True, layout="constrained"
)
print("\n   mu    Target delay    Peak complex error    Max group-delay error")
for column, delay in enumerate(delays):
    impulse_response = designer.get_impulse_response(float(delay))
    group_delay = np.real((basis @ (taps * impulse_response)) / responses[:, column])
    target_delay = base_delay + delay
    print(
        f"{delay:+.2f}    {target_delay:.2f} samples"
        f"       {np.max(errors[:, column]):.6g}"
        f"              {np.max(np.abs(group_delay - target_delay)):.6g} samples"
    )
    label = rf"$\mu={delay:+.2f}$ ($\tau={target_delay:.2f}$)"
    # Opposite delays have equal error magnitudes by symmetry. Dashed lines
    # for positive delays keep both curves visible where they coincide.
    linestyle = "--" if delay > 0 else "-"
    (line,) = delay_ax.plot(frequencies, group_delay, label=label, linestyle=linestyle)
    delay_ax.axhline(
        target_delay, color=line.get_color(), linestyle=":", linewidth=0.8, alpha=0.5
    )
    error_ax.plot(frequencies, errors[:, column], label=label, linestyle=linestyle)
delay_ax.set(ylabel="Group delay (samples)", title="Group delay (dotted: target)")
error_ax.set(
    xlabel="Frequency / Nyquist",
    ylabel="Complex-error magnitude",
    title="Complex error at each delay",
)
for ax in (delay_ax, error_ax):
    ax.grid(alpha=0.3)
    ax.legend(loc="best")
plt.show()

# %%
# Continuous coefficients and a continuously adjustable delay do not imply
# a continuous-domain error bound: minimax constraints hold on the design
# grid. Check a finer independent frequency-delay grid for intersample peaks.
fine_delays = np.linspace(-0.5, 0.5, 101)
fine_target = np.exp(-1j * np.pi * frequencies[:, None] * (base_delay + fine_delays))
fine_errors = np.abs(
    designer.frequency_response(frequencies, fine_delays) - fine_target
)
print(f"\nDense-grid peak complex error: {np.max(fine_errors):.6g}")

# %%
fig, axes = plt.subplots(2, 1, sharex=True, layout="constrained")
designer.plot_impulse_response(axes[0])
axes[0].legend()
designer.plot_impulse_response(axes[1], delay=0.25)
axes[1].set_title("Combined response at a variable delay of 0.25 samples")
plt.show()
