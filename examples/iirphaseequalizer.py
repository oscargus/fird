r"""
Equalizing the phase of a known IIR filter
==========================================

Design a real FIR equalizer for a known first-order IIR lowpass. The aim is
to preserve the lowpass magnitude while making the cascade delay nearly
constant. A symmetric FIR would add only constant delay and leave the
original delay variation intact, so the equalizer uses independent taps.
"""

# sphinx_gallery_tags = ["Equalization", "Complex response", "Least squares", "Minimax"]

import matplotlib.pyplot as plt
import numpy as np
import pyomo.environ as pyo
from scipy.signal import freqz, group_delay

from fird.constraint import MagnitudeBoundsConstraint, ResponseErrorConstraint
from fird.designer import FIRDesigner
from fird.objective import GroupDelayRippleObjective, ResponseLeastSquaresObjective

# %%
# Fit the complex cascade response to
# :math:`D\left(f\right)=\left|C\left(f\right)\right|e^{-j\pi f d}`,
# where :math:`C` is the known IIR response and :math:`d` is the desired
# total delay in samples. The plant is known, so multiplication by its
# complex samples preserves linearity in the FIR taps.
b, a = [0.25], [1, -0.75]
delay = 9
grid = np.linspace(0, 1, 257)
_, plant = freqz(b, a, worN=grid, fs=2)
objective = ResponseLeastSquaresObjective(
    grid, np.abs(plant) * np.exp(-1j * np.pi * grid * delay)
)
designer = FIRDesigner(
    18, objective, symmetry="none", cascade_filter=b, cascade_denominator=a
)
pyo.assert_optimal_termination(designer.solve())

# %%
# Check group delay separately on a denser grid: a small sampled response
# error is not itself a bound on delay ripple. The delays of the two stages
# add where both responses are nonzero.
check = np.linspace(0, 1, 2001)
taps = designer.get_impulse_response()
_, plant_delay = group_delay((b, a), w=check, fs=2)
_, fir_delay = group_delay((taps, [1]), w=check, fs=2)
total_delay = plant_delay + fir_delay
print(f"Plant peak-to-peak delay: {np.ptp(plant_delay):.3f} samples")
print(f"Equalized peak-to-peak delay: {np.ptp(total_delay):.3f} samples")

fig, axes = plt.subplots(3, 1, figsize=(7, 8), layout="constrained")
designer.plot_frequency_response(axes[0], check, label="Equalized cascade")
objective.plot(axes[0], frequency_scale=1, label="Plant magnitude", markersize=2)
axes[0].set_ylabel("Magnitude")
axes[0].legend()
axes[1].plot(check, plant_delay, label="Plant")
axes[1].plot(check, total_delay, label="Equalized cascade")
axes[1].axhline(delay, linestyle=":", color="k", label="Desired total delay")
axes[1].set(xlabel="Normalized frequency (Nyquist = 1)", ylabel="Group delay (samples)")
axes[1].legend()
designer.plot_impulse_response(axes[2], label="FIR equalizer")
axes[2].legend()
plt.show()

# %%
# Alternatively, suppose that **absolute latency does not matter**, and the
# equalizer may change the magnitude by at most five percent at the passband
# samples. Optimize the peak-to-peak delay of the cascade directly. This small
# three-tap example leaves the rest of the spectrum unspecified except for
# unity DC gain, which fixes the equalizer's scale and sign.
band = np.linspace(0.2, 0.6, 9)
ripple = GroupDelayRippleObjective(band, min_magnitude=0.1)
mask = MagnitudeBoundsConstraint(band, lower=0.95, upper=1.05)
equalizer = FIRDesigner(
    2,
    ripple,
    symmetry="none",
    cascade_filter=b,
    cascade_denominator=a,
    designed_constraints=[mask, ResponseErrorConstraint([0], 1, 0, method="linear")],
)
pyo.assert_optimal_termination(
    equalizer.solve("scip_direct", initial_coefficients=[0, 1, 0])
)

# %%
# The sampled objective is in samples, not squared samples. Measure the
# residual variation between design points as well. In the delay plot each
# trace has its own midrange removed since only variation was specified.
fine = np.linspace(band[0], band[-1], 401)
_, before = group_delay((b, a), w=fine, fs=2)
after = equalizer.group_delay(fine)
print(f"Design-grid delay ripple: {equalizer.objective_value:.4f} samples")
print(
    f"Dense-grid delay ripple: {np.ptp(before):.4f} before, {np.ptp(after):.4f} after"
)

fig, axes = plt.subplots(3, 1, figsize=(7, 8), layout="constrained")
equalizer.plot_frequency_response(
    axes[0], fine, scope="designed", label="FIR equalizer"
)
mask.plot(axes[0], frequency_scale=1)
axes[0].set_ylabel("Magnitude")
axes[0].legend()
axes[1].plot(fine, before - (before.min() + before.max()) / 2, label="Plant")
axes[1].plot(fine, after - (after.min() + after.max()) / 2, label="Equalized cascade")
ripple.plot(axes[1], frequency_scale=1, label="Relative target")
axes[1].set(
    xlabel="Normalized frequency (Nyquist = 1)", ylabel="Relative delay (samples)"
)
axes[1].legend()
equalizer.plot_impulse_response(axes[2], label="Three-tap equalizer")
axes[2].legend()
plt.show()
