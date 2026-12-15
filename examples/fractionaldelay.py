r"""
==================================
FIR filter with a fractional delay
==================================

Design a real FIR filter with a quarter-sample fractional delay. The target
response is :math:`D(f)=\exp\left[-j\pi f\tau\right]`, where
:math:`\tau=\frac{N}{2}+0.25` includes the causal delay of an order-:math:`N` filter.
With frequency normalized to Nyquist, the design band is
:math:`f\in\left[-0.9,0.9\right]`.

The design is controlled by the frequency range, number of design points, and
fractional delay below. The dedicated Objective and Constraint classes keep
the complex exponential target implicit.
"""

# sphinx_gallery_tags = ["Complex response", "Minimax", "Fractional delay"]

import matplotlib.pyplot as plt
import numpy as np
import pyomo.environ as pyo

from fird.constraint import FractionalDelayConstraint
from fird.designer import FIRDesigner
from fird.objective import FractionalDelayObjective

# %%
# A fractional delay breaks ordinary even tap symmetry, so optimize the real
# taps independently. The target is conjugate symmetric over positive and
# negative frequencies and therefore remains realizable with real coefficients.
filter_order = 20
frequency_range = (-0.9, 0.9)
frequency_points = 181
fractional_delay = 0.25
delay = filter_order / 2 + fractional_delay


objective = FractionalDelayObjective(frequency_range, delay, points=frequency_points)
constraint = FractionalDelayConstraint(
    frequency_range, delay, error_bound=0.02, points=frequency_points
)
designer = FIRDesigner(filter_order, objective, constraint, symmetry="none")
pyo.assert_optimal_termination(designer.solve())
coefficients = designer.get_impulse_response()
print(f"Target fractional delay: {fractional_delay:.2f} samples")
print(f"Total target delay: {delay:.2f} samples")
print(f"Sampled peak complex error: {designer.objective_value:.6g}")

# %%
# Validate on an independent dense grid inside the specified approximation band
# and display the response. The endpoints are intentionally left as transition
# frequencies because a real FIR cannot reproduce an arbitrary fractional phase
# exactly at Nyquist.
frequencies = np.linspace(*frequency_range, 4001)
response = designer.frequency_response(frequencies)
target = objective.target_response(frequencies)
error = np.abs(designer.response_error(frequencies))
print(f"Dense-grid peak complex error: {np.max(error):.6g}")

fig, axes = plt.subplots(4, 1, figsize=(9, 10), layout="constrained")
designer.plot_frequency_response(axes[0], frequencies, label="Designed magnitude")
axes[0].plot(frequencies, np.abs(target), "--", label="Ideal magnitude")
axes[0].set(
    xlim=(-1, 1), ylabel="Magnitude", title="Quarter-sample fractional-delay FIR"
)
axes[0].legend()
designer.plot_response_error(axes[1], frequencies)
axes[1].set(xlim=(-1, 1), ylabel="Complex-error magnitude")
axes[2].plot(frequencies, np.unwrap(np.angle(response * target.conj())))
axes[2].set(
    xlim=(-1, 1),
    xlabel="Normalized frequency (Nyquist = 1)",
    ylabel="Phase error (rad)",
)
designer.plot_impulse_response(axes[3], label="Taps")
axes[3].set(xlabel="Tap index", ylabel="Coefficient")
for ax in axes:
    ax.grid(alpha=0.3)
plt.show()
