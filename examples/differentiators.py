r"""
======================================
Integer and fractional FIR derivatives
======================================

Compare first, second, and half derivatives at the same tap count and delay.
The gain grows as :math:`\left|\pi f\right|^\alpha`, while the phase of
the delay-compensated target is :math:`\operatorname{sgn}(f)\alpha\frac{\pi}{2}`
away from DC. A half derivative therefore needs both even and odd tap
components, unlike the centered first and second derivatives.
"""

# sphinx_gallery_tags = ["Complex response", "Minimax"]

import matplotlib.pyplot as plt
import numpy as np
import pyomo.environ as pyo

from fird.designer import FIRDesigner
from fird.objective import DifferentiatorObjective

# %%
# Design over both frequency signs, leaving room for a transition near
# Nyquist. Check the full complex error on a finer grid than the one used
# for optimization; this is a numerical check, not a continuous-band bound.
filter_order = 20
delay = filter_order / 2
band = (-0.8, 0.8)
frequencies = np.linspace(*band, 2001)
fig, rows = plt.subplots(3, 3, figsize=(12, 8), layout="constrained")
for (order, symmetry), axes in zip(
    [(1, "odd"), (2, "even"), (0.5, "none")], rows, strict=True
):
    objective = DifferentiatorObjective(band, delay, order=order, points=81)
    designer = FIRDesigner(filter_order, objective, symmetry=symmetry)
    pyo.assert_optimal_termination(designer.solve())
    response = designer.frequency_response(frequencies)
    target = objective.target_response(frequencies)

    objective.plot(axes[0], frequency_scale=1, linestyle="--", label="Target")
    designer.plot_frequency_response(axes[0], frequencies, label="Designed", alpha=0.75)
    axes[0].set(
        ylabel=f"Order {order:g}",
        title="Magnitude",
        xlim=(-1, 1),
        xlabel="Normalized frequency (Nyquist = 1)",
    )
    axes[0].legend()
    axes[1].plot(frequencies, abs(response - target))
    axes[1].set(
        title="Complex-error magnitude",
        xlim=(-1, 1),
        xlabel="Normalized frequency (Nyquist = 1)",
    )
    designer.plot_impulse_response(axes[2])
    axes[2].set(title="Impulse response", xlabel="Tap index")
plt.show()
