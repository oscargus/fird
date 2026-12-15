r"""
=======================================
Low-pass design with a step-peak budget
=======================================

Following :ref:`Rabiner <ref-rabiner1972>`, combine frequency and time
constraints in one linear program. For a unit step, the output at sample
:math:`k` is :math:`s_k=\sum_{n=0}^k h_n`. Bounding these sums, rather than
individual taps, still allows negative coefficients.
"""

# sphinx_gallery_tags = ["Time-domain constraints", "Minimax"]

import matplotlib.pyplot as plt
import numpy as np
import pyomo.environ as pyo

from fird.constraint import (
    LinearConstraint,
    PiecewiseLinearConstraint,
    StepResponseConstraint,
)
from fird.designer import FIRDesigner
from fird.objective import PiecewiseLinearObjective, StepResponseObjective

# %%
# Fix the order, passband ripple, and DC gain. First minimize peak stopband
# amplitude without time constraints; use its overshoot to set the sweep.
order = 24
objective = PiecewiseLinearObjective([0.48, 1], [0, 0], points=201)
passband = PiecewiseLinearConstraint([0, 0.28], [1, 1], [0.04], points=101)
dc = LinearConstraint([0], [1], [0])
grid = np.linspace(0, 1, 4001)
fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
budgets = []
attenuations = []
designer = FIRDesigner(order, objective, [passband, dc])
pyo.assert_optimal_termination(designer.solve())
unconstrained_peak = np.cumsum(designer.get_impulse_response()).max() - 1
for fraction in [1, 0.8, 0.6, 0.4]:
    budget = fraction * unconstrained_peak
    if fraction < 1:
        ceiling = StepResponseConstraint(range(order + 1), upper=1 + budget)
        designer = FIRDesigner(order, objective, [passband, dc, ceiling])
        pyo.assert_optimal_termination(designer.solve())
    samples = np.cumsum(designer.get_impulse_response())
    assert samples.max() <= 1 + budget + 1e-7
    budgets.append(budget)
    attenuation = -20 * np.log10(
        np.max(abs(designer.frequency_response(grid[grid >= 0.48])))
    )
    attenuations.append(attenuation)
    if fraction in (1, 0.4):
        label = "Unconstrained" if fraction == 1 else "Tightest budget"
        axes[0, 0].step(np.arange(len(samples)), samples, where="post", label=label)
        designer.plot_frequency_response(axes[1, 0], grid, mode="db", label=label)
ceiling.plot(axes[0, 0], color="k", label="Tightest ceiling")
axes[0, 0].set(xlabel="Sample", ylabel="Step response")
axes[0, 0].legend()
axes[0, 1].plot(budgets, attenuations, "o-")
axes[0, 1].set(
    xlabel="Allowed overshoot", ylabel="Dense-grid stopband attenuation (dB)"
)
passband.plot(axes[1, 0], plot_db=True)
axes[1, 0].set_xlim(0, 1)
axes[1, 0].set(
    xlabel="Normalized frequency (Nyquist = 1)", ylabel="Magnitude (dB)", ylim=(-85, 5)
)
axes[1, 0].legend()
designer.plot_impulse_response(axes[1, 1])
axes[1, 1].set_title("Tightest overshoot budget")
plt.show()

# %%
# Reverse the priorities: keep the achieved stopband tolerance, but minimize
# the peak settling error from two samples after the group delay onward.
settling = StepResponseObjective(np.arange(order // 2 + 2, order + 1), 1)
stopband = objective.to_constraint(designer.objective_value + 1e-7)
designer = FIRDesigner(order, settling, [passband, dc, stopband])
pyo.assert_optimal_termination(designer.solve())
step = np.cumsum(designer.get_impulse_response())
print(f"Peak settling error: {designer.objective_value:.5f}")
fig, axes = plt.subplots(2, 1, layout="constrained")
axes[0].step(np.arange(step.size), step, where="post", label="Optimized step")
settling.plot(axes[0], label="Settling target")
axes[0].set(xlabel="Sample", ylabel="Step response")
axes[0].legend()
designer.plot_impulse_response(axes[1])
plt.show()
