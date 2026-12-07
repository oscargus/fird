"""
======================================
Tapped cascade of identical subfilters
======================================

Design a low-pass filter using Fig. 1(a) and Eqs. (6a)-(6b) of
:ref:`ref-saramaki1987`. First supply the repeated subfilter and optimize only
the outer tap weights. Then refine the subfilter and weights together, keeping
the same two-stage structure and the same sampled minimax objective.
"""

import matplotlib.pyplot as plt
import numpy as np
import pyomo.environ as pyo

from fird.bound import Bound
from fird.joint import FIRCoefficients, FIRView, JointFIRDesigner
from fird.objective import PiecewiseLinearObjective

# %%
# A symmetric subfilter :math:`P(z)` of order :math:`2d` delays its input by
# :math:`d` samples in the passband. Align the bypass, first-stage and
# second-stage outputs before summing them:
#
# .. math::
#
#    H(z) = a_0 z^{-2d} + a_1 z^{-d} P(z) + a_2 \left[P(z)\right]^2.
#
# With a supplied subfilter the three branch responses are known. Only the
# scalar multipliers vary, so fitting signed amplitude is a linear program.
subfilter = np.array([1, 4, 6, 4, 1]) / 16
delay = len(subfilter) // 2
pass_edge, stop_edge = 0.25, 0.55
error = PiecewiseLinearObjective([0, pass_edge, stop_edge, 1], [1, 1, 0, 0], points=41)
weights = [FIRCoefficients(0, bounds=Bound(lower=-10, upper=10)) for _ in range(3)]
bypass = FIRView(weights[0]).delay(2 * delay)
first = FIRView(weights[1], cascade_filter=subfilter).delay(delay)
second = FIRView(weights[2], cascade_filter=np.convolve(subfilter, subfilter))
fixed_total = bypass + first + second
fixed = JointFIRDesigner({"total": fixed_total}, fixed_total.objective(error))
pyo.assert_optimal_termination(fixed.solve())

# %%
# Now use the *same* coefficient bank at both stages. Fix the center and
# adjacent tap to their supplied values: otherwise a shift and rescaling of
# the zero-phase subfilter amplitude can be absorbed by the outer polynomial.
# The outermost symmetric tap pair remains free to change the subfilter shape.
center, adjacent = subfilter[delay : delay + 2]
bank = FIRCoefficients(
    2 * delay,
    bounds=Bound(lower=[center, adjacent, -0.5], upper=[center, adjacent, 0.5]),
)
p = FIRView(bank)
stage_two = p * p
joint_total = (
    bypass + p * FIRView(weights[1]).delay(delay) + stage_two * FIRView(weights[2])
)
joint_total  # noqa: B018 -- Show the first stage feeding both downstream paths.

# %%
# Initialize the joint design with the weights from the fixed-subfilter design.
joint = JointFIRDesigner(
    {"total": joint_total, "subfilter": p}, joint_total.objective(error)
)
start = {weight: fixed.get_coefficients(weight) for weight in weights}
start[bank] = subfilter[delay:]
solver = pyo.SolverFactory("scip_direct")
solver.options["limits/gap"] = 0.001
result = joint.solve(solver, initial_coefficients=start)
pyo.assert_optimal_termination(result)

# %%
# Compare signed passband error and stopband peak on a separate dense grid.
# These checks are not continuous-frequency guarantees. The plotted magnitude
# includes the unconstrained transition band. The dashed line marks the
# passband target; the zero stopband target is not visible in decibels.
frequency = np.linspace(0, 1, 4001)
phase_correction = np.exp(2j * np.pi * frequency * delay)
fig, ax = plt.subplots()
for label, design in [("Supplied subfilter", fixed), ("Joint design", joint)]:
    response = design.frequency_response("total", frequency)
    amplitude = (response * phase_correction).real
    ripple = np.max(np.abs(amplitude[frequency <= pass_edge] - 1))
    peak = np.max(np.abs(response[frequency >= stop_edge]))
    print(f"{label}: passband error {ripple:.5f}, stopband peak {peak:.5f}")
    print("Outer weights:", [float(design.get_coefficients(w)[0]) for w in weights])
    ax.plot(frequency, 20 * np.log10(np.maximum(abs(response), 1e-8)), label=label)
print("Joint subfilter:", joint.get_impulse_response("subfilter"))
error.plot(ax, frequency_scale=1, plot_db=True, desired_line="k--")
ax.axvspan(pass_edge, stop_edge, color="0.9", zorder=0)
ax.set(xlabel="Frequency normalized to Nyquist", ylabel="Magnitude (dB)", ylim=(-65, 3))
ax.legend()
plt.show()
