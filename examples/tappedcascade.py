"""
======================================
Tapped cascade of identical subfilters
======================================

Design a low-pass filter using Fig. 1(a) and Eqs. (6a)-(6b) of
:ref:`ref-saramaki1987`. First supply the repeated subfilter and optimize only
the outer tap weights. Then refine the subfilter and weights together, keeping
the same two-stage structure and the same sampled minimax objective.
"""

# sphinx_gallery_tags = ["Multistage", "Minimax", "Joint design"]

import matplotlib.pyplot as plt
import numpy as np
import pyomo.environ as pyo

from fird.bound import Bound
from fird.joint import FIRCoefficients, FIRView, JointFIRDesigner
from fird.objective import PiecewiseLinearObjective
from fird.structures import tapped_cascade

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
# scalar multipliers vary, so fitting zero-phase amplitude is a linear program.
subfilter = np.array([1, 4, 6, 4, 1]) / 16
delay = len(subfilter) // 2
pass_edge, stop_edge = 0.25, 0.55
error = PiecewiseLinearObjective([0, pass_edge, stop_edge, 1], [1, 1, 0, 0], points=41)
weights = [FIRCoefficients(0, bounds=Bound(lower=-10, upper=10)) for _ in range(3)]
fixed_network = tapped_cascade(stage=subfilter, repeats=2, weights=weights)
fixed = JointFIRDesigner(fixed_network.filters, fixed_network.total.objective(error))
pyo.assert_optimal_termination(fixed.solve())

# %%
# Now use the *same* coefficient bank at both stages. Fix the center and
# adjacent tap to their supplied values: otherwise a shift and rescaling of
# the zero-phase subfilter amplitude can be absorbed by the outer polynomial.
# The outermost symmetric tap pair remains free to change the subfilter shape.
center, adjacent = subfilter[delay : delay + 2]
bank = FIRCoefficients(2 * delay)
network = tapped_cascade(
    stage=FIRView(bank, name="P"),
    repeats=2,
    weights=[FIRView(weight, name=f"a_{i}") for i, weight in enumerate(weights)],
)
network.total  # noqa: B018 -- Show the first stage feeding both downstream paths.

# %%
# Initialize the joint design with the weights from the fixed-subfilter design.
joint = JointFIRDesigner(
    network.filters,
    network.total.objective(error),
    bounds={bank: Bound(lower=[center, adjacent, -0.5], upper=[center, adjacent, 0.5])},
)
start = {weight: fixed.get_coefficients(weight) for weight in weights}
start[bank] = subfilter[delay:]
result = joint.solve(
    "scip_direct", solver_options={"limits/gap": 0.001}, initial_coefficients=start
)
pyo.assert_optimal_termination(result)

# %%
# Compare peak passband error in zero-phase amplitude and peak stopband magnitude on a separate dense grid.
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
    design.plot_frequency_response("total", frequency, ax=ax, mode="db", label=label)
print("Joint subfilter:", joint.get_impulse_response("stage"))
error.plot(ax, plot_db=True, desired_line="k--", plot_range=True)
ax.set(
    xlim=(0, 1),
    xlabel="Normalized frequency (Nyquist = 1)",
    ylabel="Magnitude (dB)",
    ylim=(-65, 3),
)
ax.legend()
plt.show()

# %%
fig, ax = plt.subplots(layout="constrained")
joint.plot_impulse_response("total", ax=ax)
ax.set_title("Jointly designed tapped cascade")
plt.show()
