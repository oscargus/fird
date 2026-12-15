"""
=========================
Multi-stage interpolation
=========================

Design a two-stage interpolation with a total interpolation factor of four.
"""

# sphinx_gallery_tags = ["Multirate", "Multistage", "Minimax", "Joint design"]

import math

import matplotlib.pyplot as plt
import numpy as np
import pyomo.environ as pyo

from fird.bound import Bound
from fird.constraint import PiecewiseLinearConstraint
from fird.designer import FIRDesigner
from fird.joint import FIRCoefficients, FIRView, JointFIRDesigner
from fird.objective import PiecewiseLinearObjective
from fird.util import expand, magnitude_response

# %%
# Obtimize stopband attentation, while keeping passband ripple below 0.01
total_objective = PiecewiseLinearObjective([0.3, 0.7, 0.8, 1], [0, 0, 0, 0])
total_constraint = PiecewiseLinearConstraint([0, 0.2], [1, 1], [0.01])

# %%
# Design first stage filter, keep passband ripple to half
firststage_objective = PiecewiseLinearObjective([0.6, 1], [0, 0])
firststage_constraint = PiecewiseLinearConstraint([0, 0.4], [1, 1], [0.01 / 2])
firststage_designer = FIRDesigner(31, firststage_objective, firststage_constraint)
pyo.assert_optimal_termination(firststage_designer.solve())
h1 = firststage_designer.get_impulse_response()

# %%
# Plot the magnitude response of the first-stage filter.
frequencies = np.linspace(0, 1, 1025)

fig, ax = plt.subplots()
firststage_designer.plot_frequency_response(ax, frequencies, mode="db")
ax.set_xlim(0, 1)
ax.set(xlabel="Normalized frequency (Nyquist = 1)", ylabel="Magnitude (dB)")
axins = ax.inset_axes(
    [0.2, 0.6, 0.6, 0.3],
)
ax.set_ylim((-100, 5))
firststage_designer.plot_frequency_response(axins, frequencies, mode="db")
axins.set_xlim(0, 0.4)
axins.set_ylim(-0.1, 0.1)
axins.xaxis.label.set_visible(False)
axins.yaxis.label.set_visible(False)
ax.indicate_inset_zoom(axins, edgecolor="black")
plt.show()

# %%
# Design second-stage filter subject to an upsampled version of the first-stage filter.
# The stopband objective and passband mask now both apply to the cascade,
# not to the second stage alone.
upsampled_h1 = expand(h1, 2)
secondstage_designer = FIRDesigner(
    17, total_objective, total_constraints=total_constraint, cascade_filter=upsampled_h1
)
pyo.assert_optimal_termination(secondstage_designer.solve())
h2 = secondstage_designer.get_impulse_response()
print(
    f"Minimum stopband attenuation: {-20 * math.log10(secondstage_designer.objective_value)} dB"
)

# %%
# Plot the different filters and the total response
with np.errstate(divide="ignore"):
    upsampled_db = 20 * np.log10(magnitude_response(upsampled_h1, frequencies))
fig, ax = plt.subplots()
ax.plot(frequencies, upsampled_db)
secondstage_designer.plot_frequency_response(
    ax, frequencies, mode="db", scope="designed"
)
secondstage_designer.plot_frequency_response(ax, frequencies, mode="db")
ax.set_xlim(0, 1)
ax.set(xlabel="Normalized frequency (Nyquist = 1)", ylabel="Magnitude (dB)")
total_objective.plot(ax=ax, plot_db=True, plot_range=True)
ax.set_ylim((-140, 5))
axins = ax.inset_axes([0.1, 0.1, 0.6, 0.3])
axins.plot(frequencies, upsampled_db)
secondstage_designer.plot_frequency_response(
    axins, frequencies, mode="db", scope="designed"
)
secondstage_designer.plot_frequency_response(axins, frequencies, mode="db")
total_constraint.plot(ax=axins, plot_db=True)
axins.set_xlim(0, 0.2)
axins.set_ylim(-0.1, 0.1)
axins.xaxis.label.set_visible(False)
axins.yaxis.label.set_visible(False)
ax.indicate_inset_zoom(axins, edgecolor="black")
plt.show()

# %%
# Now redesign the first-stage filter subject to the second-stage filter. As the first-stage filter is periodic when considering the
# the final sample rate, the *period* argument is used.

firststage_redesigner = FIRDesigner(
    31, total_objective, total_constraints=total_constraint, cascade_filter=h2, period=2
)
pyo.assert_optimal_termination(firststage_redesigner.solve())
h1_new = firststage_redesigner.get_impulse_response()
print(
    f"Minimum stopband attenuation: {-20 * math.log10(firststage_redesigner.objective_value)} dB"
)

# %%
# Plot the new and old first-stage filters on their local clock.
with np.errstate(divide="ignore"):
    redesigned_db = 20 * np.log10(magnitude_response(h1_new, frequencies))
fig, ax = plt.subplots()
ax.plot(frequencies, redesigned_db)
firststage_designer.plot_frequency_response(ax, frequencies, mode="db")
ax.set_xlim(0, 1)
ax.set(xlabel="Normalized frequency (Nyquist = 1)", ylabel="Magnitude (dB)")
ax.set_ylim((-100, 5))
axins = ax.inset_axes([0.2, 0.6, 0.6, 0.3])
axins.plot(frequencies, redesigned_db)
firststage_designer.plot_frequency_response(axins, frequencies, mode="db")
axins.set_xlim(0, 0.4)
axins.set_ylim(-0.1, 0.1)
axins.xaxis.label.set_visible(False)
axins.yaxis.label.set_visible(False)
ax.indicate_inset_zoom(axins, edgecolor="black")
plt.show()

# %%
# The new first-stage filter does not lead to an improved total response.
upsampled_h1_new = expand(h1_new, 2)

fig, ax = plt.subplots()
firststage_redesigner.plot_frequency_response(
    ax, frequencies, mode="db", scope="designed"
)
secondstage_designer.plot_frequency_response(
    ax, frequencies, mode="db", scope="designed"
)
firststage_redesigner.plot_frequency_response(ax, frequencies, mode="db")
ax.set_xlim(0, 1)
ax.set(xlabel="Normalized frequency (Nyquist = 1)", ylabel="Magnitude (dB)")
total_objective.plot(ax=ax, plot_db=True, plot_range=True)
ax.set_ylim((-140, 5))
axins = ax.inset_axes([0.1, 0.1, 0.6, 0.3])
firststage_redesigner.plot_frequency_response(
    axins, frequencies, mode="db", scope="designed"
)
secondstage_designer.plot_frequency_response(
    axins, frequencies, mode="db", scope="designed"
)
firststage_redesigner.plot_frequency_response(axins, frequencies, mode="db")
total_constraint.plot(ax=axins, plot_db=True)
axins.set_xlim(0, 0.2)
axins.set_ylim(-0.1, 0.1)
axins.xaxis.label.set_visible(False)
axins.yaxis.label.set_visible(False)
ax.indicate_inset_zoom(axins, edgecolor="black")
plt.show()

# %%
# Redesign second-stage filter subject to an upsampled version of the redesigned first-stage filter.
secondstage_redesigner = FIRDesigner(
    17,
    total_objective,
    total_constraints=total_constraint,
    cascade_filter=upsampled_h1_new,
)
pyo.assert_optimal_termination(secondstage_redesigner.solve())
h2_new = secondstage_redesigner.get_impulse_response()
print(
    f"Minimum stopband attenuation: {-20 * math.log10(secondstage_redesigner.objective_value)} dB"
)

# %%
# Plot the different filters and the total response.
fig, ax = plt.subplots()
firststage_redesigner.plot_frequency_response(
    ax, frequencies, mode="db", scope="designed"
)
secondstage_redesigner.plot_frequency_response(
    ax, frequencies, mode="db", scope="designed"
)
secondstage_redesigner.plot_frequency_response(ax, frequencies, mode="db")
ax.set_xlim(0, 1)
ax.set(xlabel="Normalized frequency (Nyquist = 1)", ylabel="Magnitude (dB)")
total_objective.plot(ax=ax, plot_db=True, plot_range=True)
ax.set_ylim((-140, 5))
axins = ax.inset_axes([0.1, 0.1, 0.6, 0.3])
firststage_redesigner.plot_frequency_response(
    axins, frequencies, mode="db", scope="designed"
)
secondstage_redesigner.plot_frequency_response(
    axins, frequencies, mode="db", scope="designed"
)
secondstage_redesigner.plot_frequency_response(axins, frequencies, mode="db")
total_constraint.plot(ax=axins, plot_db=True)
axins.set_xlim(0, 0.2)
axins.set_ylim(-0.1, 0.1)
axins.xaxis.label.set_visible(False)
axins.yaxis.label.set_visible(False)
ax.indicate_inset_zoom(axins, edgecolor="black")
plt.show()

# %%
# It may now be possible to obtain a slightly better second-stage filter and so on.
# However, as the combined filter is a non-convex problem, it may not converge to the global minimum.

# %%
# Finally optimize both stages simultaneously, starting from the alternating
# designs. Upsampling here inserts zeros between coefficients; the complete
# expression is evaluated at the final sample rate. Finite stage bounds limit
# reciprocal rescaling of the cascade factors.
first_bank = FIRCoefficients(31, bounds=Bound(lower=-1, upper=1))
second_bank = FIRCoefficients(17, bounds=Bound(lower=-1, upper=1))
first = FIRView(first_bank, name="first")
second = FIRView(second_bank, name="second")
first_upsampled = first.upsample(2)
overall = first_upsampled * second

# %%
# At the final sample rate, the first stage has the argument :math:`z^2`.
# This diagram represents coefficient interpolation in the equivalent cascade.
overall  # noqa: B018 -- Rich display in notebooks and Sphinx Gallery.

# %%
# Jointly refine the two stages from the alternating solution.
joint = JointFIRDesigner(
    {
        "first_upsampled": first_upsampled,
        "first": first,
        "second": second,
        "overall": overall,
    },
    overall.objective(total_objective),
    overall.constraint(total_constraint),
)
result = joint.solve(
    "scip_direct",
    solver_options={"limits/time": 15},
    initial_coefficients={
        first_bank: h1_new[len(h1_new) // 2 :],
        second_bank: h2_new[len(h2_new) // 2 :],
    },
)
print(f"Joint re-optimization termination: {result.solver.termination_condition}")
print(f"Joint stopband attenuation: {-20 * math.log10(joint.objective_value):.2f} dB")

# %%
# Compare the alternating solution with the jointly optimized cascade. A time
# limit can leave a useful feasible solution without proving global optimality.
frequencies = np.linspace(0, 1, 8193)
response_joint = np.abs(joint.frequency_response("overall", frequencies))
stop_samples = ((frequencies >= 0.3) & (frequencies <= 0.7)) | (frequencies >= 0.8)
print(
    f"Dense-grid passband error: {np.max(abs(response_joint[frequencies <= 0.2] - 1)):.6g}"
)
print(f"Dense-grid stopband peak: {np.max(response_joint[stop_samples]):.6g}")
fig, ax = plt.subplots()
secondstage_redesigner.plot_frequency_response(
    ax, frequencies, mode="db", label="Alternating design"
)
joint.plot_frequency_response(
    "overall", frequencies, ax=ax, mode="db", label="Joint re-optimization"
)
ax.set_xlim(0, 1)
ax.set(xlabel="Normalized frequency (Nyquist = 1)", ylabel="Magnitude (dB)")
ax.set_ylim(-140, 5)
ax.legend()
plt.show()

# %%
# Plot the jointly optimized stages at the final sample rate and their total
# response, with the same passband zoom as the alternating designs above.
fig, ax = plt.subplots()
joint.plot_frequency_response(
    "first_upsampled", frequencies, ax=ax, mode="db", label="First stage (upsampled)"
)
joint.plot_frequency_response(
    "second", frequencies, ax=ax, mode="db", label="Second stage"
)
joint.plot_frequency_response(
    "overall", frequencies, ax=ax, mode="db", label="Joint cascade"
)
ax.set_xlim(0, 1)
ax.set(xlabel="Normalized frequency (Nyquist = 1)", ylabel="Magnitude (dB)")
total_objective.plot(ax=ax, plot_db=True, plot_range=True)
ax.set_ylim((-140, 5))
ax.legend()
axins = ax.inset_axes([0.1, 0.1, 0.6, 0.3])
joint.plot_frequency_response("first_upsampled", frequencies, ax=axins, mode="db")
joint.plot_frequency_response("second", frequencies, ax=axins, mode="db")
joint.plot_frequency_response("overall", frequencies, ax=axins, mode="db")
total_constraint.plot(ax=axins, plot_db=True)
axins.set_xlim(0, 0.2)
axins.set_ylim(-0.1, 0.1)
axins.xaxis.label.set_visible(False)
axins.yaxis.label.set_visible(False)
ax.indicate_inset_zoom(axins, edgecolor="black")
plt.show()

# %%
fig, ax = plt.subplots(layout="constrained")
joint.plot_impulse_response("overall", ax=ax)
ax.set_title("Combined interpolation stages")
plt.show()
