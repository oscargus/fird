"""
================
Interpolated FIR
================

Jointly refine an interpolated prototype and an image-suppression filter.
"""

# sphinx_gallery_tags = ["Multistage", "Minimax", "Joint design"]

import matplotlib.pyplot as plt
import numpy as np
import pyomo.environ as pyo

from fird.bound import Bound
from fird.constraint import LinearConstraint, PiecewiseLinearConstraint
from fird.designer import FIRDesigner
from fird.joint import FIRCoefficients, FIRView, JointFIRDesigner
from fird.objective import PiecewiseLinearObjective
from fird.util import magnitude_response

# %%
# Design a prototype at three times the final frequency scale, then design
# the image suppressor against its fixed, interpolated response.
factor = 3
prototype_order = 30
mask_order = 10

prototype_cost = PiecewiseLinearObjective([0.3, 1], [0, 0], points=61)
prototype_passband = PiecewiseLinearConstraint([0, 0.18], [1, 1], [0.01], points=31)
unity_dc = LinearConstraint([0], [1], [0])
prototype_design = FIRDesigner(
    prototype_order, prototype_cost, [prototype_passband, unity_dc]
)
pyo.assert_optimal_termination(prototype_design.solve())
hp = prototype_design.get_impulse_response()
expanded = np.zeros(factor * (len(hp) - 1) + 1)
expanded[::factor] = hp

stopband = PiecewiseLinearObjective([0.1, 1], [0, 0], points=101)
passband = PiecewiseLinearConstraint([0, 0.06], [1, 1], [0.02], points=41)
# Normalize the masking stage itself at DC; the passband ripple budget
# applies after the fixed interpolated prototype and the mask are cascaded.
mask_design = FIRDesigner(
    mask_order,
    stopband,
    designed_constraints=unity_dc,
    total_constraints=passband,
    cascade_filter=expanded,
)
pyo.assert_optimal_termination(mask_design.solve())
hm = mask_design.get_impulse_response()

# %%
# Both filters now vary. Keep each stage at unity DC gain so they cannot
# trade gain while leaving the cascade unchanged.
prototype = FIRCoefficients(prototype_order, bounds=Bound(lower=-1, upper=1))
mask = FIRCoefficients(mask_order, bounds=Bound(lower=-1, upper=1))
p, m = FIRView(prototype, name="proto"), FIRView(mask, name="mask")
interpolated = p.upsample(factor)
total = interpolated * m

# %%
# The signal-flow diagram shows the interpolated prototype :math:`H_{\mathrm{proto}}\left(z^3\right)`
# followed by the masking filter :math:`H_{\mathrm{mask}}(z)`, at the final sample rate.
total  # noqa: B018 -- Rich display in notebooks and Sphinx Gallery.

# %%
# Refine both stages under the prototype and whole-system specifications.
designer = JointFIRDesigner(
    {"interpolated": interpolated, "prototype": p, "mask": m, "total": total},
    total.objective(stopband),
    [p.constraint(unity_dc), m.constraint(unity_dc), total.constraint(passband)],
)
result = designer.solve(
    "scip_direct",
    solver_options={"limits/time": 10},
    initial_coefficients={prototype: hp[len(hp) // 2 :], mask: hm[len(hm) // 2 :]},
)
print(f"IFIR termination: {result.solver.termination_condition}")
print(f"Sampled stopband error: {designer.objective_value:.6g}")

# %%
# Validate on a denser grid. Specifications constrain sampled frequencies;
# this check also reveals peaks between design samples.
frequencies = np.linspace(0, 1, 4097)
response = np.abs(designer.frequency_response("total", frequencies))
print(
    f"Dense-grid passband error: {np.max(abs(response[frequencies <= 0.06] - 1)):.6g}"
)
print(f"Dense-grid stopband peak: {np.max(response[frequencies >= 0.1]):.6g}")

fig, ax = plt.subplots()
mask_design.plot_frequency_response(
    ax, frequencies, mode="db", label="Sequential design"
)
designer.plot_frequency_response(
    "total", frequencies, ax=ax, mode="db", label="Joint design"
)
ax.set_xlim(0, 1)
ax.set(xlabel="Normalized frequency (Nyquist = 1)", ylabel="Magnitude (dB)")
ax.set_ylim(-70, 10)
ax.legend(loc="lower right")
passband_ax = ax.inset_axes([0.38, 0.62, 0.56, 0.30])
for line in ax.lines:
    passband_ax.plot(line.get_xdata(), line.get_ydata(), color=line.get_color())
stopband.plot(ax, desired_line=None, plot_range=True)
passband.plot(passband_ax, plot_db=True, deviation_line="r--")
passband_ax.set_xlim(0, 0.06)
passband_ax.set_ylim(-0.2, 0.2)
passband_ax.set_xticks([0, 0.03, 0.06], ["0", "0.03", "0.06"])
passband_ax.tick_params(labelsize=8)
ax.indicate_inset_zoom(passband_ax, edgecolor="black")
plt.show()

# %%
# Plot each filter at the final sample rate to show the model's images and
# how the masking filter suppresses them.
for title, output, initial_design in [
    ("Model filter (interpolated)", "interpolated", None),
    ("Masking filter", "mask", mask_design),
]:
    fig, ax = plt.subplots()
    if initial_design is None:
        with np.errstate(divide="ignore"):
            expanded_db = 20 * np.log10(magnitude_response(expanded, frequencies))
        ax.plot(frequencies, expanded_db, label="Sequential design")
    else:
        initial_design.plot_frequency_response(
            ax, frequencies, scope="designed", mode="db", label="Sequential design"
        )
    designer.plot_frequency_response(
        output, frequencies, ax=ax, mode="db", label="Joint design"
    )
    ax.set_xlim(0, 1)
    ax.set(xlabel="Normalized frequency (Nyquist = 1)", ylabel="Magnitude (dB)")
    ax.set_title(title)
    ax.set_ylim(-70, 10)
    ax.legend()
    plt.show()

# %%
fig, ax = plt.subplots(layout="constrained")
designer.plot_impulse_response("total", ax=ax)
ax.set_title("Interpolated prototype and masking filter combined")
plt.show()
