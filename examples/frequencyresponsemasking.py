"""
==========================
Frequency-response masking
==========================

Optimize a model filter and two masks in a complementary parallel structure.
"""

# sphinx_gallery_tags = ["Multistage", "Minimax", "Joint design"]

import matplotlib.pyplot as plt
import numpy as np
from mplsignal import freqz_fir

from fird.bound import Bound
from fird.constraint import LinearConstraint
from fird.designer import FIRDesigner
from fird.expression import FIRDelay
from fird.joint import FIRCoefficients, FIRView, JointFIRDesigner
from fird.objective import PiecewiseLinearObjective

# %%
# The model filter's interpolated response has repeated passbands. A delayed
# impulse minus that response supplies its complementary branch. Both masking
# filters have order 12, so the two complete branches have equal group delay.
model_spec = PiecewiseLinearObjective([0, 0.36, 0.44, 1], [1, 1, 0, 0], points=81)
dc = LinearConstraint([0], [1], [0])
model_design = FIRDesigner(24, model_spec, dc)
model_design.solve()
hp = model_design.get_impulse_response()

mask_a_spec = PiecewiseLinearObjective([0, 0.12, 0.5, 1], [1, 1, 0, 0], points=61)
mask_c_spec = PiecewiseLinearObjective([0, 0.55, 0.78, 1], [1, 1, 0, 0], points=61)
mask_a_design = FIRDesigner(12, mask_a_spec)
mask_c_design = FIRDesigner(12, mask_c_spec)
mask_a_design.solve()
mask_c_design.solve()
ha = mask_a_design.get_impulse_response()
hc = mask_c_design.get_impulse_response()

# %%
# For the selected model edge, the transition of the complementary branch
# gives a final passband edge of (2 - 0.44)/3 and stopband edge of (2 - 0.36)/3.
prototype = FIRCoefficients(24, bounds=Bound(lower=-1, upper=1))
mask_a = FIRCoefficients(12, bounds=Bound(lower=-1, upper=1))
mask_c = FIRCoefficients(12, bounds=Bound(lower=-1, upper=1))
p = FIRView(prototype, name="proto")
ma = FIRView(mask_a, name="M_a")
mc = FIRView(mask_c, name="M_c")
interpolated = p.upsample(3)
complement = FIRDelay(36) - interpolated
total = interpolated * ma + complement * mc

# %%
# The output of :math:`H_{\mathrm{proto}}\left(z^3\right)` feeds both paths. :math:`M_a(z)` filters
# it directly; :math:`M_c(z)` filters the difference between the delayed input and
# the prototype output. The two masked signals meet at the output summer.
total  # noqa: B018 -- Rich display in notebooks and Sphinx Gallery.

# %%
# Optimize the complete parallel structure from the initial stage designs.
pass_edge, stop_edge = (2 - 0.44) / 3, (2 - 0.36) / 3
spec = PiecewiseLinearObjective(
    [0, pass_edge, stop_edge, 1], [1, 1, 0, 0], [1, 2], points=121
)
designer = JointFIRDesigner(
    {"prototype": p, "mask_a": ma, "mask_c": mc, "total": total},
    total.objective(spec),
    p.constraint(dc),
)
initial = {
    prototype: hp[len(hp) // 2 :],
    mask_a: ha[len(ha) // 2 :],
    mask_c: hc[len(hc) // 2 :],
}
expanded = np.zeros(3 * (len(hp) - 1) + 1)
expanded[::3] = hp
complement_taps = -expanded.copy()
complement_taps[36] += 1
initial_response = np.convolve(expanded, ha) + np.convolve(complement_taps, hc)
result = designer.solve(
    "scip_direct", solver_options={"limits/time": 15}, initial_coefficients=initial
)
print(f"FRM termination: {result.solver.termination_condition}")
print(f"Sampled weighted peak error: {designer.objective_value:.6g}")

# %%
# Check the optimized family on a dense grid and compare with the starting
# response. A feasible incumbent after a time limit is not a global certificate.
frequencies = np.linspace(0, 1, 4097)
response = np.abs(designer.frequency_response("total", frequencies))
print(
    f"Dense-grid passband error: {np.max(abs(response[frequencies <= pass_edge] - 1)):.6g}"
)
print(f"Dense-grid stopband peak: {np.max(response[frequencies >= stop_edge]):.6g}")
fig, ax = plt.subplots()
freqz_fir(
    initial_response,
    freq_unit="fs",
    fs=2,
    ax=ax,
    style="magnitude",
    label="Initial masks",
)
freqz_fir(
    designer.get_impulse_response("total"),
    freq_unit="fs",
    fs=2,
    ax=ax,
    style="magnitude",
    label="Joint FRM design",
)
ax.set_xlabel("Normalized frequency (Nyquist = 1)")
spec.plot(ax, plot_db=True, plot_range=True)
ax.set_ylim(-70, 5)
ax.legend()
plt.show()

# %%
# Plot the interpolated model and both masks at the final sample rate to show
# the repeated model passbands and the regions selected by each mask.
joint_prototype = designer.get_impulse_response("prototype")
joint_expanded = np.zeros(3 * (len(joint_prototype) - 1) + 1)
joint_expanded[::3] = joint_prototype
fig, axes = plt.subplots(3, 1, figsize=(8, 10), layout="constrained")
for ax, (title, initial_taps, joint_taps) in zip(
    axes,
    [
        ("Model filter (interpolated)", expanded, joint_expanded),
        ("Masking filter A", ha, designer.get_impulse_response("mask_a")),
        ("Masking filter C", hc, designer.get_impulse_response("mask_c")),
    ],
    strict=True,
):
    freqz_fir(
        initial_taps,
        freq_unit="fs",
        fs=2,
        ax=ax,
        style="magnitude",
        label="Initial design",
    )
    freqz_fir(
        joint_taps,
        freq_unit="fs",
        fs=2,
        ax=ax,
        style="magnitude",
        label="Joint FRM design",
    )
    ax.set_xlabel("Normalized frequency (Nyquist = 1)")
    ax.set_title(title)
    ax.set_ylim(-70, 5)
    ax.legend()
plt.show()

# %%
fig, ax = plt.subplots(layout="constrained")
designer.plot_impulse_response("total", ax=ax)
ax.set_title("Combined masking-filter design")
plt.show()
