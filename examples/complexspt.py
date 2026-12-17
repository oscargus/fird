r"""
==========================================
One-sided complex bandpass with SPT digits
==========================================

As in :ref:`sphx_glr_examples_complexfir.py`, pass a band of positive
frequencies with a delayed unit response and reject its negative-frequency
image. Here the objective is to minimize the total number of nonzero
signed-power-of-two (SPT) digits in the real and imaginary tap components.
See :ref:`ref-spt2001` and :ref:`complex-spt` for the counting conventions.
"""

# sphinx_gallery_tags = ["Complex response", "Fixed-point", "Signed power of two"]

import matplotlib.pyplot as plt
import numpy as np

from fird import CoefficientDomain
from fird.bound import BoundSolver
from fird.constraint import (
    FractionalDelayConstraint,
    ResponseErrorConstraint,
    SPTTermConstraint,
)
from fird.designer import FIRDesigner
from fird.objective import SPTTermObjective

# %%
# Use wider transitions than the continuous-coefficient example so a short
# fixed-point filter suffices. Bound the complex error about the delayed
# target in the passband and about zero in the stopbands. Inscribed polygons
# keep both the coefficient-bound solves and the SPT design linear in the
# integer variables.
filter_order = 4
delay = filter_order / 2
stopband = np.r_[np.linspace(-1, -0.12, 23), np.linspace(0.92, 1, 3)]
pass_limit = 0.15
stop_limit = 0.16
pass_spec = FractionalDelayConstraint(
    (0.28, 0.52), delay, pass_limit, points=9, method="linear"
)
passband = pass_spec.frequencies
stop_spec = ResponseErrorConstraint(stopband, 0, stop_limit, method="linear")
settings = {
    "coefficient_domain": CoefficientDomain.COMPLEX,
    "symmetry": "none",
    "fractional_bits": 4,
}

bounder = BoundSolver(filter_order, [pass_spec, stop_spec], **settings)
bounder.solve()  # Raises unless every endpoint is solved to optimality.
component_bounds = bounder.to_bound()

# %%
# Show each component's lower and upper bounds in causal tap order, without
# mirroring: all taps are independent.
fig, axes = plt.subplots(2, 1, sharex=True, figsize=(7, 5), layout="constrained")
indices = np.arange(filter_order + 1)
for ax, bounds, label in (
    (axes[0], component_bounds.real, "Real"),
    (axes[1], component_bounds.imag, "Imaginary"),
):
    bounds.plot(ax, whole=False, label="Feasible interval", linewidth=3)
    ax.set(ylabel=f"{label} coefficient", xticks=indices)
    ax.grid(alpha=0.3)
axes[0].legend()
axes[1].set_xlabel("Tap index")
plt.show()

# %%
# Each real or imaginary component has its own two-digit budget.
fig, axes = plt.subplots(2, 1, figsize=(7, 6), layout="constrained")
for ax, bounds, label in zip(
    axes,
    (component_bounds.real, component_bounds.imag),
    ("Real", "Imaginary"),
    strict=True,
):
    bounds.plot_digit_options(
        ax, whole=False, fractional_bits=settings["fractional_bits"], max_spt_terms=2
    )
    ax.set_title(f"{label} tap digit options")
plt.show()

# %%
# The exported intervals restrict the digit search; they do not replace the
# response constraints. Allow up to two digits per real or imaginary component.
designer = FIRDesigner(
    filter_order,
    SPTTermObjective(),
    [pass_spec, stop_spec, SPTTermConstraint(per_coefficient_terms=2)],
    bounds=component_bounds,
    **settings,
)
designer.solve(assert_optimal=True)
print(f"Minimum total SPT digits: {designer.objective_value:g}")

# %%
# Check a separate dense grid. The magnitude envelope shows the band edges,
# but magnitude alone does not test the passband phase. Report the full
# complex passband error as well. Neither check certifies the intervals
# between samples.
dense = np.linspace(-1, 1, 8001)
response = designer.frequency_response(dense)
in_pass = (dense >= passband[0]) & (dense <= passband[-1])
in_stop = (dense <= -0.12) | (dense >= 0.92)
pass_target = pass_spec.target_response(dense[in_pass])
print(
    f"Dense-grid passband peak error: {max(abs(response[in_pass] - pass_target)):.6g}"
)
print(f"Dense-grid stopband peak magnitude: {max(abs(response[in_stop])):.6g}")

fig, axes = plt.subplots(2, 1, figsize=(8, 6), layout="constrained")
designer.plot_frequency_response(axes[0], dense, label="Magnitude")
pass_spec.plot(axes[0], component="magnitude_bounds", label="Passband limits")
stop_spec.plot(
    axes[0],
    component="magnitude_bounds",
    color="k",
    label="Stopband limits",
)
axes[0].set(
    xlim=(-1, 1), xlabel="Normalized frequency (Nyquist = 1)", ylabel="Magnitude"
)
axes[0].legend(loc="upper left")
center = len(passband) // 2
region = axes[0].inset_axes([0.10, 0.27, 0.25, 0.32])
pass_spec.plot_region(center, ax=region, color="k")
sample = designer.frequency_response(passband)[center]
region.plot(sample.real, sample.imag, "C0o")
region.set_title(f"Complex response at {passband[center]:g}", fontsize=9)
designer.plot_impulse_response(axes[1])
axes[1].legend()
for ax in axes:
    ax.grid(alpha=0.3)
plt.show()
