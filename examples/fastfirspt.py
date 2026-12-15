"""
========================================
Minimum-SPT two-parallel fast FIR design
========================================

Compare the minimum signed-digit counts for the sum and difference forms of a
two-parallel fast FIR algorithm under the same lowpass specification.
For the fast filtering algorithms, see :ref:`ref-mou-duhamel1991`.
The coefficient optimization follows :ref:`ref-gustafsson-wanhammar2004-polyphase`,
who minimize the number of signed-power-of-two terms in the implemented branches.
"""

# sphinx_gallery_tags = ["Fast FIR", "Fixed-point", "Coefficient bounds", "Signed power of two"]

import matplotlib.pyplot as plt
import numpy as np
import pyomo.environ as pyo

from fird.bound import Bound, BoundSolver
from fird.constraint import PiecewiseLinearConstraint
from fird.designer import FIRDesigner
from fird.fastfir import FastFIRBoundSolver, FastFIRObjective, ffa2

# %%
# Sum form. The subfilters combine the polyphase responses :math:`E_0(z)`
# and :math:`E_1(z)`; :math:`z^{-1}` delays a signal by one block.
ffa2("+")

# %%
# Difference form. Minus signs on incoming edges identify subtracted signals.
ffa2("-")

# %%
# First bound the independent prototype taps on their fixed-point grid.
# Keep the sampled response constraints in the final design: independent
# intervals discard correlations between taps.
orders = (9, 10)
bits = 5
spec = PiecewiseLinearConstraint(
    [0, 0.22, 0.58, 1], [1, 1, 0, 0], [0.09, 0.09], points=31
)
# For each order, reuse the prototype bounds across both forms. Bound each
# algorithm's branches separately before constructing its folded digit model.
designs = {}
prototype_bounds = {}
for order in orders:
    bounder = BoundSolver(order, spec, fractional_bits=bits)
    for result in bounder.solve():
        pyo.assert_optimal_termination(result)
    prototype_bounds[order] = bounder.to_bound()
    for variant in ("+", "-"):
        algorithm = ffa2(variant)
        algorithm.verify()
        branch_bounder = FastFIRBoundSolver(algorithm, bounder)
        for result in branch_bounder.solve():
            pyo.assert_optimal_termination(result)
        designer = FIRDesigner(
            order,
            FastFIRObjective(algorithm, branch_bounds=branch_bounder),
            spec,
            fractional_bits=bits,
            bounds=prototype_bounds[order],
        )
        pyo.assert_optimal_termination(designer.solve())
        designs[order, variant] = algorithm, branch_bounder.get_bounds(), designer

# %%
# The prototype bounds are shared, but the optimized taps and the combined
# branch bounds depend on the form. Dots show the optimized coefficients.
fig, axes = plt.subplots(
    len(designs), 2, figsize=(10, 13), sharex="col", sharey="col", layout="constrained"
)
for (prototype_ax, branch_ax), (
    (order, variant),
    (algorithm, branch_bounds, designer),
) in zip(axes, designs.items(), strict=True):
    taps = designer.get_impulse_response()
    prototype_bounds[order].plot(prototype_ax, whole=True, color="0.65", linewidth=3)
    prototype_ax.plot(np.arange(len(taps)), taps, "k.", label="Optimized tap")
    prototype_ax.set(
        title=f"Prototype tap bounds (order {order}, {variant})", ylabel="Coefficient"
    )
    prototype_ax.legend()
    combined = "Sum" if variant == "+" else "Difference"
    branches = algorithm.branch_coefficients(taps)
    for b, (name, values) in enumerate(
        zip(("Even", "Odd", combined), branches, strict=True)
    ):
        x = np.arange(len(values)) + (b - 1) * 0.18
        lower, upper = zip(
            *(branch_bounds[b, k] for k in range(len(values))), strict=True
        )
        color = f"C{b}"
        branch_ax.vlines(x, lower, upper, color=color, label=name)
        branch_ax.plot(x, lower, "_", color=color)
        branch_ax.plot(x, upper, "_", color=color)
        branch_ax.plot(x, values, ".", color=color)
    branch_ax.set(
        title=f"Implemented branch bounds (order {order}, {variant})",
        ylabel="Coefficient",
        xticks=np.arange(max(map(len, branches))),
    )
    branch_ax.legend()
axes[-1, 0].set_xlabel("Causal tap index")
axes[-1, 1].set_xlabel("Local tap index")
plt.show()

# %%
# Inspect the implemented multipliers, one row per folded multiplier site. Each
# label identifies its branch and local tap index.
for (order, variant), (algorithm, branch_bounds, _) in designs.items():
    groups = algorithm.multiplier_groups(order + 1, fold=True)
    sites = sorted(site for group in groups for site in group)
    lower, upper = zip(*(branch_bounds[site] for site in sites), strict=True)
    fig, ax = plt.subplots(layout="constrained")
    Bound(lower=lower, upper=upper).plot_digit_options(
        ax, whole=False, fractional_bits=bits
    )
    ax.set_yticks(range(len(sites)), [f"{b}:{k}" for b, k in sites])
    ax.set(
        ylabel="Branch:tap", title=f"Branch digit options (order {order}, {variant})"
    )
    plt.show()

# %%
# Compare all four optimized responses against the same frequency specification.
fig, axes = plt.subplots(
    len(designs), 2, figsize=(10, 13), sharex="col", sharey="col", layout="constrained"
)
for (response_ax, impulse_ax), ((order, variant), (_, _, designer)) in zip(
    axes, designs.items(), strict=True
):
    designer.plot_frequency_response(response_ax, mode="db")
    spec.plot(response_ax, plot_db=True)
    response_ax.set_xlim(0, 1)
    response_ax.set_ylim(-50, 5)
    response_ax.set_title(f"Frequency response (order {order}, {variant})")
    designer.plot_impulse_response(impulse_ax)
    impulse_ax.set_title(f"Impulse response (order {order}, {variant})")
plt.show()

# %%
# Implementation complexity
# -------------------------
# Symmetries are listed for the even phase, odd phase and combined branch,
# respectively. Nonzeros count active folded multiplier sites, not distinct
# coefficient values. Only SPT terms are minimized. Adders, subtracters and
# word registers below cover pre/post-processing, not subfilter arithmetic.
print("Order  Form  Branch symmetries     Nonzeros  SPT  Add  Sub  Reg")
for (order, variant), (algorithm, _, designer) in designs.items():
    taps = designer.get_impulse_response()
    branches = algorithm.branch_coefficients(taps)
    groups = algorithm.multiplier_groups(len(taps), fold=True)
    nonzeros = sum(branches[b][k] != 0 for group in groups for b, k in group)
    symmetry = "/".join(algorithm.branch_symmetries(len(taps)))
    counts = algorithm.processing_counts(taps=taps)
    add, sub, reg = (
        counts["pre"][key] + counts["post"][key]
        for key in ("adders", "subtracters", "registers")
    )
    print(
        f"{order:5}  {variant:>4}  {symmetry:20}  {nonzeros:7}  "
        f"{designer.objective_value:3.0f}  {add:3}  {sub:3}  {reg:3}"
    )
