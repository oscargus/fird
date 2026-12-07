r"""
=======================================
Complex FIR design with few SPT digits
=======================================

Minimize the total nonzero signed-power-of-two digits in the real and imaginary
coefficient components. First compute component intervals under the response
constraints, then reuse them in the SPT design on the same fixed-point grid.
The component formulation extends :ref:`SPT minimization <ref-spt2001>`;
see :ref:`complex-spt` for counting conventions.

Response bounds apply at design points. A separate dense grid checks the error
between those points without certifying a continuous-frequency bound.
"""

import matplotlib.pyplot as plt
import numpy as np
import pyomo.environ as pyo

from fird.bound import BoundSolver
from fird.constraint import ResponseErrorConstraint, SPTTermConstraint
from fird.designer import FIRDesigner
from fird.objective import SPTTermObjective

# %%
# The target contains independent complex taps, so both signs of frequency
# are specified. The physical coefficient gain is retained in the returned taps.
reference = np.array([0.5 + 0.25j, -0.25 + 0.5j])
frequencies = np.linspace(-1, 1, 9)
gain = 2
fractional_bits = 4
error_limit = 0.03
target = (
    np.polynomial.polynomial.polyval(np.exp(-1j * np.pi * frequencies), reference)
    / gain
)
specification = ResponseErrorConstraint(frequencies, target, error_limit)
settings = {
    "coefficient_domain": "complex",
    "fractional_bits": fractional_bits,
    "gain": gain,
}

bounder = BoundSolver(1, specification, **settings)
bounder.solve()  # Raises if any endpoint is not solved to optimality.
component_bounds = bounder.to_bound()

# %%
# The default counts both components. A per-coefficient budget is applied to
# each component separately; the objective counts their sum across all taps.
designer = FIRDesigner(
    1,
    SPTTermObjective(),
    [specification, SPTTermConstraint(per_coefficient_terms=2)],
    bounds=component_bounds,
    **settings,
)
pyo.assert_optimal_termination(designer.solve())
coefficients = designer.get_impulse_response()
print(f"Physical coefficients: {coefficients}")
print(f"Total SPT component digits: {designer.objective_value:g}")

dense = np.linspace(-1, 1, 2001)
desired = (
    np.polynomial.polynomial.polyval(np.exp(-1j * np.pi * dense), reference) / gain
)
error = abs(designer.frequency_response(dense) - desired)
print(f"Dense-grid peak complex error: {error.max():.6g}")

fig, axes = plt.subplots(2, 1, figsize=(8, 6), layout="constrained")
axes[0].plot(dense, error, label="Complex-response error")
axes[0].plot(
    frequencies,
    specification.error_bounds / specification.weights,
    "k.",
    label="Design-point limit",
)
axes[0].set(xlabel="Frequency / Nyquist", ylabel="Error magnitude")
# Inspect the actual complex response and its admissible disk at DC.
dc_index = np.flatnonzero(frequencies == 0).item()
dc_response = designer.frequency_response(frequencies[dc_index : dc_index + 1])[0]
region_ax = axes[0].inset_axes([0.63, 0.30, 0.31, 0.46])
specification.plot_region(region_ax, dc_index, color="k", linewidth=1)
region_ax.plot(dc_response.real, dc_response.imag, "o", markersize=4)
region_ax.set(xlabel="Real", ylabel="Imaginary", title="Response at DC")
indices = np.arange(len(coefficients))
axes[1].stem(
    indices - 0.05, coefficients.real, linefmt="C0-", markerfmt="C0o", label="Real"
)
axes[1].stem(
    indices + 0.05, coefficients.imag, linefmt="C1-", markerfmt="C1s", label="Imaginary"
)
axes[1].set(xlabel="Tap index", ylabel="Coefficient")
for ax in axes:
    ax.grid(alpha=0.3)
axes[0].legend(loc="center left")
axes[1].legend()
plt.show()
