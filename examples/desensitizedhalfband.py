r"""
====================================
Desensitized half-band FIR with SPTs
====================================

Keep :math:`\left(1+z^{-1}\right)\left(1+z^{-1}\right)` as an exact factor
and minimize the number of signed-power-of-two (SPT) terms in the remaining
symmetric FIR. This illustrates the Nyquist-zero factorization discussed in
:ref:`ref-willson2010`. The factor has a double zero at Nyquist, so changing
the quantized coefficients of the remaining filter cannot move that zero.
"""

# sphinx_gallery_tags = ["Multistage", "Fixed-point", "Coefficient bounds", "Signed power of two"]

import matplotlib.pyplot as plt
import numpy as np
import pyomo.environ as pyo
from scipy.signal import freqz

from fird.bound import Bound, BoundSolver
from fird.constraint import NyquistConstraint, PiecewiseLinearConstraint
from fird.designer import FIRDesigner
from fird.objective import SPTTermObjective

# %%
# A one-sample delay makes the fixed factor causal, with taps
# :math:`\left[1,2,1\right]`. Its zero-phase amplitude is
# :math:`4\cos^2\left(\frac{\pi f}{2}\right)`, where :math:`f` is
# normalized to Nyquist. Apply both the band mask and the exact half-band
# identity to the product. Its center tap must be :math:`\frac{1}{2}` and
# the other taps at even offsets from the center must vanish. Only the
# independent residual coefficients contribute to the SPT cost.
factor = [1, 2, 1]
residual_order = 8
center = (residual_order + len(factor) - 1) // 2
pass_edge = 0.32
stop_edge = 1 - pass_edge
specification = PiecewiseLinearConstraint(
    [0, pass_edge, stop_edge, 1], [1, 1, 0, 0], [0.04, 0.04], points=65
)
# %%
# Within the original tap limits, minimize and maximize each independent
# residual coefficient on the design grid subject to both cascade constraints.
fractional_bits = 8
total_constraints = [specification, NyquistConstraint(2)]
bound_solver = BoundSolver(
    residual_order,
    total_constraints=total_constraints,
    cascade_filter=factor,
    fractional_bits=fractional_bits,
    bounds=Bound(lower=-0.5, upper=0.5),
    unity_gain=True,
)
for result in bound_solver.solve():
    pyo.assert_optimal_termination(result)
residual_bounds = bound_solver.to_bound()

# %%
# These digit choices reflect the tightened interval for each residual tap.
fig, ax = plt.subplots(layout="constrained")
residual_bounds.plot_digit_options(ax, whole=False, fractional_bits=fractional_bits)
ax.set_title("Residual tap digit options")
plt.show()

# %%
# Use the computed bounds to build the SPT model. Keep both cascade
# constraints: individually feasible tap values need not be feasible together.
designer = FIRDesigner(
    residual_order,
    SPTTermObjective(),
    total_constraints=total_constraints,
    cascade_filter=factor,
    fractional_bits=fractional_bits,
    bounds=residual_bounds,
    unity_gain=True,
)
pyo.assert_optimal_termination(designer.solve())
residual_taps = designer.get_impulse_response()
taps = np.convolve(factor, residual_taps)
print("Residual coefficients:", residual_taps)
print(
    f"Minimum SPT terms in the independent residual taps: {designer.objective_value:.0f}"
)

# %%
# Evaluate the reconstructed cascade on a separate dense grid. Its largest
# passband error and stopband magnitude should agree by complementarity:
# :math:`A\left(f\right)+A\left(1-f\right)=1`.
frequency = np.linspace(0, 1, 4097)
omega = np.pi * frequency
_, response = freqz(taps, worN=omega)
amplitude = (response * np.exp(1j * center * omega)).real
np.testing.assert_allclose(amplitude + amplitude[::-1], 1, atol=1e-10, rtol=0)
print(
    f"Dense-grid passband error: {max(abs(amplitude[frequency <= pass_edge] - 1)):.5f}"
)
print(f"Dense-grid stopband peak: {max(abs(amplitude[frequency >= stop_edge])):.5f}")

fig, ax = plt.subplots(layout="constrained")
designer.plot_frequency_response(
    ax, frequency, mode="signed", reference_delay=center, label="Factored half-band FIR"
)
specification.plot(ax, zero_phase=True, deviation_line="r--")
ax.set_xlim(0, 1)
ax.set(xlabel="Normalized frequency (Nyquist = 1)", ylabel="Zero-phase amplitude")
ax.legend()
plt.show()

# %%
fig, ax = plt.subplots(layout="constrained")
ax.stem(np.arange(len(taps)), taps)
ax.set(
    xlabel="Tap index",
    ylabel="Coefficient",
    title="Complete half-band impulse response",
)
plt.show()
