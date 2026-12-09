r"""
====================================
Desensitized half-band FIR with SPTs
====================================

Keep :math:`\left(1+z\right)\left(1+z^{-1}\right)` as an exact factor
and minimize the number of signed-power-of-two (SPT) terms in the remaining
symmetric FIR. This illustrates the Nyquist-zero factorization discussed in
:ref:`ref-willson2010`. The factor has a double zero at Nyquist, so changing
the quantized coefficients of the remaining filter cannot move that zero.
"""

# sphinx_gallery_tags = ["Multistage", "Fixed-point", "Signed power of two"]

import matplotlib.pyplot as plt
import numpy as np
import pyomo.environ as pyo
from scipy.signal import freqz

from fird.bound import Bound
from fird.constraint import PiecewiseLinearConstraint
from fird.designer import FIRDesigner
from fird.objective import SPTTermObjective

# %%
# A one-sample delay makes the fixed factor causal, with taps
# :math:`\left[1,2,1\right]`. Its zero-phase amplitude is
# :math:`4\cos^2\left(\frac{\pi f}{2}\right)`, where :math:`f` is
# normalized to Nyquist. Include it in the band constraints but charge SPT
# terms only for the independent coefficients of the residual filter.
factor = [1, 2, 1]
residual_order = 8
center = (residual_order + len(factor) - 1) // 2
pass_edge = 0.32
stop_edge = 1 - pass_edge
specification = PiecewiseLinearConstraint(
    [0, pass_edge, stop_edge, 1], [1, 1, 0, 0], [0.04, 0.04], points=65
)
designer = FIRDesigner(
    residual_order,
    SPTTermObjective(),
    specification,
    cascade_filter=factor,
    fractional_bits=8,
    bounds=Bound(lower=-0.5, upper=0.5),
    unity_gain=True,
)

# %%
# Enforce the half-band identity on the *product*, not the residual: the
# center tap is :math:`\frac{1}{2}` and the other taps at even offsets from
# the center vanish. Symmetry supplies the right half. These linear
# convolution rows give the signed zero-phase amplitude its complementarity,
# :math:`A(f)+A(1-f)=1`, including between design frequencies.
residual = [designer.coefficient_components(i)[0] for i in range(residual_order + 1)]
for n in range(center, -1, -2):
    product_tap = sum(
        value * residual[n - k] for k, value in enumerate(factor) if n >= k
    )
    designer.problem.constraints.add(product_tap == (0.5 if n == center else 0))

pyo.assert_optimal_termination(designer.solve())
residual_taps = designer.get_impulse_response()
taps = np.convolve(factor, residual_taps)
print("Residual coefficients:", residual_taps)
print(
    f"Minimum SPT terms in the independent residual taps: {designer.objective_value:.0f}"
)

# %%
# Evaluate the reconstructed cascade on a separate dense grid. Its largest
# passband error and stopband magnitude should agree by complementarity.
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
ax.plot(frequency, amplitude, label="Factored half-band FIR")
specification.plot(ax, frequency_scale=1, zero_phase=True, deviation_line="r--")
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
