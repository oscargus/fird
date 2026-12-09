"""
====================
Sparse filter design
====================

Sparse filters can be easily designed.
You just need to decide if you want to minimize the approximation error
subject to complexity of minimize the complexity subject to the approximation error.
"""

# sphinx_gallery_tags = ["Minimax", "Sparse filters"]

from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pyomo.environ as pyo
from mplsignal import freqz_fir

from fird.bound import BoundSolver
from fird.constraint import MaxNonzeroCoefficientsConstraint, PiecewiseLinearConstraint
from fird.designer import FIRDesigner
from fird.objective import (
    L1CoefficientsObjective,
    MaxNonzeroCoefficientsObjective,
    PiecewiseLinearObjective,
)

# %%
#
# Let us start by designing a lowpass filter of order 31, but with at most ten of the sixteen variables/coefficients being zero (20 of the 32 taps due to symmetry).
o = PiecewiseLinearObjective([0, 0.2, 0.37, 1], [1, 1, 0, 0])
c = MaxNonzeroCoefficientsConstraint(10)
limited = FIRDesigner(31, o, c)
start = perf_counter()
limited.solve()
print(f"Ten-coefficient limit solve: {perf_counter() - start:.3f} s")
h31_10 = limited.get_impulse_response()
fig, ax = plt.subplots()
freqz_fir(h31_10, freq_unit="fs", fs=2, ax=ax, style="magnitude")
ax.set_xlabel("Normalized frequency (Nyquist = 1)")
o.plot(ax, frequency_scale=1, plot_db=True, plot_range=True)
ax.set_ylim(-60, 5)
fig.suptitle("Sparse filter with at most 10 non-zero coefficients")
plt.show()


# %%
# The alternative is to design a filter of order 31 minimizing the number of non-zero coefficients subject to a given approximation error.
c = PiecewiseLinearConstraint([0, 0.2, 0.37, 1], [1, 1, 0, 0], [0.01, 0.01])
o = MaxNonzeroCoefficientsObjective()

d = FIRDesigner(31, o, c)
start = perf_counter()
d.solve()
print(f"Minimum-nonzero solve without prior bounding: {perf_counter() - start:.3f} s")
h31_sparse = d.get_impulse_response()
fig, ax = plt.subplots()
freqz_fir(h31_sparse, freq_unit="fs", fs=2, ax=ax, style="magnitude")
ax.set_xlabel("Normalized frequency (Nyquist = 1)")
c.plot(ax, frequency_scale=1, plot_db=True, desired_line=None, deviation_line="r--")
ax.set_ylim(-60, 5)
fig.suptitle("Sparse filter with at most $-40$ dB approximation error.")
plt.show()

# %%
# The impulse responses of the designed filters can be examined to see the sparsity.
print("Non-zero filter taps in h31_10:", np.count_nonzero(~np.isclose(h31_10, 0)))
print(
    "Non-zero filter taps in h31_sparse:", np.count_nonzero(~np.isclose(h31_sparse, 0))
)

fig, ax = plt.subplots(2, 1, layout="constrained")
limited.plot_impulse_response(ax[0])
ax[0].set_title("Impulse response of h31_10")
d.plot_impulse_response(ax[1])
ax[1].set_title("Impulse response of h31_sparse")
plt.show()

# %%
# It is also possible to convert between constraints and objectives. For instance, the previous design can be done by converting the constraint to an objective.
cconv = o.to_constraint(10)
oconv = c.to_objective()
d = FIRDesigner(31, oconv, cconv)
start = perf_counter()
d.solve()
print(f"Converted ten-coefficient limit solve: {perf_counter() - start:.3f} s")
h31_10_conv = d.get_impulse_response()

# %%
# The results asshould be the the same.
np.testing.assert_allclose(h31_10, h31_10_conv)

# %%
# It is also possible to approximate a sparse design by minimizing the L1-norm of the coefficients.
# This will avoid the potentially costly integer programming.
o = L1CoefficientsObjective()
d = FIRDesigner(31, o, c)
d.solve()
h31_l1 = d.get_impulse_response()
fig, ax = plt.subplots(2, 1, layout="constrained")
freqz_fir(h31_l1, freq_unit="fs", fs=2, ax=ax[0], style="magnitude")
ax[0].set_xlabel("Normalized frequency (Nyquist = 1)")
c.plot(ax[0], frequency_scale=1, plot_db=True, desired_line=None, deviation_line="r--")
ax[0].set_ylim(-60, 5)
d.plot_impulse_response(ax[1])
fig.suptitle("L1-norm minimized filter with at most $-40$ dB approximation error.")
plt.show()
print("Non-zero filter taps in h31_l1:", np.count_nonzero(~np.isclose(h31_l1, 0)))

# %%
# We can tighten the earlier minimum-nonzero problem by first bounding each
# coefficient under the same passband and stopband constraints. Any interval
# that excludes zero identifies a coefficient that every feasible filter needs.
bound_solver = BoundSolver(31, c)
start = perf_counter()
bound_solver.solve()
bounding_time = perf_counter() - start
print(f"Coefficient bounding: {bounding_time:.3f} s")
bounds = bound_solver.to_bound()

fig, ax = plt.subplots()
bounds.plot(ax, whole=False, linewidth=4)
ax.axhline(0, color="k", linewidth=0.8)
ax.set(
    xlabel="Independent coefficient index (center outwards)",
    ylabel="Coefficient value",
    title="Feasible coefficient ranges",
)
plt.show()

# %%
# Supply the ranges to the same sparsity optimization. Keep the frequency
# constraints: coefficients inside their individual ranges need not form a
# feasible filter when combined.
bounded = FIRDesigner(31, MaxNonzeroCoefficientsObjective(), c, bounds=bounds)
start = perf_counter()
result = bounded.solve()
bounded_solve_time = perf_counter() - start
pyo.assert_optimal_termination(result)
print(f"Minimum-nonzero solve with coefficient bounds: {bounded_solve_time:.3f} s")
print(
    f"Bounding and bounded solve combined: {bounding_time + bounded_solve_time:.3f} s"
)
h31_bounded = bounded.get_impulse_response()
print(
    "Non-zero filter taps in bounded design:",
    np.count_nonzero(~np.isclose(h31_bounded, 0)),
)

fig, ax = plt.subplots()
bounded.plot_impulse_response(ax)
ax.set_title("Minimum-nonzero design with coefficient bounds")
plt.show()
