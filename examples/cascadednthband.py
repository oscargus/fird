r"""
=======================================
Zero-ISI fourth-band FIR from a cascade
=======================================

:ref:`Saramäki and Neuvo <ref-saramaki-neuvo1987>` build linear-phase
Nyquist filters by cascading Nyquist subfilters with different frequency
periodicities. For four samples per symbol, use two interpolation-by-two
stages. On the output clock their transfer function is

.. math::

   H(z) = A\left(z^2\right) B(z).

First minimize each stage's sampled stopband peak separately. Then use both
solutions to initialize a joint minimax fit of the cascade with fird, rather
than reproducing the paper's Remez-type algorithm. Zero
intersymbol interference (ISI) follows from the structure in either case.
"""

# sphinx_gallery_tags = ["Joint design", "Multistage", "Multirate", "Minimax", "Pulse shaping"]

import matplotlib.pyplot as plt
import numpy as np
import pyomo.environ as pyo
from scipy.signal import upfirdn

from fird.bound import Bound
from fird.designer import FIRDesigner
from fird.joint import FIRCoefficients, FIRView, JointFIRDesigner
from fird.objective import PiecewiseLinearObjective

# %%
# Use centered indices and interpolation gain: each stage has center tap one
# and all its other even-indexed taps are zero. With symmetric taps this makes
# the zero-phase amplitudes at complementary frequencies sum to two. Thus
# minimizing stopband ripple also controls passband ripple.
#
# The first stage's stopband edge of :math:`0.6` maps to :math:`0.3` on
# the output clock. Its stopband image ends at :math:`0.7`, where the
# second stage must take over. Frequencies below are normalized to the
# Nyquist frequency of the respective stage.
stages = []
stage_designs = []
fig, axes = plt.subplots(2, 1, layout="constrained")
for name, order, edge, ax in zip(("A", "B"), (30, 14), (0.6, 0.7), axes, strict=True):
    stopband = PiecewiseLinearObjective([edge, 1], [0, 0], points=201)
    design = FIRDesigner(order, stopband, unity_gain=True)
    center = order // 2
    for offset in range(0, center + 1, 2):
        tap, _ = design.coefficient_components(center + offset)
        design.problem.constraints.add(tap == int(offset == 0))
    pyo.assert_optimal_termination(design.solve())
    stages.append(design.get_impulse_response())
    stage_designs.append(design)
    design.plot_frequency_response(
        ax, np.linspace(0, 1, 2049), mode="signed", reference_delay=center
    )
    stopband.plot(ax, zero_phase=True, desired_line="r--")
    ax.set_xlim(0, 1)
    ax.set(
        ylabel=f"Stage {name} zero-phase amplitude",
        xlabel="Stage-local normalized frequency",
    )
plt.show()

# %%
# Let :math:`a,b,h` denote the centered stage and cascade taps. At a
# decision instant only the even taps of the second stage can contribute:
#
# .. math::
#
#    h[4k] = \sum_m a[m] b[4k-2m] = a[2k] = \delta[k].
#
# This identity holds for any choice of the free odd taps. Check every
# decision instant in the finite support, after accounting for causal delay.
a, b = stages
pulse = np.convolve(upfirdn([1.0], a, up=2), b)
lag = np.arange(len(pulse)) - len(pulse) // 2
decision = lag % 4 == 0
np.testing.assert_allclose(pulse[decision], lag[decision] == 0, atol=1e-10)
fig, ax = plt.subplots(layout="constrained")
ax.stem(lag, pulse)
ax.plot(
    lag[decision], pulse[decision], "ro", fillstyle="none", label="Decision instants"
)
ax.set(xlabel="Output samples from pulse center", ylabel="Impulse response")
ax.legend()
plt.show()

# %%
# Joint redesign
# --------------
# Instead of giving each stage its own stopband, minimize the peak of
# :math:`\left|A(2f)B(f)\right|` over the output stopband. Both stages can
# now trade attenuation where their stopbands overlap. Keep the same lengths
# and half-band structure: fix the center to one and all other even offsets
# to zero. Bound the free odd taps between minus one and one for the nonlinear
# solver. The independent coefficients and their starts run from the center out.
banks = []
start = {}
for taps in stages:
    independent = taps[len(taps) // 2 :]
    lower = -np.ones_like(independent)
    upper = np.ones_like(independent)
    lower[::2] = upper[::2] = 0
    lower[0] = upper[0] = 1
    bank = FIRCoefficients(len(taps) - 1, bounds=Bound(lower=lower, upper=upper))
    banks.append(bank)
    start[bank] = independent

first, second = map(FIRView, banks)
cascade = first.upsample(2) * second
stopband = PiecewiseLinearObjective([0.3, 1], [0, 0], points=201)
joint = JointFIRDesigner({"cascade": cascade}, cascade.objective(stopband))
result = joint.solve(
    "scip_direct", initial_coefficients=start, solver_options={"limits/nodes": 10}
)
# A node-limited run can return a feasible incumbent without proving optimality.
termination = result.solver.termination_condition
print(f"Joint solve: {termination}")
if (
    not pyo.check_optimal_termination(result)
    and termination != pyo.TerminationCondition.maxIterations
):
    raise RuntimeError(f"Unexpected joint solve termination: {termination}")
joint_pulse = joint.get_impulse_response("cascade")
np.testing.assert_allclose(joint_pulse[decision], lag[decision] == 0, atol=1e-8)

# %%
# Compare the two cascades on the same dense grid, normalizing both by
# the nominal interpolation gain of four. These measured peaks are not
# continuous-frequency guarantees. The stem plot retains physical tap units.
frequency = np.linspace(0, 1, 8193)
# Stage A runs at half the output rate. Wrap its doubled frequency onto
# the signed Nyquist interval before multiplying the two complex responses.
stage_a, stage_b = stage_designs
wrapped = np.where(2 * frequency <= 1, 2 * frequency, 2 * frequency - 2)
separate_response = stage_a.frequency_response(wrapped) * stage_b.frequency_response(
    frequency
)
fig, (spectrum, impulse) = plt.subplots(2, 1, layout="constrained")
for label, response in [
    ("Separate stages", separate_response),
    ("Joint design", joint.frequency_response("cascade", frequency)),
]:
    magnitude = abs(response) / 4
    peak = np.max(magnitude[frequency >= 0.3])
    print(f"{label}: dense-grid stopband attenuation {-20 * np.log10(peak):.2f} dB")
    spectrum.plot(frequency, 20 * np.log10(np.maximum(magnitude, 1e-8)), label=label)
stopband.plot(spectrum, desired_line=None, plot_range=True)
spectrum.set_xlim(0, 1)
spectrum.set(
    xlabel="Frequency normalized to output Nyquist", ylabel="Relative magnitude (dB)"
)
spectrum.legend()
impulse.stem(lag, joint_pulse)
impulse.set(xlabel="Output samples from pulse center", ylabel="Joint impulse response")
plt.show()
