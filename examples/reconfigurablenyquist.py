r"""
Reconfigurable two-stage Nyquist filters
========================================

One pair of Farrow banks serves three interpolation factors without
redesign. We jointly optimize the transmitter and use its matched receiver,
as in :ref:`Eghbali and Johansson <ref-reconfigurable-nyquist>`, Table 1,
first row. This is not a cascade of two independently Nyquist stages: the
stopband and Nyquist constraints apply to the complete matched pulse.
"""

# sphinx_gallery_tags = ["Farrow", "Multirate", "Multistage", "Joint design", "Minimax", "Pulse shaping"]

from itertools import product

import matplotlib.pyplot as plt
import numpy as np
import pyomo.environ as pyo
from scipy.signal import freqz, upfirdn

from fird.multirate import MultirateComponentMinimaxDesigner, MultirateSignal

# %%
# Equations (20)-(26) specify a separate symmetric phase-zero filter and
# alternate symmetric and antisymmetric Farrow branches for the other phases.
# Each column below is the impulse response of one independent coefficient:
# the same coefficient vector applies at both rates. The factor of six in the polynomial
# argument rescales the unknown coefficients, not the polynomial space. For
# counting operations we map back to the paper's original polynomial basis.
modes = [(2, 2), (2, 3), (3, 3)]
rolloff, limit = 0.25, 0.01


def tap_basis(rate: int, order: int, degree: int) -> np.ndarray:
    """Map independent branch taps to the causal stage impulse response."""
    length = order + 1
    columns = []
    for index in range(length // 2 + 1):
        phase = np.zeros(length + 1)
        phase[[index, -1 - index]] = 1
        taps = np.zeros(rate * length + 1)
        taps[::rate] = phase
        columns.append(taps)
    for power, index in product(range(degree + 1), range(length // 2)):
        branch = np.zeros(length)
        branch[index], branch[-1 - index] = 1, (-1) ** power
        taps = np.zeros(rate * length + 1)
        for phase_index in range(1, rate):
            scaled_shift = 3 * (rate - 2 * phase_index) / rate
            taps[phase_index::rate] = scaled_shift**power * branch
        columns.append(taps)
    return np.column_stack(columns)


first = {rate: tap_basis(rate, 7, 2) for rate in (2, 3)}
second = {rate: tap_basis(rate, 3, 1) for rate in (2, 3)}
split = first[2].shape[1]


# %%
# Start near a sparse rate-normalized fit, with the second stage's center
# deliberately perturbed. These are not published coefficients. The rows
# below are the independent taps of phase zero followed by the polynomial
# branches in ascending degree. Retain the zero pattern, but let both banks
# move together within a radius of 0.02 per free coefficient to keep the
# gallery solve short. Fix the first phase-zero center to select the gain
# split between stages. The factor of :math:`\frac{1}{L_u}` per stage is an
# explicit gain convention, not a factor in (23) or (24).
start = np.concatenate(
    (
        [0.011, -0.049, 0.168, -0.119, 1],
        [0, 0.017, -0.241, 0.393],
        [-0.003, 0, 0.014, -0.064],
        [0, 0, 0.086, 0],
        [-0.023, 0.319, 0.887],
        [0.106, 0.627],
        [-0.079, -0.116],
    )
)
design = MultirateComponentMinimaxDesigner()
coefficients = [
    float(value)
    if value == 0 or i == 4
    else design.coefficient(value - 0.02, value + 0.02, initial=value)
    for i, value in enumerate(start)
]
first = {rate: basis / rate for rate, basis in first.items()}
second = {rate: basis / rate for rate, basis in second.items()}
source = design.input_signal(allow_bilinear=True)

# %%
# Equation (9) is bilinear in the shared stage coefficients. Materialize
# its independent symmetric taps once per mode. Reuse those *same variables*
# in the transmitter and matched receiver: the model then needs only
# quadratic defining constraints, not a fourth-degree response path.
# Seek feasibility on a tightened grid, not a proof of minimum complexity.
for l1, l2 in modes:
    rate = l1 * l2
    stage1 = first[l1] @ coefficients[:split]
    stage2 = second[l2] @ coefficients[split:]
    tx = source.upsample(l1).fir(stage1).upsample(l2).fir(stage2)
    (row,) = tx.phase_responses()
    order = int(max(row))
    half = design.materialize_taps(row[n] for n in range(order // 2 + 1))
    root = half + half[-2::-1]
    full_rate = source.fir(root)
    stop = np.linspace((1 + rolloff) / rate, 1, 24 * rate)
    design.add_response_bound(full_rate, stop, np.zeros_like(stop), np.sqrt(0.009))
    matched = (
        source.upsample(rate)
        .fir(root)
        .fir(root[::-1])
        .downsample(rate, phase=order % rate)
    )
    grid = np.linspace(0, 1, 33)
    target = np.exp(-1j * np.pi * grid * (order // rate)) / rate
    design.add_response_bound(matched, grid, target, 0.009 / rate)

design.solve()
taps = design.tap_values(coefficients)


# %%
# Independently assemble the taps at the final clock using (9) and convolve
# with the matched receiver. For (14), center the result *before* selecting
# symbol-spaced taps: this also handles modes whose delay is not an integer
# number of symbols. The frequency response of those samples times the
# interpolation factor is the phase-aligned alias sum.
def active_products(bank: np.ndarray, rate: int, length: int) -> int:
    """Count independent nontrivial products after skipping inactive branches."""
    # Phase zero has length/2 + 1 independent taps; branch zero has length/2.
    active = bank[: length + 1] if rate == 2 else bank
    return int(np.count_nonzero((active != 0) & (abs(active) != 1)))


freq = np.linspace(0, 1, 8193)
counts = []
active_counts = []
costs_per_output = []
fig, axes = plt.subplots(2, 1, layout="constrained")
for l1, l2 in modes:
    rate = l1 * l2
    h1 = first[l1] @ taps[:split]
    h2 = second[l2] @ taps[split:]
    h = upfirdn(h2, h1, up=l2)
    pulse = np.convolve(h, h[::-1])
    delay = len(h) - 1
    sampled = pulse[delay % rate :: rate]
    lag = (delay - delay % rate) // rate
    alias = (
        rate * freqz(sampled, worN=np.pi * freq)[1] * np.exp(1j * np.pi * freq * lag)
    )
    # Transpose the interpolator to obtain the matched two-stage receiver.
    tx = MultirateSignal().upsample(l1).fir(h1).upsample(l2).fir(h2)
    rx = (
        tx.fir(h2[::-1])
        .downsample(l2)
        .fir(h1[::-1])
        .downsample(l1, phase=(delay // l2) % l1)
    )
    (transfer,) = rx.alias_responses(freq)
    np.testing.assert_allclose(
        rate * transfer * np.exp(1j * np.pi * freq * lag), alias, atol=1e-12
    )
    stop_edge = (1 + rolloff) / rate
    check = np.unique(np.r_[freq, stop_edge])
    power = abs(freqz(pulse, worN=np.pi * check)[1])
    stop_peak = max(power[check >= stop_edge])
    alias_peak = max(abs(alias - 1))
    # Equations (37)-(38): fixed nonzero taps count once per independent
    # coefficient. The paper also counts each nontrivial phase multiplier.
    c1, c2 = np.count_nonzero(taps[:split]), np.count_nonzero(taps[split:])
    cost = c1 + 4 * (l1 == 3) + l1 * (c2 + 2 * (l2 == 3))
    # An alternative implementation uses the scaled polynomial basis above.
    # At rate two only phase zero and the constant Farrow branch run. At
    # rate three all branches run, but their mixing weights are signs or
    # unity. Mirrored taps use one product after a pre-add or pre-subtract.
    active_cost = active_products(taps[:split], l1, 8) + l1 * active_products(
        taps[split:], l2, 4
    )
    active_counts.append(active_cost)
    counts.append(cost)
    costs_per_output.append(cost / rate)
    print(
        f"{l1} x {l2}: Nyquist {alias_peak:.6f}, stopband {stop_peak:.6f}, "
        f"{cost} paper-convention, {active_cost} active multiplications/input sample"
    )
    assert max(alias_peak, stop_peak) < limit
    axes[0].plot(check, 20 * np.log10(np.maximum(power, 1e-8)), label=f"{l1} x {l2}")
    axes[1].plot(freq, alias.real - 1, label=f"{l1} x {l2}")
axes[0].axhline(20 * np.log10(limit), color="k", linestyle=":")
axes[0].set(
    xlabel="Frequency / output Nyquist", ylabel="Matched magnitude (dB)", ylim=(-90, 2)
)
axes[0].legend()
axes[1].axhline(limit, color="k", linestyle=":")
axes[1].axhline(-limit, color="k", linestyle=":")
axes[1].set(xlabel="Frequency / input Nyquist", ylabel="Centered alias sum minus one")
plt.show()
print(
    f"Paper-convention sum across modes: {sum(counts)} (paper: 63); mean multiplications/output: "
    f"{np.mean(costs_per_output):.4f} (paper: 3.3796)"
)

# %%
# The alternative count bypasses the unit center coefficient and unused
# branches. In the scaled basis the two noncentral phases at rate three
# use opposite signs on odd branches and agree on even branches; no phase
# multipliers are needed. This is a different implementation from the
# one counted in Table 1, not a revised count for the published design.
print(f"Active-product sum across modes: {sum(active_counts)}")

# %%
# Show the final matched impulse response for the last mode. Highlight the
# decision instants relative to the center rather than to the first tap.
fig, ax = plt.subplots(layout="constrained")
lags = np.arange(len(pulse)) - delay
ax.stem(lags, pulse)
ax.plot(lags[lags % rate == 0], sampled, "o", label="Decision instants")
ax.set(
    xlabel="Final-clock samples from pulse center", ylabel="Matched impulse response"
)
ax.legend()
plt.show()

# %%
# The fixed-support fit uses more multiplications than the published sparse
# design. Unlike Algorithm 1, this solve does not search for a sparse support.
# The reported counts exclude the external mode normalization; the dense
# grid check does not certify the intervals between samples.

# %%
# Minimize the independent coefficient norm
# -----------------------------------------
# Keep both sampled ripple bounds in all three modes. Change only the
# objective on the existing fird model: minimize the unweighted L1 norm of
# the independent phase-zero and Farrow coefficients in the scaled basis.
# Count each symmetry pair once, not once per tap or once per mode. This is
# not the paper's iterative reweighted objective or a multiplier count.
# Use a node budget so the gallery reports a feasible incumbent, not a
# claim of global optimality.
model = next(c.model() for c in coefficients if not isinstance(c, float))
model.absolute = pyo.Var(range(len(coefficients)), domain=pyo.NonNegativeReals)
model.envelope = pyo.ConstraintList()
for i, coefficient in enumerate(coefficients):
    model.absolute[i].set_value(abs(taps[i]))
    model.envelope.add(model.absolute[i] >= coefficient)
    model.envelope.add(model.absolute[i] >= -coefficient)
model.objective.set_value(sum(model.absolute.values()))
solver = pyo.SolverFactory("scip_direct")
result = solver.solve(model, options={"limits/nodes": 10}, load_solutions=False)
if not len(result.solution) or (
    not pyo.check_optimal_termination(result)
    and result.solver.termination_condition != pyo.TerminationCondition.maxIterations
):
    raise RuntimeError(f"No usable L1 incumbent: {result.solver.termination_condition}")
model.solutions.load_from(result)
l1_taps = design.tap_values(coefficients)
print(
    f"Independent coefficient L1: {sum(abs(taps)):.5f} to {sum(abs(l1_taps)):.5f} "
    f"({result.solver.termination_condition})"
)
fig, axes = plt.subplots(len(modes), 1, layout="constrained")
for (l1, l2), ax in zip(modes, axes, strict=True):
    rate = l1 * l2
    root = upfirdn(second[l2] @ l1_taps[split:], first[l1] @ l1_taps[:split], up=l2)
    pulse = np.correlate(root, root, mode="full")
    center = len(root) - 1
    stop = np.linspace((1 + rolloff) / rate, 1, 8193)
    stop_peak = max(abs(freqz(pulse, worN=np.pi * stop)[1]))
    samples = pulse[center % rate :: rate]
    alias = rate * freqz(samples, worN=np.pi * freq)[1]
    error = max(abs(alias * np.exp(1j * np.pi * freq * (center // rate)) - 1))
    print(f"L1 fit {l1} x {l2}: Nyquist {error:.6f}, stopband {stop_peak:.6f}")
    assert max(error, stop_peak) < limit
    ax.stem(np.arange(len(pulse)) - center, pulse)
    ax.set_ylabel(f"{l1} x {l2}")
axes[-1].set_xlabel("Output samples from matched pulse center")
plt.show()
