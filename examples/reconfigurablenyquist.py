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
from shutil import which

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import freqz, upfirdn

from fird.constraint import NyquistRippleConstraint
from fird.joint import FIRCoefficients, FIRView, JointFIRDesigner
from fird.multirate import MultirateSignal
from fird.objective import (
    L1CoefficientsObjective,
    MinimaxObjective,
    PiecewiseLinearObjective,
    PiecewiseQuadraticObjective,
)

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
# Design each stage independently as a lowpass interpolator. At each stage
# the same bank serves both rates. Only the orders and symmetries are inputs:
# neither this solve nor the later joint solves fix any bank coefficient.
banks = {}
references = []
for stage, order, degree in [(1, 7, 2), (2, 3, 1)]:
    branches = [(f"phase{stage}", order + 1, True)]
    branches.extend((f"F{stage}{k}", order, k % 2 == 0) for k in range(degree + 1))
    for name, branch_order, even in branches:
        bank = FIRCoefficients(branch_order, even_symmetry=even)
        banks[name] = bank
        references.extend(bank[: branch_order // 2 + 1])

first = {rate: basis / rate for rate, basis in first.items()}
second = {rate: basis / rate for rate, basis in second.items()}
stage1 = {rate: FIRView(basis @ references[:split]) for rate, basis in first.items()}
stage2 = {rate: FIRView(basis @ references[split:]) for rate, basis in second.items()}
separate = {}
for stage, views in enumerate((stage1, stage2), start=1):
    losses = []
    for rate, view in views.items():
        edges = [0, (1 - rolloff) / rate, (1 + rolloff) / rate, 1]
        losses.append(view.objective(PiecewiseQuadraticObjective(edges, [1, 0])))
    fit = JointFIRDesigner(
        {str(rate): view for rate, view in views.items()}, sum(losses)
    )
    result = fit.solve()
    if str(result.solver.termination_condition) != "optimal":
        raise RuntimeError(
            f"Separate stage solve failed: {result.solver.termination_condition}"
        )
    print(f"Separate stage {stage}: integrated squared error {fit.objective_value:.6g}")
    separate.update({bank: fit.get_coefficients(bank) for bank in fit.banks})

stages = {}
nyquist = []
stopbands = []
symbol_grid = np.linspace(0, 1, 97)
# Reserve half a percent of each matched-pulse limit for between-grid peaks.
sampled_limit = 0.995 * limit
for l1, l2 in modes:
    rate = l1 * l2
    root = stage1[l1].upsample(l2) * stage2[l2]
    pulse = root * root  # Each real symmetric transmitter is its own matched filter.
    stages[f"pulse{rate}"] = pulse
    nyquist.append(
        pulse.constraint(NyquistRippleConstraint(rate, symbol_grid, sampled_limit))
    )
    peak = PiecewiseLinearObjective([(1 + rolloff) / rate, 1], [0, 0], points=64 * rate)
    stopbands.append(root.objective(peak))


# %%
# First minimize the worst transmitter stopband amplitude across modes,
# subject to the Nyquist constraints on the matched pulses. For the L1
# solve, convert that minimax objective to a constraint at the specified
# stopband limit (the square root of the matched-pulse magnitude limit).
ripple = MinimaxObjective(stopbands)
requirements = [ripple.to_constraint(np.sqrt(sampled_limit)), *nyquist]


def independent_taps(design: JointFIRDesigner) -> np.ndarray:
    """Return left-half coefficients in the basis-column order."""
    return np.concatenate(
        [
            design.get_coefficients(bank)[::-1] * (1 if bank.even_symmetry else -1)
            for bank in banks.values()
        ]
    )


# Enter the joint feasible region from the separate fits. A damped
# Gauss-Newton step adjusts both banks together, using the derivative of
# the squared transmitter response. For the Nyquist test, sum the powers
# of the spectral images as in (14). This initialization imposes no tap
# bounds and does not replace the subsequent constrained minimax solve.
def amplitudes(basis: np.ndarray, frequencies: np.ndarray) -> np.ndarray:
    """Evaluate every centered, real basis response."""
    lag = np.arange(len(basis)) - (len(basis) - 1) / 2
    return np.cos(np.pi * frequencies[..., None] * lag) @ basis


tables = []
for l1, l2 in modes:
    rate = l1 * l2
    aliases = (symbol_grid[:, None] + 2 * np.arange(rate)) / rate
    stop = np.linspace((1 + rolloff) / rate, 1, 64 * rate)
    tables.extend(
        (amplitudes(first[l1], l2 * frequencies), amplitudes(second[l2], frequencies))
        for frequencies in (aliases, stop)
    )


def joint_residual(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ripple violations and their Jacobian in independent tap order."""
    errors, gradients = [], []
    for left, right in tables:
        u, v = left @ x[:split], right @ x[split:]
        h = u * v
        power = h**2
        jac = (
            2
            * h[..., None]
            * np.concatenate((v[..., None] * left, u[..., None] * right), axis=-1)
        )
        if power.ndim == 2:
            error = power.sum(axis=1) - 1
            jac = np.sign(error)[:, None] * jac.sum(axis=1)
            error = abs(error)
        else:
            error = power
        # Seek an interior start so that sampling and roundoff do not
        # invalidate the incumbent passed to the nonlinear solver.
        violation = np.maximum(error - 0.9 * limit, 0)
        errors.append(violation)
        gradients.append(jac * (violation > 0)[:, None])
    return np.concatenate(errors), np.vstack(gradients)


x = np.concatenate(
    [separate[b][::-1] * (1 if b.even_symmetry else -1) for b in banks.values()]
)
damping = 1e-3
for _ in range(250):
    residual, jac = joint_residual(x)
    if max(residual) < 0.01 * limit:
        break
    step = np.linalg.solve(jac.T @ jac + damping * np.eye(len(x)), -jac.T @ residual)
    trial, _ = joint_residual(x + step)
    if trial @ trial < residual @ residual:
        x += step
        damping = max(1e-10, damping / 2)
    else:
        damping *= 4
else:
    raise RuntimeError("Joint initialization did not reach the ripple target")
seeds = {}
offset = 0
for bank in banks.values():
    size = len(separate[bank])
    seeds[bank] = x[offset : offset + size][::-1] * (1 if bank.even_symmetry else -1)
    offset += size

design = JointFIRDesigner(stages, ripple, nyquist)
solver = "ipopt" if which("ipopt") else "scip_direct"
time_option = "max_wall_time" if solver == "ipopt" else "limits/time"
print(f"Joint minimax and L1 solver: {solver}")
result = design.solve(
    solver, initial_coefficients=seeds, solver_options={time_option: 100}, log=True
)
if str(result.solver.termination_condition) not in (
    "optimal",
    "locallyOptimal",
    "maxTimeLimit",
):
    raise RuntimeError(f"Unexpected termination: {result.solver.termination_condition}")
print(f"Minimax solver termination: {result.solver.termination_condition}")
print(f"Joint minimax objective (transmitter amplitude): {design.objective_value:.6f}")
taps = independent_taps(design)


# %%
# Independently assemble the taps at the final clock using (9) and convolve
# with the matched receiver. For (14), center the result *before* selecting
# symbol-spaced taps: this also handles modes whose delay is not an integer
# number of symbols. The frequency response of those samples times the
# interpolation factor is the phase-aligned alias sum.
zero_tol = 1e-6


def paper_counts(taps: np.ndarray, l1: int, l2: int) -> tuple[int, int]:
    """Return folded fixed-tap and phase products per transmitter input sample."""
    c1 = int(np.count_nonzero(abs(taps[:split]) > zero_tol))
    c2 = int(np.count_nonzero(abs(taps[split:]) > zero_tol))
    return c1 + l1 * c2, 4 * (l1 == 3) + l1 * 2 * (l2 == 3)


def active_products(bank: np.ndarray, rate: int, length: int) -> int:
    """Count independent nontrivial products after skipping inactive branches."""
    # Phase zero has length/2 + 1 independent taps; branch zero has length/2.
    active = bank[: length + 1] if rate == 2 else bank
    return int(np.count_nonzero((abs(active) > zero_tol) & (abs(active) != 1)))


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
    fixed, phase = paper_counts(taps, l1, l2)
    cost = fixed + phase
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
    f"Before L1, paper-convention sum across modes: {sum(counts)} (paper: 63); mean multiplications/output: "
    f"{np.mean(costs_per_output):.4f} (paper: 3.3796)"
)

# %%
# The alternative count bypasses any unit-magnitude coefficients and unused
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
# The initial minimax solve does not minimize the number of products.
# The reported counts exclude the external mode normalization; the dense
# grid check does not certify the intervals between samples.

# %%
# Minimize the independent coefficient norm
# -----------------------------------------
# Use only the bank L1 cost as the objective. Keep the Nyquist constraints
# unchanged: the old minimax criterion is a hard bound, not an additive
# penalty. Warm-start every bank from the first minimax solution.
cost = sum(
    bank.objective(L1CoefficientsObjective(whole_filter=False))
    for bank in banks.values()
)
l1_design = JointFIRDesigner(stages, cost, requirements)
result = l1_design.solve(
    solver,
    log=True,
    initial_coefficients={
        bank: design.get_coefficients(bank) for bank in banks.values()
    },
    # Bound gallery runtime, not the ripple: the incumbent is checked below.
    solver_options={time_option: 30},
)
if str(result.solver.termination_condition) not in (
    "optimal",
    "locallyOptimal",
    "maxTimeLimit",
):
    raise RuntimeError(f"Unexpected termination: {result.solver.termination_condition}")
print(f"L1 solver termination: {result.solver.termination_condition}")
l1 = l1_design.objective_value
l1_taps = independent_taps(l1_design)
print(f"Independent coefficient L1: {sum(abs(taps)):.5f} to {l1:.5f}")
# Report independent multipliers separately from their mirrored physical
# taps. The tolerance only classifies taps; keep the solver values for all
# response measurements. A cross at zero marks each classified tap.
nonzero = np.count_nonzero(np.abs(l1_taps) > zero_tol)
print(
    f"L1 design: {nonzero}/{len(l1_taps)} independent coefficients nonzero "
    f"(absolute tolerance {zero_tol:g})."
)
post_l1_counts = []
for l1, l2 in modes:
    fixed, phase = paper_counts(l1_taps, l1, l2)
    post_l1_counts.append(fixed + phase)
    print(
        f"L1 {l1} x {l2}: {fixed} folded fixed + {phase} phase = {fixed + phase} products/input"
    )
print(f"After L1, paper-convention sum across modes: {sum(post_l1_counts)} (paper: 63)")
print("Bank    Order   Independent taps   Nonzero after folding")
fig, axes = plt.subplots(4, 2, layout="constrained")
for (name, bank), ax in zip(banks.items(), axes.flat, strict=False):
    right = l1_design.get_coefficients(bank)
    folded_nonzero = np.count_nonzero(abs(right) > zero_tol)
    print(
        f"{name:6s}  {bank.filter_order:5d}   {len(right):16d}   {folded_nonzero:21d}"
    )
    mirrored = right[1:] if bank.filter_order % 2 == 0 else right
    branch = np.r_[mirrored[::-1] * (1 if bank.even_symmetry else -1), right]
    zero = np.flatnonzero(abs(branch) <= zero_tol)
    ax.stem(branch)
    ax.plot(zero, np.zeros(len(zero)), "rx", label="Zero within tolerance")
    ax.set(title=name, xlabel="Branch tap")
axes.flat[0].legend()
axes.flat[-1].set_visible(False)
plt.show()

# %%
# Check all three matched impulses on a separate frequency grid. Mark
# zeros of the actual impulse, not every decision instant: this is an
# approximate Nyquist design.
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
    assert max(error, stop_peak) <= limit + 1e-7
    lags = np.arange(len(pulse)) - center
    ax.stem(lags, pulse)
    zero = abs(pulse) <= zero_tol
    ax.plot(lags[zero], np.zeros(np.count_nonzero(zero)), "rx")
    ax.set_ylabel(f"{l1} x {l2}")
axes[-1].set_xlabel("Output samples from matched pulse center")
plt.show()


# %%
# Optimized matched-pulse frequency responses
# -------------------------------------------
# Plot each mode after L1 optimization. Dots mark the stopband edges;
# frequencies are normalized to the final output Nyquist frequency.
fig, ax = plt.subplots(layout="constrained")
for l1, l2 in modes:
    rate = l1 * l2
    name = f"pulse{rate}"
    stop_edge = (1 + rolloff) / rate
    response = l1_design.frequency_response(name, freq)
    edge_response = l1_design.frequency_response(name, [stop_edge])[0]
    (line,) = ax.plot(
        freq, 20 * np.log10(np.maximum(abs(response), 1e-12)), label=f"{l1} x {l2}"
    )
    ax.plot(
        stop_edge,
        20 * np.log10(max(abs(edge_response), 1e-12)),
        "o",
        color=line.get_color(),
    )
ax.axhline(20 * np.log10(limit), color="k", linestyle=":", label="Stopband limit")
ax.set(
    xlabel="Frequency / output Nyquist", ylabel="Matched magnitude (dB)", ylim=(-90, 2)
)
ax.legend()
plt.show()
