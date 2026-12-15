r"""
===============================================
Order-8 low-pass fast FIR with a divided branch
===============================================

Store :math:`\frac{E_0+E_1+E_2}{3}` in a subfilter of a three-parallel
Cook--Toom FIR. Evaluating two quadratics at five points and interpolating
their product needs only five subfilters; see :ref:`ref-brent-zimmermann-mca`.
Design the five subfilters directly on a fixed-point grid and compare
three cases: identical output-phase kernels, unrestricted kernels, and
even-symmetric kernels without an equality constraint between phases.
"""

# sphinx_gallery_tags = ["Fast FIR", "Fixed-point", "Joint design", "Minimax"]

import matplotlib.pyplot as plt
import numpy as np
import pyomo.environ as pyo

from fird.bound import Bound
from fird.fastfir import cook_toom3
from fird.joint import FIRCoefficients
from fird.objective import MinimaxObjective, ResponseMinimaxObjective

# %%
# The branches at :math:`1` and :math:`-2` absorb the thirds in the
# interpolation. The post-processing network needs only dyadic scalings.
algorithm = cook_toom3()
algorithm.verify()
algorithm  # noqa: B018 - display the signal-flow diagram in the gallery

# %%
# Design a nine-tap low-pass filter. The passband extends to 0.35 of
# Nyquist and the stopband starts at 0.65; leave the transition unconstrained.
order = 8
pass_edge, stop_edge = 0.35, 0.65
frequencies = np.r_[np.linspace(0, pass_edge, 41), np.linspace(stop_edge, 1, 41)]

# %%
# Give each branch its own fixed-point taps. Leave the individual branch banks unrestricted
# by symmetry; the third design constrains the reconstructed kernels instead.
prototype = FIRCoefficients(order, symmetry="none")
fractional_bits = 8
branch_banks = {
    b: FIRCoefficients(
        order // algorithm.parallelism,
        fractional_bits=fractional_bits,
        symmetry="none",
        bounds=Bound(lower=-2, upper=2),
    )
    for b in range(len(algorithm.branches))
}
layout = algorithm.phase_design(prototype, branch_banks=branch_banks)

# %%
# Fit the full complex response rather than assuming a signed zero-phase
# amplitude. The passband target is a four-sample delay on the serial lag
# axis; the phase views include an additional alignment delay. This target
# favors linear phase without requiring exact tap symmetry.
delay = order / 2 + layout.delay
target = (frequencies <= pass_edge) * np.exp(-1j * np.pi * frequencies * delay)
error = ResponseMinimaxObjective(
    frequencies, target, method="linear", projection_count=8
)
designs = {}
symmetric_layout = algorithm.phase_design(
    prototype, response_symmetry="even", branch_banks=branch_banks
)
for case_layout, invariant, label in (
    (layout, True, "Time invariance required"),
    (layout, False, "No phase equality"),
    (symmetric_layout, False, "Even response symmetry only"),
):
    worst = MinimaxObjective(
        [phase.objective(error) for phase in case_layout.responses]
    )
    design = case_layout.designer([], objective=worst, time_invariant=invariant)
    pyo.assert_optimal_termination(design.solve("highs"))
    analysis = case_layout.analyze(design)
    if invariant:
        assert analysis.is_time_invariant
    if case_layout is symmetric_layout:
        assert all(kind == "even" for kind in analysis.symmetries)
    designs[label] = design, analysis.phase_groups, case_layout.delay
    print(
        f"{label}: sampled polygon error bound {design.objective_value:.6f}, "
        f"phase groups {analysis.phase_groups}"
    )
    for b, bank in branch_banks.items():
        taps = design.get_coefficients(bank)
        scaled = taps * 2**fractional_bits
        np.testing.assert_array_equal(scaled, np.rint(scaled))
        print(f"  Branch {b}: {taps}")

# %%
# Plot each distinct output-phase kernel once, retaining its full lag axis.
# Plot magnitudes because the phase kernels need not have linear phase.
dense = np.linspace(0, 1, 1001)
fig, axes = plt.subplots(
    len(designs), 2, figsize=(10, 10), sharex="col", layout="constrained"
)
for (label, (design, groups, alignment_delay)), (freq_ax, tap_ax) in zip(
    designs.items(), axes, strict=True
):
    error.plot(freq_ax, label="Target magnitude", markersize=2)
    for i, group in enumerate(groups):
        phase = f"phase_{group[0]}"
        legend = "Output phase " + ", ".join(map(str, group))
        response = design.frequency_response(phase, dense)
        freq_ax.plot(dense, np.abs(response), color=f"C{i}", label=legend)
        impulse = design.get_impulse_response(phase)
        lag = np.arange(len(impulse)) - alignment_delay
        offset = 0.12 * (i - (len(groups) - 1) / 2)
        tap_ax.stem(
            lag + offset,
            impulse,
            linefmt=f"C{i}-",
            markerfmt=f"C{i}o",
            basefmt=" ",
            label=legend,
        )
    freq_ax.set(title=label, ylabel="Magnitude")
    tap_ax.set(title=label, ylabel="Impulse response")
    freq_ax.legend()
    tap_ax.legend()
axes[-1, 0].set_xlim(0, 1)
axes[-1, 0].set_xlabel("Frequency normalized to Nyquist")
axes[-1, 1].set_xlabel("Serial lag (samples)")
plt.show()
