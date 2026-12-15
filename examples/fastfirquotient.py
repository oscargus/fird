r"""
==========================================
Fixed-point design of a divided FIR branch
==========================================

Store :math:`\frac{E_0+E_1+E_2}{3}` in a subfilter of a three-parallel
Cook--Toom FIR. Evaluating two quadratics at five points and interpolating
their product needs only five subfilters; see :ref:`ref-brent-zimmermann-mca`.
An exact quotient would leave the serial filter unchanged. What happens
when the implemented branch must use four fractional bits?
"""

# sphinx_gallery_tags = ["Fixed-point", "Joint design", "Minimax"]

import matplotlib.pyplot as plt
import numpy as np
import pyomo.environ as pyo

from fird.bound import Bound
from fird.constraint import LinearConstraint
from fird.fastfir import cook_toom3
from fird.joint import FIRCoefficients
from fird.objective import LinearObjective, MinimaxObjective

# %%
# The branches at :math:`1` and :math:`-2` absorb the thirds in the
# interpolation. The post-processing network needs only dyadic scalings.
algorithm = cook_toom3()
algorithm.verify()

# %%
# Fit a short reference filter. Its sum branch would require exactly
# :math:`\frac{1}{3}`, off every finite binary grid. Let the prototype and
# the two divided branches move. Impose even symmetry on each response so
# the mask bounds its **signed** amplitude, which is negative near Nyquist.
reference = np.array([0.3125, 0.375, 0.3125])


def amplitude(f: np.ndarray) -> np.ndarray:
    return reference[1] + 2 * reference[0] * np.cos(np.pi * f)


grid = np.linspace(0, 1, 21)
limit = 0.2
mask = LinearConstraint(grid, amplitude(grid), np.full_like(grid, limit))
error = LinearObjective(grid, amplitude(grid), np.ones_like(grid))

# %%
# Compare the continuous LP and fixed-point MILP. Minimize the worst
# signed error over all phases. We do not request equality between phases;
# check whether the solved kernels actually coincide.
designs = {}
for label, bits in (("Continuous", None), ("Four fractional bits", 4)):
    prototype = FIRCoefficients(
        2, fractional_bits=bits, symmetry="none", bounds=Bound(lower=-1, upper=1)
    )
    layout = algorithm.phase_design(prototype, response_symmetry="even")
    worst = MinimaxObjective([phase.objective(error) for phase in layout.responses])
    design = layout.designer(mask, objective=worst)
    pyo.assert_optimal_termination(design.solve("highs"))
    analysis = layout.analyze(design, atol=1e-10 if bits is None else 0)
    designs[label] = layout, design, analysis
    print(
        f"{label}: quotient {design.get_impulse_response('branch_1')[0]:.8f}, "
        f"worst error {design.objective_value:.6f}, phase groups {analysis.phase_groups}"
    )

# %%
# Remove the common linear phase and check the signed error on
# a denser grid. This numerical check is not a continuous-band certificate.
dense = np.linspace(0, 1, 1001)
fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex="col", layout="constrained")
for (label, (layout, design, analysis)), (freq_ax, tap_ax) in zip(
    designs.items(), axes, strict=True
):
    mask.plot(freq_ax, zero_phase=True, desired_line=None, deviation_line="r:")
    error.plot(freq_ax, zero_phase=True, desired_line="k--")
    rotation = np.exp(1j * np.pi * (1 + layout.delay) * dense)
    for r in range(len(layout.responses)):
        centered = design.frequency_response(f"phase_{r}", dense) * rotation
        assert np.max(np.abs(centered - amplitude(dense))) <= limit + 1e-8
    for group in analysis.phase_groups:
        name = f"phase_{group[0]}"
        phases_label = "Phases " + ", ".join(map(str, group))
        freq_ax.plot(
            dense,
            (design.frequency_response(name, dense) * rotation).real,
            label=phases_label,
        )
        impulse = design.get_impulse_response(name)
        tap_ax.stem(np.arange(len(impulse)) - layout.delay, impulse, basefmt=" ")
    freq_ax.set(title=label, ylabel="Signed amplitude")
    freq_ax.legend()
    tap_ax.set(ylabel="Impulse response")
axes[-1, 0].set_xlabel("Frequency normalized to Nyquist")
axes[-1, 1].set_xlabel("Serial lag (samples)")
plt.show()
