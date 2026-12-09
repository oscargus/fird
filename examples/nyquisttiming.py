r"""
Nyquist pulses with a timing offset
===================================

What does "better" mean when two pulses both eliminate ISI? Compare the
flipped-exponential pulse of :ref:`Beaulieu et al. <ref-beaulieu2001>`
(equations (3) and (4)) with a raised cosine (RC) of the same rolloff.
These are end-to-end pulses, not root filters to use at both ends.
"""

# sphinx_gallery_tags = ["Pulse shaping"]

import matplotlib.pyplot as plt
import numpy as np
import pyomo.environ as pyo
from scipy.signal import freqz

from fird.constraint import NyquistConstraint
from fird.designer import FIRDesigner
from fird.objective import FunctionLinearObjective, RaisedCosineLinearObjective

# %%
# Use symbol periods as the time unit. First evaluate the untruncated
# pulses, then compare finite implementations on the same sampling clock.
rolloff = 0.35
sps = 16
beta = 2 * np.log(2) / rolloff


def flipped_spectrum(frequency: float) -> float:
    """Evaluate the flipped-exponential target on the Nyquist-normalized axis."""
    position = (sps * frequency - 1) / rolloff
    if position <= -1:
        return 1.0
    if position <= 0:
        return 2.0 ** (-1 - position)
    if position < 1:
        return 1 - 2.0 ** (position - 1)
    return 0.0


def ideal_pulses(time: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate both unit-center analytic pulses on the chosen time grid."""
    angle = np.pi * rolloff * time
    omega = 2 * np.pi * time
    flipped = (
        np.sinc(time)
        * (2 * beta * omega * np.sin(angle) + beta**2 * (2 * np.cos(angle) - 1))
        / (omega**2 + beta**2)
    )
    # Write the cosine factor using sinc to avoid the removable singularities.
    x = abs(rolloff * time)
    rc = np.sinc(time) * (np.pi / 2) * np.sinc(0.5 - x) / (1 + 2 * x)
    return rc, flipped


# %%
# For binary symbols of either sign, the sum of absolute neighboring samples
# is the worst-case ISI amplitude, excluding the desired symbol. Use the same
# 32 neighbors on either side for all curves (not an infinite-tail bound).
# Offsets are actual samples; no timing interpolation is needed.
offsets = np.arange(sps // 2 + 1)
neighbors = np.r_[np.arange(-32, 0), np.arange(1, 33)]
indices = sps * neighbors[:, None] + offsets
ideal = ideal_pulses(indices / sps)
span = 8
center = span * sps // 2
tap_indices = np.arange(-center, center + 1)
truncated = ideal_pulses(tap_indices / sps)
objectives = [
    RaisedCosineLinearObjective(rolloff, sps, points=513),
    FunctionLinearObjective([0, 1], flipped_spectrum, points=513),
]

# %%
# Fit each spectrum using sampled minimax error with the same length and
# exact symbol-spaced decision constraints. Truncation also preserves the
# on-time zeros, but generally gives different off-time values and leakage.
fig, axes = plt.subplots(3, 1, figsize=(9, 9), layout="constrained")
grid = np.linspace(0, 1, 4097)
for i, (name, objective) in enumerate(zip(["RC", "Flipped"], objectives, strict=True)):
    design = FIRDesigner(2 * center, objective, NyquistConstraint(sps), gain=sps)
    pyo.assert_optimal_termination(design.solve())
    taps = design.get_impulse_response()
    samples = taps[::sps]
    np.testing.assert_allclose(samples, np.arange(samples.size) == span // 2, atol=1e-8)
    objective.plot(axes[0], frequency_scale=1, label=name + " target")
    axes[0].plot(
        grid, abs(freqz(taps, worN=np.pi * grid)[1]) / sps, "--", label=name + " fit"
    )
    color = f"C{i}"
    axes[1].plot(
        offsets / sps,
        abs(ideal[i]).sum(axis=0),
        ":",
        color=color,
        label=name + " analytic",
    )
    for mode, pulse, style in [
        ("truncated", truncated[i], "--"),
        ("optimized", taps, "-"),
    ]:
        values = np.interp(indices, tap_indices, pulse, left=0, right=0)
        axes[1].plot(
            offsets / sps,
            abs(values).sum(axis=0),
            style,
            color=color,
            label=f"{name} {mode}",
        )
    axes[2].stem(
        tap_indices + 0.2 * i,
        taps,
        linefmt=color + "-",
        markerfmt=color + "o",
        label=name,
    )
axes[0].set(
    xlim=(0, 0.15),
    xlabel="Normalized frequency (Nyquist = 1)",
    ylabel="Normalized amplitude",
)
axes[1].set(xlabel="Timing offset (symbols)", ylabel="Worst-case neighbor ISI")
axes[2].set(xlabel="Sample relative to center", ylabel="Optimized tap")
for ax in axes:
    ax.legend(ncols=2)
plt.show()
