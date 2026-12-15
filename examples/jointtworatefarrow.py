r"""
Joint two-rate fractional-delay design
======================================

This example uses the common half-band interpolator and linear-phase Farrow
branches of :ref:`ref-johansson-hermanowicz2013`. It illustrates the basic
architecture, not the paper's published orders, accuracy, or arithmetic counts.
Unlike an interleaved half-rate design, the Farrow stage runs at **twice**
the input rate. Both stages are unknown in the same optimization.
"""

# sphinx_gallery_tags = ["Farrow", "Multirate", "Multistage", "Minimax", "Joint design", "Fractional delay"]

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from fird.multirate import MultirateComponentMinimaxDesigner, MultirateSignal

# %%
# Use a symmetric seven-tap interpolation filter. Its center is one, its
# other odd taps vanish, and its even taps sum to one. The three-tap
# Farrow branches alternate even and odd symmetry; the zeroth branch is a
# pure delay and each higher branch has zero DC gain.
design = MultirateComponentMinimaxDesigner()
outer = design.coefficient(-0.25, 0, initial=-0.05)
inner = 0.5 - outer
halfband = [outer, 0, inner, 1, inner, 0, outer]
b, c, d = (design.coefficient(-1, 1, initial=0) for _ in range(3))
branches = [[0, 1, 0], [-b, 0, b], [c, -2 * c, c], [-d, 0, d]]
fast = MultirateSignal(allow_bilinear=True).upsample(2).fir(halfband)


def output_path(delta: float) -> MultirateSignal:
    """Return the input-rate path for a shift measured in input samples."""
    return fast.farrow(branches, 2 * delta).downsample(2)


# %%
# Inspect the two-rate signal flow before solving. Edge labels are sample
# rates relative to the input clock.
output_path(0.375)

# %%
# The nominal delay is :math:`\frac{3+1}{2}=2` input samples. Minimize the
# largest real or imaginary error component on the design grid (a box norm,
# not peak complex magnitude). Use intermediate tap variables so SCIP sees
# each bilinear equality once per lag and setting, not once per frequency.
settings = np.linspace(-0.5, 0.5, 5)
frequencies = np.linspace(0, 0.8, 17)
for delta in settings:
    target = np.exp(-1j * np.pi * frequencies * (2 + delta))
    design.add_response(output_path(delta), frequencies, target)
peak_component = design.solve()
print(f"Design-grid peak component error: {peak_component:.6f}")

# %%
# Independently reduce the cascade to input rate. If the even and odd
# polyphase components of the half-band and effective Farrow filters are
# :math:`H_e,H_o` and :math:`G_e,G_o`, phase-zero decimation gives
# :math:`H_e G_e + z^{-1}H_o G_o`. The odd half-band component is just a
# delay. Compare this realization to the explicit path, including settings
# between design points.
h = design.tap_values(halfband)
branch_values = np.array([design.tap_values(branch) for branch in branches])
print(f"Jointly designed half-band outer tap: {h[0]:.6f}")
check_f = np.linspace(0, 0.8, 401)
fig, axes = plt.subplots(2, 1, layout="constrained")
peak = 0.0
for delta in np.linspace(-0.5, 0.5, 17):
    g = np.polynomial.polynomial.polyval(2 * delta, branch_values)
    reduced = np.convolve(h[::2], g[::2])
    odd = np.convolve(h[1::2], g[1::2])
    reduced[1 : 1 + len(odd)] += odd
    expected = np.polynomial.polynomial.polyval(np.exp(-1j * np.pi * check_f), reduced)
    (response,) = output_path(delta).alias_responses(check_f)
    np.testing.assert_allclose(response, expected, atol=1e-12)
    error = abs(response - np.exp(-1j * np.pi * check_f * (2 + delta)))
    peak = max(peak, np.max(error))
    if delta in (-0.5, 0.0, 0.375):
        axes[0].plot(check_f, error, label=f"Shift {delta:g}")
    if delta == 0.375:
        axes[1].xaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))
        axes[1].stem(np.arange(len(reduced)), reduced)
print(f"Dense-grid peak complex error: {peak:.6f}")
axes[0].set(
    xlim=(check_f[0], check_f[-1]),
    xlabel="Normalized frequency (input Nyquist = 1)",
    ylabel="Complex-error magnitude",
)
axes[0].legend()
axes[1].set(xlabel="Input-rate lag", ylabel="Impulse response (shift 0.375)")
plt.show()
