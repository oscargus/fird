"""
Perfect reconstruction with two and three channels
==================================================

Start with a two-channel Haar analysis bank and design its synthesis taps
for a one-sample reconstruction delay. Then keep the same decimation factor
but add a third measurement. Both banks reconstruct exactly in the model;
the extra channel gives a choice of synthesis filters.
"""

# sphinx_gallery_tags = ["Multirate", "Filter banks", "Joint design"]

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from fird.multirate import MultirateComponentQuadraticDesigner, MultirateSignal

# %%
# Critically sampled: design the inverse
# --------------------------------------
# The analysis filters measure sums and differences of adjacent input
# samples. Each channel retains the even-indexed analysis samples. Impose
# reconstruction on the sum of the channels, not on either channel alone.
x = MultirateSignal()
analysis = [[1, 1], [1, -1]]
design = MultirateComponentQuadraticDesigner()
synthesis = [[design.coefficient() for _ in range(2)] for _ in analysis]
haar = x.filter_bank(analysis, synthesis, factor=2)
design.add_perfect_reconstruction(haar, delay=1)
design.solve()
haar_taps = np.array([design.tap_values(taps) for taps in synthesis])
print("Two-channel synthesis taps:")
print(haar_taps)
haar  # noqa: B018 -- display the signal-flow diagram in the gallery

# %%
# Each branch passes some of the shifted input spectrum. Plot the magnitude
# of each alias transfer alongside the magnitude *after* complex summation.
# Also check the desired transfer against a delay, including its phase.
f = np.linspace(-1, 1, 513)
desired, alias = haar.alias_responses(f)
np.testing.assert_allclose(desired, np.exp(-1j * np.pi * f), atol=1e-8)
np.testing.assert_allclose(alias, 0, atol=1e-8)

fig, ax = plt.subplots(layout="constrained")
for label, h, s in zip(("Sum", "Difference"), analysis, haar_taps, strict=True):
    branch = x.filter_bank([h], [s], factor=2)
    _, branch_alias = branch.alias_responses(f)
    # The two magnitudes coincide; use different line styles to show both.
    ax.plot(f, abs(branch_alias), "-" if label == "Sum" else "--", label=label)
ax.plot(f, abs(alias), label="Recombined")
ax.set(
    xlim=(-1, 1),
    xlabel="Normalized frequency (output Nyquist = 1)",
    ylabel="Alias-transfer magnitude",
)
ax.legend()
plt.show()

# %%
# Oversampled: choose a minimum-energy inverse
# --------------------------------------------
# The third channel measures the current even sample directly. Ignoring it
# would still reconstruct, so select among the exact inverses by minimizing
# total synthesis tap energy. For a real two-tap filter, half the sum of
# squared responses at DC and Nyquist is exactly the sum of squared taps.
# This objective is separate from the all-phase reconstruction equalities.
redundant_analysis = [*analysis, [1, 0]]
design = MultirateComponentQuadraticDesigner()
synthesis = [[design.coefficient() for _ in range(2)] for _ in redundant_analysis]
redundant = x.filter_bank(redundant_analysis, synthesis, factor=2)
design.add_perfect_reconstruction(redundant, delay=1)
for taps in synthesis:
    design.add_response(x.fir(taps), [0, 1], [0, 0], weights=0.5)
energy = design.solve()
redundant_taps = np.array([design.tap_values(taps) for taps in synthesis])
print(
    f"Total synthesis tap energy: two channels {np.sum(haar_taps**2):.4f}, "
    f"three channels {energy:.4f}"
)
np.testing.assert_allclose(energy, np.sum(redundant_taps**2))
assert energy < np.sum(haar_taps**2)

# %%
# Verify both designs independently by filtering, keeping every second
# sample, inserting zeros, and filtering again. Use a finite input spanning
# both phases and check the entire output, including the convolution tail.
samples = np.random.default_rng(42).standard_normal(63)
for filters, inverse in ((analysis, haar_taps), (redundant_analysis, redundant_taps)):
    output = np.zeros(len(samples) + 2)
    for h, s in zip(filters, inverse, strict=True):
        filtered = np.convolve(samples, h)
        expanded = np.zeros_like(filtered)
        expanded[::2] = filtered[::2]
        output += np.convolve(expanded, s)
    np.testing.assert_allclose(output, np.pad(samples, (1, 1)), atol=1e-7)

# %%
# Compare the designed synthesis impulse responses. In the three-channel
# bank the third measurement takes over part of the reconstruction work.
fig, axes = plt.subplots(1, 2, sharey=True, layout="constrained")
for ax, taps, title in zip(
    axes,
    (haar_taps, redundant_taps),
    ("Critically sampled", "Oversampled"),
    strict=True,
):
    for k, branch in enumerate(taps):
        offset = 0.08 * (k - (len(taps) - 1) / 2)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))
        ax.stem(
            np.arange(2) + offset,
            branch,
            linefmt=f"C{k}-",
            markerfmt=f"C{k}o",
            basefmt=" ",
            label=f"Channel {k + 1}",
        )
    ax.set(title=title, xlabel="Tap index")
    ax.legend()
axes[0].set_ylabel("Synthesis tap")
plt.show()
