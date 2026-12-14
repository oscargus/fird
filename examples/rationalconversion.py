r"""
Design a 3:2 rational sample-rate converter
===========================================

Interpolate by three, filter on the fast clock, then decimate by two. Fit
the FIR on the **output** frequency grid and measure which input tones fold
together. Input and output frequencies are normalized to their own Nyquist
rates; an input tone at :math:`u` maps to :math:`\frac{2u}{3}` on the
output clock before accounting for images.
"""

# sphinx_gallery_tags = ["Multirate", "Least squares"]

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
from scipy.signal import upfirdn

from fird.constraint import LinearConstraint
from fird.joint import FIRCoefficients, FIRView
from fird.multirate import MultirateComponentQuadraticDesigner

# %%
# A symmetric 37-tap prototype has a fast-clock delay of 18 samples, or
# nine output samples. Preserve the band through 80 percent of input Nyquist
# and suppress images beyond the original Nyquist boundary. Leave the
# transition free. DTFT transfer gain for unity **tone** amplitude is the
# rate ratio, not one. Suppress the second input copy over the entire grid.
up, down = 3, 2
rate = up / down
# Bind unity normalized DC gain on the fast-clock stage. Its physical DC
# gain is three, compensating for the zeros inserted by interpolation.
# Set fractional_bits to an integer to design the prototype on a dyadic
# grid. The exact DC gain and sampled alias ceiling still apply; coarse
# grids may be infeasible.
fractional_bits = None
prototype = FIRView(
    FIRCoefficients(36, fractional_bits=fractional_bits), name="proto", gain=up
)
design = MultirateComponentQuadraticDesigner(
    stages={"prototype": prototype},
    stage_constraints=prototype.constraint(LinearConstraint([0], [1], [0])),
)
path = design.input_signal().upsample(up).fir(prototype).downsample(down)
f = np.linspace(-1, 1, 241)
passband = abs(f) <= 0.8 / rate
stopband = abs(f) >= 1 / rate
design.add_response(path, f[passband], rate * np.exp(-9j * np.pi * f[passband]))
design.add_response(path, f[stopband], np.zeros(stopband.sum()))
tone_ceiling = 0.01
design.add_response_bound(
    path, f, np.zeros_like(f), rate * tone_ceiling, alias=1, method="linear"
)
design.solve()
sampled_peak = np.max(abs(path.alias_responses(f)[1])) / rate
print(f"Design-grid folded tone gain: {sampled_peak:.5g} (limit {tone_ceiling:g})")
assert sampled_peak <= tone_ceiling + 1e-7
h = design.tap_values(prototype)
np.testing.assert_allclose(h.sum(), up, atol=1e-7)
path  # noqa: B018 -- render the converter diagram

# %%
# In the passband the desired input copy should survive; the other copy
# should not. Separately, excite one input tone at a time and inspect its
# two unwanted output images. Dense-grid maxima are checks, not guarantees.
check_f = np.linspace(-1, 1, 2049)
direct, folded = path.alias_responses(check_f)
band = abs(check_f) <= 0.8 / rate
error = direct[band] / rate - np.exp(-9j * np.pi * check_f[band])
print(f"Peak passband complex tone error: {max(abs(error)):.5g}")
print(f"Peak folded tone gain over output Nyquist band: {max(abs(folded)) / rate:.5g}")
tones = np.linspace(-0.8, 0.8, 801)
images = path.image_responses(tones)
print(f"Peak unwanted image over input passband: {np.max(abs(images[1:])):.5g}")

fig, axes = plt.subplots(3, 1, layout="constrained")
axes[0].plot(check_f, abs(direct) / rate, label="Direct")
axes[0].plot(check_f, abs(folded) / rate, label="Folded")
axes[0].axhline(
    tone_ceiling, linestyle=":", color="black", label="Sampled folded limit"
)
axes[0].set(
    xlim=(-1, 1), xlabel="Normalized frequency (output Nyquist = 1)", ylabel="Tone gain"
)
axes[0].legend()
for index in (1, 2):
    axes[1].plot(tones, abs(images[index]), label=f"Image {index}")
axes[1].set(
    xlim=(-1, 1),
    xlabel="Normalized frequency (input Nyquist = 1)",
    ylabel="Image magnitude",
)
axes[1].legend()
axes[2].xaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))
axes[2].stem(np.arange(len(h)), h)
axes[2].set(xlabel="Fast-clock tap index", ylabel="Prototype")
plt.show()

# %%
# Two distinct input tones, 0.6 and -0.4, both contribute to output
# frequency 0.4. Measure their complex gains independently using explicit
# upsample/filter/downsample processing. Discard startup and use a multiple
# of three output samples so the other two images integrate to zero.
output_frequency = 0.4
predicted = path.alias_responses([output_frequency])[:, 0] / rate
indices = np.arange(60, 660)
for u, gain in zip([0.6, -0.4], predicted, strict=True):
    signal = np.exp(1j * np.pi * u * np.arange(500))
    output = upfirdn(h, signal, up=up, down=down)
    measured = np.mean(
        output[indices] * np.exp(-1j * np.pi * output_frequency * indices)
    )
    np.testing.assert_allclose(measured, gain, atol=1e-10)
    print(f"Input {u:+.1f} -> output +0.4: measured gain {abs(measured):.5g}")
