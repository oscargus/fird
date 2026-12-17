r"""
======================================
Broadband sidelobes of a uniform array
======================================

Consider a uniform line of isotropic sensors spaced half a wavelength apart
at the highest frequency. As in equations (1) and (5) of :ref:`Lebret and Boyd <ref-array1997>`,
one weight per sensor shapes the far-field response. For an angle measured
from broadside, evaluate the FIR at spatial frequency
:math:`u=r\sin\left(\theta\right)`, where :math:`r` is the signal frequency
relative to the highest frequency. Broadside therefore has the same unity
constraint throughout the band, without frequency-dependent steering.
"""

# sphinx_gallery_tags = ["Complex response", "Minimax"]

import matplotlib.pyplot as plt
import numpy as np

from fird import CoefficientDomain
from fird.constraint import ResponseErrorConstraint
from fird.designer import FIRDesigner
from fird.objective import ResponseMinimaxObjective

# %%
# Suppress two unequal angular sectors; the positive-angle interferers come
# closer to broadside. Uniform real weights are the conventional reference.
elements = 12
sector_angles = np.r_[np.linspace(-90, -35, 41), np.linspace(20, 90, 51)]
ratios = np.linspace(0.75, 1, 4)
samples = np.unique(np.outer(ratios, np.sin(np.deg2rad(sector_angles))))
objective = ResponseMinimaxObjective(samples, 0, method="linear")
broadside = ResponseErrorConstraint([0], 1, 0, method="linear")
designer = FIRDesigner(
    elements - 1,
    objective,
    broadside,
    coefficient_domain=CoefficientDomain.COMPLEX,
    symmetry="none",
)
designer.solve(assert_optimal=True)
weights = designer.get_impulse_response()
np.testing.assert_allclose(weights.sum(), 1, atol=1e-7)

# %%
# Check the actual array factor on finer angle and frequency grids (not a
# continuous-frequency certificate). Compare the patterns at both band edges.
angles = np.linspace(-90, 90, 721)
sectors = (angles <= -35) | (angles >= 20)
validation_ratios = np.linspace(0.75, 1, 41)
z = np.exp(-1j * np.pi * np.outer(validation_ratios, np.sin(np.deg2rad(angles))))
fig, axes = plt.subplots(3, 1, figsize=(8, 8), layout="constrained")
for label, taps in [("Uniform", np.ones(elements) / elements), ("Optimized", weights)]:
    magnitude = abs(np.polynomial.polynomial.polyval(z, taps))
    db = 20 * np.log10(np.maximum(magnitude, 1e-6))
    print(f"{label}: worst dense-grid sector response {np.max(db[:, sectors]):.2f} dB")
    for row in [0, -1]:
        axes[0].plot(
            angles, db[row], label=f"{label}, ratio {validation_ratios[row]:g}"
        )
axes[0].set(
    xlabel="Angle from broadside (degrees)", ylabel="Array response (dB)", ylim=(-70, 2)
)
axes[0].legend(ncols=2)
designer.plot_frequency_response(axes[1], np.linspace(-1, 1, 1001))
objective.plot(axes[1], label="Sidelobe target")
axes[1].set(xlabel="Spatial frequency", ylabel="Magnitude")
axes[1].legend()
designer.plot_impulse_response(axes[2])
axes[2].set(xlabel="Element index", title="Optimized array weights")
plt.show()
