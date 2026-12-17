r"""
==================================
Fixed-point minimum-phase FIR taps
==================================

Optimize real taps directly on a fixed-point grid with a magnitude-only
power-error objective. The nonconvex model links taps to autocorrelations
(:ref:`ref-wu1998`, equation (1.5)) and uses a Schur recursion to enforce a
minimum-phase radius (:ref:`ref-smith2007`). SCIP solves the linked model.
"""

# sphinx_gallery_tags = ["Magnitude-only", "Least squares", "Fixed-point"]

import matplotlib.pyplot as plt
import numpy as np

from fird import MagnitudeFormulation, Phase
from fird.bound import Bound
from fird.designer import FIRDesigner
from fird.objective import PowerLeastSquaresObjective

# %%
# Finite native bounds and fractional precision define the coefficient search
# space. Desired values are powers, rather than magnitudes. Both coefficient
# signs are supported; nonnegative bounds here select a simple lowpass family.
frequencies = np.array([0, 0.3, 0.75, 1])
desired_power = np.array([1, 0.81, 0.09, 0.01])
objective = PowerLeastSquaresObjective(frequencies, desired_power)
designer = FIRDesigner(
    2,
    objective,
    symmetry="none",
    phase=Phase.MINIMUM,
    fractional_bits=4,
    bounds=Bound(lower=0, upper=1),
    magnitude_formulation=MagnitudeFormulation.TAPS,
    minimum_phase_radius=0.95,
)
designer.solve(assert_optimal=True)
taps = designer.get_impulse_response()
np.testing.assert_array_equal(16 * taps, np.rint(16 * taps))
assert np.all(abs(np.roots(taps)) < 1)
print("Fixed-point taps:", taps)
print("Power least-squares error:", designer.objective_value)
print("APyTypes taps:", designer.get_impulse_response(apytypes=True))

# %%
# Inspect an independent dense frequency grid. This illustrates the response
# between design samples without establishing a continuous-frequency certificate.
dense = np.linspace(0, 1, 1001)
fig, axes = plt.subplots(2, 1, figsize=(7, 5), layout="constrained")
designer.plot_frequency_response(axes[0], dense, mode="power")
objective.plot(axes[0], label="Target power")
axes[0].set(xlim=(0, 1), xlabel="Normalized frequency (Nyquist = 1)", ylabel="Power")
axes[0].legend()
designer.plot_impulse_response(axes[1])
plt.show()
