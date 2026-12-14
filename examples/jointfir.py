"""
==============================================
Joint design of coefficient-decimated filters
==============================================

Optimize one coefficient bank against three response specifications. Each
compacted view uses every Dth prototype tap and normalizes its nominal gain
by 1/D. See :doc:`../api/joint` and the :ref:`coefficient-decimation reference
<ref-coefficient-decimation2012>` for the joint-design principle.
"""

# sphinx_gallery_tags = ["Minimax", "Joint design"]

import matplotlib.pyplot as plt
import numpy as np
import pyomo.environ as pyo

from fird.bound import Bound
from fird.joint import FIRCoefficients, FIRView, JointFIRDesigner
from fird.objective import MinimaxObjective, PiecewiseLinearObjective

# %%
# The prototype order is divisible by all factors, preserving symmetry.
prototype = FIRCoefficients(12, fractional_bits=5, bounds=Bound(lower=-1, upper=1))
views = {
    f"D{factor}": FIRView(
        prototype.decimate(factor), gain=1 / factor, name=f"D_{factor}"
    )
    for factor in (1, 2, 3)
}

# %%
# These are three separate filter views of one coefficient bank, rather than
# a cascade or parallel sum. First display the full prototype, with :math:`D=1`.
views["D1"]

# %%
# The :math:`D=2` view keeps every second prototype tap and compacts the result.
views["D2"]

# %%
# The :math:`D=3` view similarly keeps every third tap. Each diagram labels its
# single filter by decimation factor; the joint designer below shares the underlying bank.
views["D3"]

# %%
# Bind a response objective to each view and optimize their worst error.
errors = [
    view.objective(
        PiecewiseLinearObjective(
            [0, 0.08 * factor, 0.25 * factor, 1],
            [1, 1, 0, 0],
            [1, 4],
            points=31,
        )
    )
    for factor, view in enumerate(views.values(), 1)
]
designer = JointFIRDesigner(views, MinimaxObjective(errors))
pyo.assert_optimal_termination(designer.solve())
print(f"Joint weighted peak error: {designer.objective_value:g}")
original = designer.get_impulse_response("D1")
for factor in (1, 2, 3):
    np.testing.assert_array_equal(
        designer.get_impulse_response(f"D{factor}"), original[::factor]
    )

# %%
# Validate on a denser grid; sampled constraints apply at design points.
frequencies = np.linspace(0, 1, 2001)
fig, ax = plt.subplots(layout="constrained")
for name in views:
    designer.plot_frequency_response(
        name, frequencies, ax=ax, normalized=True, mode="db", label=name
    )
ax.set(
    xlim=(0, 1),
    xlabel="Normalized frequency (Nyquist = 1)",
    ylabel="Magnitude (dB)",
    ylim=(-80, 5),
)
ax.legend()
plt.show()

# %%
fig, ax = plt.subplots(layout="constrained")
designer.plot_impulse_response("D1", ax=ax)
ax.set_title("Prototype before coefficient decimation")
plt.show()
