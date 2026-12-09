r"""
CIC passband droop compensation
===============================

Compare symmetric fixed-point FIR compensators with budgets of six and ten
adders. The CIC decimates by :math:`N=8` and consists of three cascaded
moving averages of length eight. At frequency :math:`f` normalized to the
**output** Nyquist frequency, its DC-normalized baseband magnitude is

.. math::

   C(f)=\left[\frac{\operatorname{sinc}\left(f/2\right)}
                       {\operatorname{sinc}\left(f/(2N)\right)}\right]^3.

Flatten the cascade over the first quarter of the band. Limit the FIR
magnitude itself to below unity in the last quarter, which also limits the
cascade there. Leave the middle half unconstrained.
"""

# sphinx_gallery_tags = ["Multirate", "Fixed-point", "Hardware cost", "Equalization"]

import matplotlib.pyplot as plt
import numpy as np
import pyomo.environ as pyo

from fird.bound import Bound
from fird.constraint import CICDroopLinearConstraint, ComplexityConstraint
from fird.designer import FIRDesigner
from fird.objective import CICDroopLinearObjective

# %%
# Minimize ripple of the cascade and separately limit the compensator.
decimation = 8
stages = 3


def cic_magnitude(f: np.ndarray) -> np.ndarray:
    """Evaluate the normalized CIC magnitude, including its limit at DC."""
    return (np.sinc(f / 2) / np.sinc(f / (2 * decimation))) ** stages


objective = CICDroopLinearObjective(decimation, stages, passband=(0, 0.25), points=33)
limit = CICDroopLinearConstraint(decimation, stages, stopband=(0.75, 1), points=33)

# %%
# Count both structural and multiplier adders in the folded FIR, but not
# registers or the CIC hardware common to both designs.
designs = {}
for budget in (6, 10):
    designer = FIRDesigner(
        6,
        objective,
        [limit, ComplexityConstraint(budget, register_weight=0)],
        fractional_bits=7,
        bounds=Bound(lower=-2, upper=2),
        unity_gain=True,
    )
    pyo.assert_optimal_termination(designer.solve())
    designs[budget] = designer

# %%
# Evaluate on a separate dense grid; this checks between the design samples
# without claiming a continuous-frequency bound.
f = np.linspace(0, 1, 4097)
in_passband = f <= 0.25
cic = cic_magnitude(f)
fig, (fir_ax, pass_ax) = plt.subplots(2, 1, layout="constrained")
objective.plot(pass_ax, frequency_scale=1)
limit.plot(fir_ax, frequency_scale=1, desired_line=None)
pass_ax.plot(f[in_passband], cic[in_passband], "--", label="CIC alone")
zoom_ax = pass_ax.inset_axes([0.11, 0.16, 0.42, 0.40])
zoom_ax.axhline(1, color="0.5", linestyle=":", linewidth=0.8)
zoom_ax.set(xlim=(0, 0.25), title="Passband ripple")
zoom_ax.tick_params(labelsize=8)
zoom_ax.ticklabel_format(axis="y", useOffset=False)
for budget, designer in designs.items():
    magnitude = np.abs(designer.frequency_response(f))
    combined = cic * magnitude
    label = f"{budget}-adder budget"
    designer.plot_frequency_response(fir_ax, f, label=label)
    (line,) = pass_ax.plot(f[in_passband], combined[in_passband], label=label)
    zoom_ax.plot(f[in_passband], combined[in_passband], color=line.get_color())
    passband_error = designer.response_error(f[in_passband])
    print(
        f"{label}: peak passband error {max(abs(passband_error)):.5g}, "
        f"peak upper-band FIR magnitude {max(magnitude[f >= 0.75]):.5g}"
    )
fir_ax.set(
    ylabel="FIR magnitude",
    xlim=(0, 1),
    xlabel="Normalized frequency (output Nyquist = 1)",
)
pass_ax.set(
    ylabel="Cascade magnitude",
    xlim=(0, 1),
    xlabel="Normalized frequency (output Nyquist = 1)",
)
for ax in (fir_ax, pass_ax):
    ax.grid()
    ax.legend()
pass_ax.legend(loc="lower right", fontsize=8)
plt.show()

# %%
fig, axes = plt.subplots(1, 2, sharey=True, layout="constrained")
for ax, (budget, designer) in zip(axes, designs.items(), strict=True):
    designer.plot_impulse_response(ax)
    ax.set_title(f"{budget}-adder budget")
plt.show()
