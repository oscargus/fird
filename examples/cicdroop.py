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

import matplotlib.pyplot as plt
import numpy as np
import pyomo.environ as pyo
from scipy.signal import freqz

from fird.bound import Bound
from fird.constraint import ComplexityConstraint, LinearConstraint
from fird.designer import FIRDesigner
from fird.objective import LinearObjective

# %%
# Weight the inverse-CIC target by the CIC magnitude so that the minimax
# objective measures ripple of the cascade rather than error of the FIR alone.
decimation = 8
stages = 3


def cic_magnitude(f: np.ndarray) -> np.ndarray:
    """Evaluate the normalized CIC magnitude, including its limit at DC."""
    return (np.sinc(f / 2) / np.sinc(f / (2 * decimation))) ** stages


passband = np.linspace(0, 0.25, 33)
upper_band = np.linspace(0.75, 1, 33)
cic_passband = cic_magnitude(passband)
objective = LinearObjective(passband, 1 / cic_passband, cic_passband)
limit = LinearConstraint(
    upper_band, np.zeros_like(upper_band), 0.99 * np.ones_like(upper_band)
)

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
    model = designer.problem
    adders = model.StructuralAdders[0] + model.MultiplierAdders[0]
    model.constraints.add(adders == budget)
    pyo.assert_optimal_termination(designer.solve())
    designs[budget] = designer

# %%
# Evaluate on a separate dense grid; this checks between the design samples
# without claiming a continuous-frequency bound.
f = np.linspace(0, 1, 4097)
cic = cic_magnitude(f)
fig, (fir_ax, pass_ax) = plt.subplots(2, 1, layout="constrained")
objective.plot(fir_ax, frequency_scale=1)
limit.plot(fir_ax, frequency_scale=1, desired_line=None)
pass_ax.plot(f[f <= 0.25], cic[f <= 0.25], "--", label="CIC alone")
for budget, designer in designs.items():
    taps = designer.get_impulse_response()
    _, response = freqz(taps, worN=np.pi * f)
    magnitude = np.abs(response)
    combined = cic * magnitude
    label = f"{budget}-adder budget"
    fir_ax.plot(f, magnitude, label=label)
    pass_ax.plot(f[f <= 0.25], combined[f <= 0.25], label=label)
    print(
        f"{label}: peak passband error {max(abs(combined[f <= 0.25] - 1)):.5g}, "
        f"peak upper-band FIR magnitude {max(magnitude[f >= 0.75]):.5g}"
    )
fir_ax.set(ylabel="FIR magnitude", xlabel="Frequency / output Nyquist")
pass_ax.set(ylabel="Cascade magnitude", xlabel="Frequency / output Nyquist")
for ax in (fir_ax, pass_ax):
    ax.grid()
    ax.legend()
plt.show()

# %%
fig, axes = plt.subplots(1, 2, sharey=True, layout="constrained")
for ax, (budget, designer) in zip(axes, designs.items(), strict=True):
    designer.plot_impulse_response(ax)
    ax.set_title(f"{budget}-adder budget")
plt.show()
