"""Exercise both solver interfaces with known one-tap optima."""

import numpy as np
import pyomo.environ as pyo

from fird.designer import FIRDesigner
from fird.objective import LinearObjective, ResponseLeastSquaresObjective

continuous = FIRDesigner(0, LinearObjective([0], [0.3], [1]))
pyo.assert_optimal_termination(continuous.solve("highs"))
np.testing.assert_allclose(continuous.get_impulse_response(), [0.3])

fixed = FIRDesigner(0, ResponseLeastSquaresObjective([0], 0.3), fractional_bits=2)
pyo.assert_optimal_termination(fixed.solve("scip_direct"))
np.testing.assert_allclose(fixed.get_impulse_response(), [0.25])
