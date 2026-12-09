import numpy as np
import pyomo.environ as pyo
import pytest

from fird.constraint import StepResponseConstraint
from fird.designer import FIRDesigner
from fird.objective import StepResponseObjective


def test_step_tracking_physical_samples() -> None:
    # Nonmonotone samples include a repeated point and the settled tail.
    samples = [4, 1, 0, 3, 10, 4]
    target = np.array([0, 1, -1, 0.5, 0, 1])
    weights = np.arange(1, 7)
    spec = StepResponseObjective(samples, target, weights)
    taps = np.array([0.75, -0.5, 0.25])
    cascade = np.array([-1, 2])
    gain = 2
    dilated = np.array([0.75, 0, -0.5, 0, 0.25])
    step = np.cumsum(np.convolve(dilated, cascade)) / gain
    observed = np.take(step, samples, mode="clip")
    expected = max(weights * abs(observed - target))
    design = FIRDesigner(
        2,
        spec,
        spec.to_constraint(expected),
        symmetry="none",
        period=2,
        cascade_filter=cascade,
        gain=gain,
        fractional_bits=2,
    )
    for n, tap in enumerate(taps):
        design.problem.constraints.add(design.coefficient_components(n)[0] == tap)
    pyo.assert_optimal_termination(design.solve())
    assert design.objective_value == pytest.approx(expected)


def test_step_envelope_and_compound_cost() -> None:
    # The envelope enforces s[0] >= 1/4 and s[2] == 1.
    first = StepResponseObjective([0], 0)
    design = FIRDesigner(
        2,
        first + first,
        [
            StepResponseConstraint([0], lower=0.25),
            StepResponseConstraint([2], lower=1, upper=1),
        ],
    )
    pyo.assert_optimal_termination(design.solve())
    np.testing.assert_allclose(design.get_impulse_response(), [0.25, 0.5, 0.25])
    assert design.objective_value == pytest.approx(0.5)


def test_invalid_step_specifications() -> None:
    with pytest.raises(ValueError, match="nonnegative integers"):
        StepResponseObjective([-1], 0)
    with pytest.raises(ValueError, match="weights must be positive"):
        StepResponseObjective([0], 1, 0)
    with pytest.raises(ValueError, match="must not exceed"):
        StepResponseConstraint([0], lower=1, upper=0)
    with pytest.raises(ValueError, match="real FIRDesigner"):
        FIRDesigner(2, StepResponseObjective([0], 1), coefficient_domain="complex")
    with pytest.raises(ValueError, match="real cascade"):
        FIRDesigner(2, StepResponseObjective([0], 1), cascade_filter=[1j])
