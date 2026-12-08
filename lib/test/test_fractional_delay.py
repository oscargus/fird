import numpy as np
import pyomo.environ as pyo
import pytest

from fird.constraint import FractionalDelayConstraint
from fird.designer import FIRDesigner
from fird.objective import FractionalDelayObjective


def test_fractional_delay_samples_and_conversion() -> None:
    objective = FractionalDelayObjective((-0.8, 0.8), 10.25, points=17)
    assert objective.points == 17
    np.testing.assert_allclose(objective.frequency_range, [-0.8, 0.8])
    np.testing.assert_allclose(
        objective._target_values(),
        np.exp(-1j * np.pi * objective.frequencies * 10.25),
    )
    constraint = objective.to_constraint(0.02)
    assert isinstance(constraint, FractionalDelayConstraint)
    assert constraint.points == objective.points
    np.testing.assert_allclose(constraint._target_values(), objective._target_values())
    converted = constraint.to_objective()
    assert isinstance(converted, FractionalDelayObjective)
    np.testing.assert_allclose(converted._target_values(), objective._target_values())


def test_fractional_delay_design() -> None:
    objective = FractionalDelayObjective((-0.8, 0.8), 10.25, points=41)
    designer = FIRDesigner(
        20,
        objective,
        objective.to_constraint(0.03),
        symmetry="none",
    )
    pyo.assert_optimal_termination(designer.solve())
    response = designer.frequency_response(objective.frequencies)
    error = np.abs(response - objective._target_values())
    assert np.max(error) <= 0.03 + 1e-6


@pytest.mark.parametrize(
    ("frequency_range", "delay", "points", "message"),
    [
        ((0.2, 0.2), 1, 10, "frequency_range"),
        ((-1.1, 0.5), 1, 10, "frequency_range"),
        ((-0.5, 0.5), np.inf, 10, "delay"),
        ((-0.5, 0.5), 1, 1, "points"),
    ],
)
def test_fractional_delay_validation(
    frequency_range: tuple[float, float],
    delay: float,
    points: int,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        FractionalDelayObjective(frequency_range, delay, points=points)
