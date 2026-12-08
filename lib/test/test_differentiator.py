import numpy as np
import pyomo.environ as pyo
import pytest

from fird.constraint import DifferentiatorConstraint
from fird.designer import FIRDesigner
from fird.objective import DifferentiatorObjective


@pytest.mark.parametrize("order", [0, 0.5, 1, 2])
def test_differentiator_target_and_conversion(order: float) -> None:
    weights = np.arange(1, 6)
    objective = DifferentiatorObjective(
        (-0.8, 0.8), 3.25, order=order, points=5, weights=weights, method="linear"
    )
    omega = np.pi * objective.frequencies
    expected = abs(omega) ** order * np.exp(
        1j * (np.sign(omega) * order * np.pi / 2 - omega * 3.25)
    )
    constraint = objective.to_constraint(0.1)
    assert isinstance(constraint, DifferentiatorConstraint)
    for spec in (objective, constraint, constraint.to_objective()):
        np.testing.assert_allclose(spec._target_values(), expected, atol=1e-14)
        np.testing.assert_array_equal(spec.weights, weights)
        assert spec.method == "linear"


@pytest.mark.parametrize("order", [-1, np.inf, np.nan])
def test_invalid_order(order: float) -> None:
    with pytest.raises(ValueError, match="order"):
        DifferentiatorObjective((-1, 1), 0, order=order)


def test_fractional_differentiator_design() -> None:
    objective = DifferentiatorObjective((-0.75, 0.75), 8, order=0.5, points=33)
    designer = FIRDesigner(
        16, objective, objective.to_constraint(0.22), symmetry="none"
    )
    pyo.assert_optimal_termination(designer.solve())
    response = designer.frequency_response(objective.frequencies)
    assert np.max(abs(response - objective._target_values())) <= 0.22 + 1e-6
