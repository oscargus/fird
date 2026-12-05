from unittest.mock import Mock

import numpy as np
import pytest

from fird.objective import (
    FunctionLinearObjective,
    LinearObjective,
    PiecewiseLinearObjective,
)


def test_piecewiselinear_errors() -> None:
    with pytest.raises(ValueError, match="bounds must be of even length"):
        PiecewiseLinearObjective([0, 0.2, 0.5], [1, 1, 0, 0], [1, 10])
    with pytest.raises(ValueError, match="Length of bounds"):
        PiecewiseLinearObjective([0, 0.2, 0.5, 1], [1, 1, 0], [1, 10])
    with pytest.raises(ValueError, match="Length of weights"):
        PiecewiseLinearObjective([0, 0.2, 0.5, 1], [1, 1, 0, 0], [1, 10, 1])
    with pytest.raises(ValueError, match="Length of points"):
        PiecewiseLinearObjective(
            [0, 0.2, 0.5, 1], [1, 1, 0, 0], [0.01, 0.001], [100, 200, 200]
        )


def test_piecewiselinearobjective() -> None:
    c = PiecewiseLinearObjective([0, 0.2, 0.5, 1], [1, 1, 0, 0], [1, 10])
    assert len(c._frequencies) == 200
    assert len(c._desired_value_points) == 200
    assert len(c._weight_points) == 200


def test_piecewiselinearobjective_no_weights() -> None:
    c = PiecewiseLinearObjective([0, 0.2, 0.5, 1], [1, 1, 0, 0])
    assert len(c._frequencies) == 200
    assert len(c._desired_value_points) == 200
    assert len(c._weight_points) == 200


def test_functionlinearobjective() -> None:
    c = FunctionLinearObjective([0, 0.3], lambda f: (np.cos(f), 1))
    assert len(c._frequencies) == 100
    assert len(c._desired_value_points) == 100
    assert len(c._weight_points) == 100


def test_functionlinear_errors() -> None:
    with pytest.raises(ValueError, match="bounds must be of even length"):
        FunctionLinearObjective([0, 0.3, 0.5], lambda f: (np.cos(f), 1))
    with pytest.raises(ValueError, match="Length of points"):
        FunctionLinearObjective([0, 0.3], lambda f: (np.cos(f), 1), [100, 100])


def test_objective_to_constraint_uses_inverse_weights() -> None:
    objective = LinearObjective([0, 1], [1, 0], [1, 10])
    constraint = objective.to_constraint(0.1)
    np.testing.assert_allclose(constraint._deviation_points, [0.1, 0.01])
    np.testing.assert_allclose(constraint.to_objective()._weight_points, [1, 10])


@pytest.mark.parametrize("weight", [0, -1, np.inf, np.nan])
def test_objective_to_constraint_rejects_invalid_weights(weight: float) -> None:
    with pytest.raises(ValueError, match="positive weights"):
        LinearObjective([0], [1], [weight]).to_constraint(0.1)


@pytest.mark.parametrize("bound", [-1, np.inf, np.nan])
def test_objective_to_constraint_rejects_invalid_bound(bound: float) -> None:
    with pytest.raises(ValueError, match="nonnegative"):
        LinearObjective([0], [1], [1]).to_constraint(bound)


@pytest.mark.parametrize("kind", ["linear", "piecewise", "function"])
def test_objective_plot_scaling_and_kwargs(kind: str) -> None:
    objectives = {
        "linear": LinearObjective([0, 0.5], [1, 1], [1, 1]),
        "piecewise": PiecewiseLinearObjective([0, 0.5], [1, 1]),
        "function": FunctionLinearObjective([0, 0.5], lambda _: 1),
    }
    axes = Mock()
    objectives[kind].plot(axes, frequency_scale=100, label="desired")
    call = axes.plot.call_args
    assert call.args[0][0] == 0
    assert call.args[0][-1] == 50
    assert call.kwargs["label"] == "desired"
