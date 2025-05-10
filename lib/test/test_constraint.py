import numpy as np
import pytest

from fird.constraint import FunctionLinearConstraint, PiecewiseLinearConstraint
from fird.objective import LinearObjective


def test_piecewiselinear_errors() -> None:
    with pytest.raises(ValueError, match="bounds must be of even length"):
        PiecewiseLinearConstraint([0, 0.2, 0.5], [1, 1, 0, 0], [0.01, 0.001])
    with pytest.raises(ValueError, match="Length of bounds"):
        PiecewiseLinearConstraint([0, 0.2, 0.5, 1], [1, 1, 0], [0.01, 0.001])
    with pytest.raises(ValueError, match="Length of deviations"):
        PiecewiseLinearConstraint([0, 0.2, 0.5, 1], [1, 1, 0, 0], [0.01, 0.001, 0.01])
    with pytest.raises(ValueError, match="Length of points"):
        PiecewiseLinearConstraint(
            [0, 0.2, 0.5, 1], [1, 1, 0, 0], [0.01, 0.001], [100, 200, 200]
        )


def test_piecewiselinearconstraint_default_points() -> None:
    c = PiecewiseLinearConstraint([0, 0.2, 0.5, 1], [1, 1, 0, 0], [0.01, 0.001])
    assert len(c._frequencies) == 200
    assert len(c._desired_value_points) == 200
    assert len(c._deviation_points) == 200


def test_piecewiselinearconstraint() -> None:
    c = PiecewiseLinearConstraint(
        [0, 0.2, 0.5, 1], [1, 1, 0, 0], [0.01, 0.001], [300, 400]
    )
    assert len(c._frequencies) == 700
    assert len(c._desired_value_points) == 700
    assert len(c._deviation_points) == 700


def test_piecewiselinearconstraint_to_objective() -> None:
    o = PiecewiseLinearConstraint(
        [0, 0.2, 0.5, 1], [1, 1, 0, 0], [0.01, 0.001], [300, 400]
    ).to_objective()
    assert isinstance(o, LinearObjective)
    assert len(o._frequencies) == 700
    assert len(o._desired_value_points) == 700
    assert len(o._weight_points) == 700


def test_functionlinearconstraint_default_points() -> None:
    c = FunctionLinearConstraint([0, 0.3], lambda f: (np.cos(f), 0.01))
    assert len(c._frequencies) == 100
    assert len(c._desired_value_points) == 100
    assert len(c._deviation_points) == 100


def test_functionlinearconstraint() -> None:
    c = FunctionLinearConstraint([0, 0.3], lambda f: (np.cos(f), 0.01), 400)
    assert len(c._frequencies) == 400
    assert len(c._desired_value_points) == 400
    assert len(c._deviation_points) == 400


def test_functionlinearconstraint_to_objective() -> None:
    o = FunctionLinearConstraint(
        [0, 0.3], lambda f: (np.cos(f), 0.01), 400
    ).to_objective()
    assert isinstance(o, LinearObjective)
    assert len(o._frequencies) == 400
    assert len(o._desired_value_points) == 400
    assert len(o._weight_points) == 400


def test_functionlinear_errors() -> None:
    with pytest.raises(ValueError, match="bounds must be of even length"):
        FunctionLinearConstraint([0, 0.3, 0.5], lambda f: (np.cos(f), 0.01))
    with pytest.raises(ValueError, match="Length of points"):
        FunctionLinearConstraint([0, 0.3], lambda f: (np.cos(f), 0.01), [100, 100])
