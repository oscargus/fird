import numpy as np
import pytest

from fird.objective import FunctionLinearObjective, PiecewiseLinearObjective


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
