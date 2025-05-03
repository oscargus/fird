import pytest

import numpy as np

from fird.objective import PiecewiseLinearObjective, FunctionLinearObjective


def test_piecewiselinear_errors():
    with pytest.raises(ValueError, match="bounds must be of even length"):
        PiecewiseLinearObjective([0, 0.2, 0.5], [1, 1, 0, 0], [0.01, 0.001])
    with pytest.raises(ValueError, match="Length of bounds"):
        PiecewiseLinearObjective([0, 0.2, 0.5, 1], [1, 1, 0], [0.01, 0.001])
    with pytest.raises(ValueError, match="Length of weights"):
        PiecewiseLinearObjective([0, 0.2, 0.5, 1], [1, 1, 0, 0], [0.01, 0.001, 0.01])
    with pytest.raises(ValueError, match="Length of points"):
        PiecewiseLinearObjective(
            [0, 0.2, 0.5, 1], [1, 1, 0, 0], [0.01, 0.001], [100, 200, 200]
        )


def test_piecewiselinearobjective():
    c = PiecewiseLinearObjective([0, 0.2, 0.5, 1], [1, 1, 0, 0], [0.01, 0.001])
    assert len(c._frequencies) == 200
    assert len(c._desired_value_points) == 200
    assert len(c._weight_points) == 200


def test_functionlinearobjective():
    c = FunctionLinearObjective([0, 0.3], np.cos)
    assert len(c._frequencies) == 100
    assert len(c._desired_value_points) == 100
    assert len(c._weight_points) == 100


def test_functionlinear_errors():
    with pytest.raises(ValueError, match="bounds must be of even length"):
        FunctionLinearObjective([0, 0.3, 0.5], np.cos)
    with pytest.raises(ValueError, match="Length of points"):
        FunctionLinearObjective([0, 0.3], np.cos, [100, 100])
