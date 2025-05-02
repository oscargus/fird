import pytest

from fird.objective import PiecewiseLinearObjective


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
