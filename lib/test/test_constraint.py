import pytest

from fird.constraint import PiecewiseLinearConstraint


def test_piecewiselinear_errors():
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


def test_piecewiselinearconstraint():
    c = PiecewiseLinearConstraint([0, 0.2, 0.5, 1], [1, 1, 0, 0], [0.01, 0.001])
    assert len(c._frequencies) == 200
    assert len(c._desired_value_points) == 200
    assert len(c._deviation_points) == 200
