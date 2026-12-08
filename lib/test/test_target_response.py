import numpy as np
import pytest

from fird.farrow import FarrowLeastSquaresConstraint
from fird.objective import (
    DifferentiatorObjective,
    PiecewiseQuadraticObjective,
    ResponseMinimaxObjective,
)


def test_differentiator_off_grid() -> None:
    spec = DifferentiatorObjective((-0.5, 0.5), 2.25, order=0.5, points=5)
    omega = np.pi * np.array([0.3, 0, -0.75])
    expected = (1j * omega) ** 0.5 * np.exp(-2.25j * omega)
    for target in (spec, spec.to_constraint(0.1)):
        np.testing.assert_allclose(target.target_response(omega / np.pi), expected)


def test_explicit_target_lookup() -> None:
    spec = ResponseMinimaxObjective([1, 0, 0], [1j, 2, 3])
    np.testing.assert_array_equal(spec.target_response([1, 0, 0]), [1j, 2, 3])
    np.testing.assert_array_equal(spec.target_response([1]), [1j])
    for grid in ([0], [0.5]):
        with pytest.raises(ValueError, match="design samples"):
            spec.target_response(grid)


def test_piecewise_signed_target() -> None:
    spec = PiecewiseQuadraticObjective([0, 0.25, 0.5, 1], [-1, 0, 2, 4])
    for target in (spec, spec.to_constraint(1)):
        np.testing.assert_allclose(
            target.target_response([0.125, 0.375, 0.75]), [-0.5, np.nan, 3]
        )


def test_farrow_target_grid() -> None:
    spec = FarrowLeastSquaresConstraint([0, 1], [-0.5, 0.5], 0.1)
    frequencies = np.array([0.25, -0.25])
    delays = np.array([0.1, 0.2, 0.3])
    np.testing.assert_allclose(
        spec.target_response(frequencies, delays, base_delay=2),
        np.exp(-1j * np.pi * frequencies[:, None] * (2 + delays)),
    )
