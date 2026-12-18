from itertools import pairwise
from typing import Literal

import numpy as np
import pyomo.environ as pyo
import pytest

from fird.constraint import (
    RaisedCosineLeastSquaresConstraint,
    RaisedCosineLinearConstraint,
    RaisedCosineQuadraticConstraint,
    RootRaisedCosineQuadraticConstraint,
)
from fird.designer import FIRDesigner
from fird.objective import (
    L2CoefficientsObjective,
    RaisedCosineLeastSquaresObjective,
    RaisedCosineLinearObjective,
    RaisedCosineQuadraticObjective,
    RootRaisedCosineQuadraticObjective,
)


@pytest.mark.parametrize(
    ("objective_cls", "constraint_cls"),
    [
        (RaisedCosineLinearObjective, RaisedCosineLinearConstraint),
        (RaisedCosineQuadraticObjective, RaisedCosineQuadraticConstraint),
        (RootRaisedCosineQuadraticObjective, RootRaisedCosineQuadraticConstraint),
    ],
)
def test_cosine_constraint_conversions(
    objective_cls: type, constraint_cls: type
) -> None:
    constraint = constraint_cls(0.5, 0.3, sps=4, fs=48000)
    objective = constraint.to_objective()
    assert type(objective) is objective_cls
    restored = objective.to_constraint(0.2)
    assert type(restored) is constraint_cls
    assert restored.fs == objective.fs == 48000
    midpoint = (
        np.sqrt(0.5) if objective_cls is RootRaisedCosineQuadraticObjective else 0.5
    )
    for spec in (constraint, objective, restored):
        np.testing.assert_allclose(spec.target_response([0, 0.25, 1]), [1, midpoint, 0])
    for invalid in (-1, np.inf, np.nan):
        with pytest.raises(ValueError, match="bound"):
            objective.to_constraint(invalid)
        with pytest.raises(ValueError, match="bound"):
            constraint_cls(0.25, invalid)


def test_raised_cosine_linear_envelope() -> None:
    constraint = RaisedCosineLinearConstraint(0, 0.6, points=5, fs=8000)
    objective = constraint.to_objective()
    np.testing.assert_allclose(objective._desired_value_points, [1, 1, 1, 0, 0])
    limit = objective.to_constraint(0.55)
    np.testing.assert_allclose(limit._deviation_points, np.full(5, 0.55))
    designer = FIRDesigner(0, L2CoefficientsObjective(), limit)
    pyo.assert_optimal_termination(designer.solve())
    np.testing.assert_allclose(designer.get_impulse_response(), [0.45], atol=1e-6)
    with pytest.raises(ValueError, match="positive deviations"):
        objective.to_constraint(0).to_objective()


@pytest.mark.parametrize(
    "cls", [RaisedCosineQuadraticObjective, RootRaisedCosineQuadraticObjective]
)
@pytest.mark.parametrize(
    ("rolloff", "sps"),
    [(0, 2), (0.25, 2), (1, 2), (0.25, 1), (1, 1), (1e-8, 3), (1 / 3, 3)],
)
@pytest.mark.parametrize("order", [4, 5])
@pytest.mark.parametrize("symmetry", ["even", "odd"])
@pytest.mark.parametrize("period", [1, 3])
@pytest.mark.parametrize("fractional_bits", [None, 3])
def test_cosine_matches_independent_quadrature(
    cls: type,
    rolloff: float,
    sps: int,
    order: int,
    symmetry: Literal["even", "odd"],
    period: int,
    fractional_bits: int | None,
) -> None:
    objective = cls(rolloff, sps)
    options = {
        "gain": 2,
        "period": period,
        "symmetry": symmetry,
        "fractional_bits": fractional_bits,
        "cascade_filter": [0, -1.5, 0],
    }
    designer = FIRDesigner(order, objective, **options)
    for i, var in designer._coefficients.items():
        if not var.fixed:
            var.set_value(i + 1 if fractional_bits is not None else (i + 1) / 8)
    taps = designer.get_impulse_response()
    nodes, weights = np.polynomial.legendre.leggauss(80)
    edges = sorted({0, 1, min(1, (1 - rolloff) / sps), min(1, (1 + rolloff) / sps)})
    expected = 0.0
    for lower, upper in pairwise(edges):
        frequencies = (lower + upper) / 2 + nodes * (upper - lower) / 2
        omega = period * np.pi * frequencies
        response = np.exp(-1j * np.outer(omega, np.arange(order + 1))) @ taps
        response *= np.exp(1j * omega * order / 2)
        amplitude = (response.real if symmetry == "even" else -response.imag) * 1.5 / 2
        if rolloff == 0:
            target = (frequencies <= 1 / sps).astype(float)
        else:
            phase = np.pi * np.clip(
                (sps * frequencies - (1 - rolloff)) / (2 * rolloff), 0, 1
            )
            target = (1 + np.cos(phase)) / 2
            if cls is RootRaisedCosineQuadraticObjective:
                target = np.sqrt(target)
        expected += (upper - lower) / 2 * np.dot(weights, (amplitude - target) ** 2)
    assert designer.objective_value == pytest.approx(expected, abs=2e-12, rel=2e-12)
    assert designer._problem.objective.expr.polynomial_degree() == 2

    constraint = objective.to_constraint(10)
    roundtrip = constraint.to_objective()
    assert type(roundtrip) is cls
    assert pyo.value(
        roundtrip.expression(
            designer._problem,
            designer._coefficients,
            odd_order=bool(order % 2),
            **options,
        )
    ) == pytest.approx(expected, abs=2e-12, rel=2e-12)
    constraint.add_to_problem(
        designer._problem, designer._coefficients, odd_order=bool(order % 2), **options
    )
    assert pyo.value(designer._problem.constraints[1].body) == pytest.approx(
        expected, abs=2e-12, rel=2e-12
    )


@pytest.mark.parametrize(
    "cls", [RaisedCosineQuadraticObjective, RootRaisedCosineQuadraticObjective]
)
@pytest.mark.parametrize("rolloff", [0, 0.25, 1])
def test_cosine_constant_filter_optimum(cls: type, rolloff: float) -> None:
    designer = FIRDesigner(0, cls(rolloff))
    assert pyo.check_optimal_termination(designer.solve())
    area = (
        0.5
        if cls is RaisedCosineQuadraticObjective
        else (1 - rolloff + 4 * rolloff / np.pi) / 2
    )
    energy = (1 - rolloff / 4) / 2 if cls is RaisedCosineQuadraticObjective else 0.5
    assert designer.get_impulse_response()[0] == pytest.approx(area, abs=1e-7)
    assert designer.objective_value == pytest.approx(energy - area**2, abs=1e-13)


def test_sampled_raised_cosine_cascade() -> None:
    grid = np.array([-0.8, -0.5, 0, 0.5, 0.8])
    weights = np.arange(1, 6)
    delay = 1.5
    objective = RaisedCosineLeastSquaresObjective(
        0.4, grid, delay=delay, amplitude=2, weights=weights
    )
    target = np.array([0, 1, 2, 1, 0]) * np.exp(-1j * np.pi * grid * delay)
    np.testing.assert_allclose(objective.target_response(grid), target)
    designer = FIRDesigner(2, objective, cascade_filter=[1, -0.5])
    for var in designer._coefficients.values():
        var.set_value(0.25)
    z = np.exp(-1j * np.pi * grid)
    response = 0.25 * (1 + z + z**2) * (1 - 0.5 * z)
    assert designer.objective_value == pytest.approx(
        weights @ abs(response - target) ** 2
    )


def test_sampled_raised_cosine_constraint_roundtrip() -> None:
    grid = np.linspace(-1, 1, 17)
    weights = np.linspace(1, 2, len(grid))
    spec = RaisedCosineLeastSquaresConstraint(
        0.4, grid, 10, sps=3, amplitude=2, delay=1.5, weights=weights
    )
    objective = spec.to_objective()
    assert isinstance(objective, RaisedCosineLeastSquaresObjective)
    converted = objective.to_constraint(5)
    assert isinstance(converted, RaisedCosineLeastSquaresConstraint)
    assert converted.bound == 5
    dense = np.linspace(-1, 1, 129)
    np.testing.assert_allclose(
        converted.target_response(dense), spec.target_response(dense)
    )
    recovered = converted.to_objective()
    np.testing.assert_array_equal(recovered.frequencies, grid)
    np.testing.assert_array_equal(recovered.weights, weights)
    with pytest.raises(ValueError, match="bound"):
        objective.to_constraint(-1)

    # Minimize physical tap energy subject to the converted cascade error budget.
    cascade = [1, 0.2]
    designer = FIRDesigner(
        3, L2CoefficientsObjective(), converted, cascade_filter=cascade
    )
    pyo.assert_optimal_termination(designer.solve())
    taps = np.convolve(designer.get_impulse_response(), cascade)
    response = np.exp(-1j * np.pi * np.outer(grid, np.arange(len(taps)))) @ taps
    error = weights @ abs(response - spec.target_response(grid)) ** 2
    assert error == pytest.approx(converted.bound, abs=1e-5)
