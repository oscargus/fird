from itertools import pairwise

import numpy as np
import pyomo.environ as pyo
import pytest

from fird.designer import FIRDesigner
from fird.objective import (
    RaisedCosineQuadraticObjective,
    RootRaisedCosineQuadraticObjective,
)


@pytest.mark.parametrize(
    "cls", [RaisedCosineQuadraticObjective, RootRaisedCosineQuadraticObjective]
)
@pytest.mark.parametrize(
    ("rolloff", "sps"),
    [(0, 2), (0.25, 2), (1, 2), (0.25, 1), (1, 1), (1e-8, 3), (1 / 3, 3)],
)
@pytest.mark.parametrize("order", [4, 5])
@pytest.mark.parametrize("even_symmetry", [True, False])
@pytest.mark.parametrize("period", [1, 3])
@pytest.mark.parametrize("fractional_bits", [None, 3])
def test_cosine_matches_independent_quadrature(
    cls: type,
    rolloff: float,
    sps: int,
    order: int,
    even_symmetry: bool,
    period: int,
    fractional_bits: int | None,
) -> None:
    objective = cls(rolloff, sps)
    options = {
        "gain": 2,
        "period": period,
        "even_symmetry": even_symmetry,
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
        amplitude = (response.real if even_symmetry else -response.imag) * 1.5 / 2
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
