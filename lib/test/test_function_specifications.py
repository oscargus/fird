from typing import Literal
from unittest.mock import Mock

import numpy as np
import pyomo.environ as pyo
import pytest

from fird.constraint import (
    FunctionQuadraticConstraint,
    PiecewiseFunctionConstraint,
    PiecewiseQuadraticConstraint,
)
from fird.designer import FIRDesigner
from fird.objective import (
    FunctionQuadraticObjective,
    L1CoefficientsObjective,
    PiecewiseFunctionObjective,
    PiecewiseQuadraticObjective,
    RaisedCosineQuadraticObjective,
    RootRaisedCosineQuadraticObjective,
)


def test_piecewise_function_grid_and_discontinuity() -> None:
    constraint = PiecewiseFunctionConstraint(
        [0, 0.3, 0.3, 0.5, 0.8, 1],
        [lambda f: (f, 0.01), lambda _: (1, 0.02), lambda _: (0, 0)],
        sample_number=[4, 3, 3],
    )
    np.testing.assert_allclose(
        constraint._frequencies, [0, 0.1, 0.2, 0.3, 0.3, 0.4, 0.5, 0.8, 0.9, 1]
    )
    np.testing.assert_allclose(
        constraint._desired_value_points, [0, 0.1, 0.2, 0.3, 1, 1, 1, 0, 0, 0]
    )
    ax = Mock()
    constraint.plot(ax)
    assert ax.plot.call_count == 9
    # Each plotted line belongs to just one band.
    assert all(len(call.args[0]) <= 4 for call in ax.plot.call_args_list)


def test_piecewise_function_objective_round_trip() -> None:
    first = Mock(side_effect=[(1, 1), (0.75, 2), (0.5, 4)])
    second = Mock(side_effect=[(0, 5), (0, 10)])
    objective = PiecewiseFunctionObjective(
        [0, 200, 200, 500], [first, second], sample_number=[3, 2], fs=1000
    )
    limit = objective.to_constraint(0.1)
    restored = limit.to_objective()
    assert type(limit) is PiecewiseFunctionConstraint
    assert type(restored) is PiecewiseFunctionObjective
    assert objective.fs == limit.fs == restored.fs == 1000
    np.testing.assert_allclose(limit._deviation_points, [0.1, 0.05, 0.025, 0.02, 0.01])
    np.testing.assert_allclose(restored._weight_points, [1, 2, 4, 5, 10])
    ax = Mock()
    restored.plot(ax)
    left, right = ax.plot.call_args_list
    np.testing.assert_allclose(left.args[0], [0, 100, 200])
    np.testing.assert_allclose(left.args[1], [1, 0.75, 0.5])
    np.testing.assert_allclose(right.args[0], [200, 500])
    np.testing.assert_allclose(right.args[1], [0, 0])
    assert first.call_count == 3
    assert second.call_count == 2
    designer = FIRDesigner(0, restored)
    pyo.assert_optimal_termination(designer.solve())
    # The tightest competing samples have target/weight pairs (0.5, 4) and (0, 10).
    np.testing.assert_allclose(designer.get_impulse_response(), [1 / 7])
    with pytest.raises(ValueError, match="positive weights"):
        PiecewiseFunctionObjective([0, 1], lambda _: (1, 0)).to_constraint(1)


def test_piecewise_function_solve() -> None:
    constraint = PiecewiseFunctionConstraint(
        [0, 1], lambda _: (1, 0.1), sample_number=3
    )
    designer = FIRDesigner(0, L1CoefficientsObjective(), constraint)
    assert pyo.check_optimal_termination(designer.solve())
    assert designer.get_impulse_response()[0] == pytest.approx(0.9)


@pytest.mark.parametrize(
    "cls",
    [
        PiecewiseFunctionConstraint,
        PiecewiseFunctionObjective,
        FunctionQuadraticObjective,
    ],
)
@pytest.mark.parametrize("sample_number", [3, [3, 5]])
def test_sample_number_derives_band_spacing(
    cls: type, sample_number: int | list[int]
) -> None:
    visited = []

    def target(frequency: float) -> float:
        visited.append(frequency)
        return 1

    cls([0, 0.2, 0.4, 1], target, sample_number=sample_number)
    expected = (
        [0, 0.1, 0.2, 0.4, 0.7, 1]
        if sample_number == 3
        else [0, 0.1, 0.2, 0.4, 0.55, 0.7, 0.85, 1]
    )
    np.testing.assert_allclose(visited, expected)


@pytest.mark.parametrize(
    "cls", [RaisedCosineQuadraticObjective, RootRaisedCosineQuadraticObjective]
)
@pytest.mark.parametrize("rolloff", [0, 0.25, 1])
def test_cosine_plot_preserves_curved_target(cls: type, rolloff: float) -> None:
    objective = cls(rolloff)
    ax = Mock()
    objective.plot(ax, plot_range=True, color="blue")
    for call in ax.plot.call_args_list:
        frequencies, values, _ = call.args
        expected = np.ones_like(frequencies)
        if rolloff:
            expected = (
                1
                + np.cos(
                    np.pi
                    * np.clip((2 * frequencies - (1 - rolloff)) / (2 * rolloff), 0, 1)
                )
            ) / 2
            if cls is RootRaisedCosineQuadraticObjective:
                expected = np.sqrt(expected)
        else:
            # At the discontinuity, either band endpoint is valid.
            mask = frequencies != 0.5
            frequencies, values, expected = (
                frequencies[mask],
                values[mask],
                expected[mask],
            )
            expected[frequencies > 0.5] = 0
        np.testing.assert_allclose(values, expected, atol=1e-15)
        assert call.kwargs == {"color": "blue"}
    assert ax.axvspan.call_count == ax.plot.call_count


@pytest.mark.parametrize("symmetry", ["even", "odd"])
@pytest.mark.parametrize("fractional_bits", [None, 3])
def test_function_quadratic_matches_independent_quadrature(
    symmetry: Literal["even", "odd"], fractional_bits: int | None
) -> None:
    objective = FunctionQuadraticObjective(
        [0.1, 0.4, 0.7, 0.95],
        [lambda f: (f**2, 1 + f), lambda f: (np.cos(f), 2)],
        sample_number=[151, 126],
    )
    designer = FIRDesigner(
        5,
        objective,
        symmetry=symmetry,
        fractional_bits=fractional_bits,
        gain=2,
        period=3,
    )
    for i, var in designer._coefficients.items():
        var.set_value(i + 1 if fractional_bits is not None else (i + 1) / 8)
    taps = designer.get_impulse_response()
    nodes, weights = np.polynomial.legendre.leggauss(80)
    expected = 0.0
    for lo, hi in [(0.1, 0.4), (0.7, 0.95)]:
        f = (lo + hi) / 2 + nodes * (hi - lo) / 2
        omega = 3 * np.pi * f
        response = np.exp(-1j * np.outer(omega, np.arange(6))) @ taps
        response *= np.exp(1j * omega * 2.5)
        amplitude = (response.real if symmetry == "even" else -response.imag) / 2
        desired = f**2 if lo == 0.1 else np.cos(f)
        w = 1 + f if lo == 0.1 else 2
        expected += (hi - lo) / 2 * np.dot(weights, w * (amplitude - desired) ** 2)
    assert designer.objective_value == pytest.approx(expected, abs=1e-6)
    assert designer._problem.objective.expr.polynomial_degree() == 2
    limit = objective.to_constraint(0.2)
    assert isinstance(limit, PiecewiseQuadraticConstraint)
    assert pyo.value(
        limit.to_objective().expression(
            designer._problem,
            designer._coefficients,
            symmetry=symmetry,
            fractional_bits=fractional_bits,
            gain=2,
            period=3,
        )
    ) == pytest.approx(designer.objective_value)


def test_function_quadratic_constraint_solve() -> None:
    limit = FunctionQuadraticConstraint([0, 1], lambda _: 1, 1 / 16, sample_number=2)
    designer = FIRDesigner(0, L1CoefficientsObjective(), limit)
    assert pyo.check_optimal_termination(designer.solve())
    assert designer.get_impulse_response()[0] == pytest.approx(0.75, abs=2e-6)
    assert isinstance(limit.to_objective(), FunctionQuadraticObjective)


def test_piecewise_quadratic_conversion() -> None:
    objective = PiecewiseQuadraticObjective([0, 1], [1])
    assert type(objective.to_constraint(0.1)) is PiecewiseQuadraticConstraint
    assert (
        type(objective.to_constraint(0.1).to_objective()) is PiecewiseQuadraticObjective
    )


@pytest.mark.parametrize(
    "cls", [RaisedCosineQuadraticObjective, RootRaisedCosineQuadraticObjective]
)
@pytest.mark.parametrize("rolloff", [0, 1e-18, 0.25, 1])
def test_cosine_integrated_energy(cls: type, rolloff: float) -> None:
    objective = cls(rolloff)
    designer = FIRDesigner(0, objective)
    designer._coefficients[0].set_value(0)
    expected = (1 - rolloff / 4) / 2 if cls is RaisedCosineQuadraticObjective else 0.5
    assert designer.objective_value == pytest.approx(expected, abs=2e-14)


def test_function_quadratic_sampling_converges() -> None:
    errors = []
    for count in (5, 41):
        designer = FIRDesigner(
            0, FunctionQuadraticObjective([0, 1], lambda f: f**2, sample_number=count)
        )
        designer._coefficients[0].set_value(0)
        errors.append(abs(designer.objective_value - 1 / 5))
    assert errors[1] < errors[0] / 50


@pytest.mark.parametrize(
    "cls",
    [
        PiecewiseFunctionConstraint,
        PiecewiseFunctionObjective,
        FunctionQuadraticObjective,
    ],
)
@pytest.mark.parametrize(
    "options",
    [
        {"sample_number": 0},
        {"sample_number": np.nan},
        {"sample_number": np.inf},
        {"sample_number": 1},
        {"sample_number": 2.5},
        {"sample_number": True},
        {"sample_number": [3, 4]},
        {"sample_number": [2.5]},
    ],
)
def test_sampling_validation(cls: type, options: dict) -> None:
    with pytest.raises(ValueError, match="sample_number"):
        cls([0, 1], lambda _: 1, **options)


@pytest.mark.parametrize(
    "cls",
    [
        PiecewiseFunctionConstraint,
        PiecewiseFunctionObjective,
        FunctionQuadraticObjective,
    ],
)
@pytest.mark.parametrize(
    ("bounds", "function"),
    [
        ([], lambda _: 1),
        ([0, 0.5, 1], lambda _: 1),
        ([0, 0], lambda _: 1),
        ([0, 0.7, 0.6, 1], lambda _: 1),
        ([-0.1, 1], lambda _: 1),
        ([0, np.nan], lambda _: 1),
        (np.array([0, 1 + 1j]), lambda _: 1),
        ([0, 1], lambda _: np.complex128(1j)),
        ([0, 1], lambda _: (1, np.complex128(1j))),
        ([0, 1], [lambda _: 1, lambda _: 0]),
        ([0, 1], lambda _: (1, -1)),
        ([0, 1], lambda _: np.nan),
    ],
)
def test_function_validation(cls: type, bounds: list, function: object) -> None:
    with pytest.raises(ValueError, match=r"bounds|bands|functions|weights/deviations"):
        cls(bounds, function)


@pytest.mark.parametrize(
    "cls", [RaisedCosineQuadraticObjective, RootRaisedCosineQuadraticObjective]
)
@pytest.mark.parametrize(
    ("rolloff", "sps"), [(-0.1, 2), (1.1, 2), (np.nan, 2), (0.5, 0), (0.5, 1.5)]
)
def test_cosine_validation(cls: type, rolloff: float, sps: int) -> None:
    with pytest.raises(ValueError, match=r"rolloff|sps"):
        cls(rolloff, sps)
