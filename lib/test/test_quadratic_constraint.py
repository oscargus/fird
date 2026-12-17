from typing import Literal

import numpy as np
import pyomo.environ as pyo
import pytest

from fird.constraint import PiecewiseQuadraticConstraint
from fird.designer import FIRDesigner
from fird.farrow import (
    FarrowCoefficientObjective,
    FarrowDesigner,
    FarrowLeastSquaresConstraint,
    FarrowLeastSquaresObjective,
    FarrowStopbandEnergyConstraint,
    FarrowStopbandEnergyObjective,
)
from fird.objective import L1CoefficientsObjective, PiecewiseQuadraticObjective


@pytest.mark.parametrize("fractional_bits", [None, 2])
@pytest.mark.parametrize("gain", [1, 2])
def test_fir_integrated_error_limits_l1_optimum(
    fractional_bits: int | None, gain: float
) -> None:
    # Integral (h/gain-1)^2 <= 1/16 forces h/gain >= 3/4.
    designer = FIRDesigner(
        0,
        L1CoefficientsObjective(),
        PiecewiseQuadraticConstraint([0, 1], [1], 1 / 16),
        fractional_bits=fractional_bits,
        gain=gain,
    )
    assert pyo.check_optimal_termination(designer.solve())
    np.testing.assert_allclose(
        designer.get_impulse_response(), [0.75 * gain], atol=2e-6
    )
    assert designer.objective_value == pytest.approx(0.75 * gain, abs=2e-6)
    assert len(list(designer._problem.component_data_objects(pyo.Objective))) == 1


@pytest.mark.parametrize("symmetry", ["odd", "even"])
@pytest.mark.parametrize("fractional_bits", [None, 2])
def test_fir_constraint_preserves_objective_specification(
    symmetry: Literal["even", "odd"], fractional_bits: int | None
) -> None:
    objective = PiecewiseQuadraticObjective(
        [0.1, 0.3, 0.6, 0.9], [0, 1, 0.2, 0.1], [1, 3]
    )
    constraint = objective.to_constraint(10)
    options = {
        "gain": 3,
        "period": 2,
        "cascade_filter": [0, 2],
        "symmetry": symmetry,
        "fractional_bits": fractional_bits,
    }
    designer = FIRDesigner(5, L1CoefficientsObjective(), constraint, **options)
    for i, var in designer._coefficients.items():
        var.set_value(i + 1 if fractional_bits is not None else (i + 1) / 4)
    expected = pyo.value(
        objective.expression(designer._problem, designer._coefficients, **options)
    )
    row = designer._problem.constraints[1]
    assert pyo.value(row.body) == pytest.approx(expected)
    assert pyo.value(row.upper) == 10
    roundtrip = constraint.to_objective()
    assert isinstance(roundtrip, PiecewiseQuadraticObjective)
    assert pyo.value(
        roundtrip.expression(designer._problem, designer._coefficients, **options)
    ) == pytest.approx(expected)


@pytest.mark.parametrize("fractional_bits", [None, 2])
def test_farrow_sampled_squared_error_limits_l1_optimum(
    fractional_bits: int | None,
) -> None:
    # Weights enter once: 4*((h/2-1)^2 + 1/4) <= 5/4 gives h >= 3/2.
    constraint = FarrowLeastSquaresConstraint(
        [0], [0, 1], 1.25, [1 + 0.5j, 1 + 0.5j], [1, 3]
    )
    designer = FarrowDesigner(
        [1],
        FarrowCoefficientObjective("l1"),
        constraint,
        fractional_bits=fractional_bits,
        gain=2,
    )
    assert pyo.check_optimal_termination(designer.solve())
    assert designer.get_subfilters()[0][0] == pytest.approx(1.5, abs=2e-6)
    assert designer.objective_value == pytest.approx(1.5, abs=2e-6)
    assert len(list(designer.problem.component_data_objects(pyo.Objective))) == 1


@pytest.mark.parametrize("target_kind", ["default", "array", "callable"])
def test_farrow_least_squares_conversion_and_complex_error(target_kind: str) -> None:
    frequencies = np.array([0.1, 0.4, 0.9])
    delays = np.array([-0.5, 0, 0.4])
    desired = None
    if target_kind == "array":
        desired = np.array([1 + 0.2j, 0.3j, 0.2])
    elif target_kind == "callable":

        def desired(f: np.ndarray, mu: np.ndarray) -> np.ndarray:
            return (1 - f) * np.exp(-1j * np.pi * f * (2 + mu))

    objective = FarrowLeastSquaresObjective(frequencies, delays, desired, [1, 2, 4])
    constraint = objective.to_constraint(100)
    designer = FarrowDesigner(
        [3, 2],
        FarrowCoefficientObjective("l1"),
        constraint,
        tap_offsets=[1, 2],
        fractional_bits=[2, None],
        gain=3,
    )
    for p, values in enumerate([[0.25, 0.5, 0.25], [0.3, -0.3]]):
        for n, value in enumerate(values):
            designer.problem.coefficients[p, n].set_value(value * designer._scales[p])
    if desired is None:
        desired = np.exp(
            -1j * np.pi * frequencies[:, None] * (designer.base_delay + delays)
        )
    elif callable(desired):
        desired = desired(frequencies[:, None], delays[None, :])
    error = designer.frequency_response(frequencies, delays) - desired
    expected = np.sum([1, 2, 4] * np.abs(error) ** 2)
    assert pyo.value(designer.problem.constraints[1].body) == pytest.approx(expected)
    roundtrip = constraint.to_objective()
    assert isinstance(roundtrip, FarrowLeastSquaresObjective)
    assert pyo.value(roundtrip.expression(designer)) == pytest.approx(expected)
    other = FarrowDesigner(
        [3, 2], roundtrip, tap_offsets=[1, 2], fractional_bits=[2, None], gain=3
    )
    for index, coefficient in designer.problem.coefficients.items():
        other.problem.coefficients[index].set_value(coefficient.value)
    assert other.objective_value == pytest.approx(expected)


@pytest.mark.parametrize("fractional_bits", [None, 2])
def test_farrow_analytic_energy_bound(fractional_bits: int | None) -> None:
    # Band width 1/2, delay width 2, weight 4: energy = 4*(h/2)^2.
    energy = FarrowStopbandEnergyObjective([0.5, 1], (-1, 1), 4)
    constraint = energy.to_constraint(1)
    designer = FarrowDesigner(
        [1],
        FarrowLeastSquaresObjective([0], [0], [1]),
        constraint,
        fractional_bits=fractional_bits,
        gain=2,
    )
    assert pyo.check_optimal_termination(designer.solve())
    assert designer.get_subfilters()[0][0] == pytest.approx(1, abs=2e-6)
    assert designer.objective_value == pytest.approx(0.25, abs=2e-6)
    roundtrip = constraint.to_objective()
    assert isinstance(roundtrip, FarrowStopbandEnergyObjective)
    assert pyo.value(roundtrip.expression(designer)) == pytest.approx(1, abs=2e-6)
    other = FarrowDesigner([1], roundtrip, fractional_bits=fractional_bits, gain=2)
    other.problem.coefficients[0, 0].set_value(
        designer.problem.coefficients[0, 0].value
    )
    assert other.objective_value == pytest.approx(1, abs=2e-6)


@pytest.mark.parametrize("bound", [-1, np.inf, -np.inf, np.nan])
@pytest.mark.parametrize("kind", ["fir", "sampled", "energy"])
def test_quadratic_constraints_reject_invalid_bounds(bound: float, kind: str) -> None:
    constructors = {
        "fir": lambda: PiecewiseQuadraticConstraint([0, 1], [0], bound),
        "sampled": lambda: FarrowLeastSquaresConstraint([0], [0], bound),
        "energy": lambda: FarrowStopbandEnergyConstraint([0, 1], bound),
    }
    with pytest.raises(ValueError, match="finite and nonnegative"):
        constructors[kind]()


def test_zero_weight_fir_constraint_is_not_a_trivial_boolean() -> None:
    designer = FIRDesigner(
        0,
        PiecewiseQuadraticObjective([0, 1], [1]),
        PiecewiseQuadraticConstraint([0, 1], [1], 0, [0]),
    )
    assert pyo.check_optimal_termination(designer.solve())
    assert designer.get_impulse_response()[0] == pytest.approx(1, abs=1e-6)


def test_farrow_quadratic_bounds_own_specification_data() -> None:
    for source in (
        FarrowLeastSquaresObjective([100, 200], [0], weights=3, fs=1000),
        FarrowStopbandEnergyObjective([100, 200], weights=3, fs=1000),
    ):
        constraint = source.to_constraint(1)
        assert type(constraint._objective) is type(source)
        assert constraint._objective is not source
        source.weights[:] = 7
        restored = constraint.to_objective()
        assert type(restored) is type(source)
        assert constraint.fs == restored.fs == 1000
        np.testing.assert_array_equal(restored.weights, 3)
        restored.weights[:] = 9
        np.testing.assert_array_equal(constraint.to_objective().weights, 3)
