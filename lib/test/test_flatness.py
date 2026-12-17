from typing import Literal

import numpy as np
import pyomo.environ as pyo
import pytest
from pyomo.repn import generate_standard_repn

from fird.constraint import FlatnessConstraint, LinearConstraint
from fird.designer import FIRDesigner
from fird.objective import L1CoefficientsObjective, LinearObjective


@pytest.mark.parametrize("frequency", [-0.1, 1.1, np.nan, np.inf, [0]])
def test_invalid_frequency(frequency: object) -> None:
    with pytest.raises(ValueError, match="frequency must"):
        FlatnessConstraint(frequency, 2)


@pytest.mark.parametrize("order", [0, -1, 1.5, True])
def test_invalid_order(order: object) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        FlatnessConstraint(0, order)


def test_no_objective_conversion() -> None:
    with pytest.raises(TypeError, match="Cannot convert FlatnessConstraint"):
        FlatnessConstraint(0, 2).to_objective()


@pytest.mark.parametrize("filter_order", [5, 6])
@pytest.mark.parametrize("symmetry", ["even", "odd"])
@pytest.mark.parametrize("period", [1, 3])
def test_derivative_rows(
    filter_order: int, symmetry: Literal["even", "odd"], period: int
) -> None:
    model = pyo.ConcreteModel()
    model.c = pyo.Var(range(filter_order // 2 + 1))
    model.constraints = pyo.ConstraintList()
    frequency = 0.23
    FlatnessConstraint(frequency, 4).add_to_problem(
        model,
        model.c,
        odd_order=bool(filter_order % 2),
        symmetry=symmetry,
        period=period,
    )
    # Independent reference: differentiate the full complex FIR response
    # after removing linear phase, rather than the implementation's trig basis.
    positions = np.arange(filter_order + 1) - filter_order / 2
    for derivative, row in enumerate(model.constraints.values(), start=1):
        full = (1j * np.pi * period * positions) ** derivative * np.exp(
            1j * np.pi * period * positions * frequency
        )
        expected = []
        for index in model.c:
            offset = index + (0.5 if filter_order % 2 else 0)
            right = np.flatnonzero(positions == offset)[0]
            left = np.flatnonzero(positions == -offset)[0]
            if left == right:
                value = full[right] if symmetry == "even" else 0j
            else:
                value = full[right] + (1 if symmetry == "even" else -1) * full[left]
            expected.append(value.real if symmetry == "even" else value.imag)
        repn = generate_standard_repn(row.body)
        actual = np.zeros(len(model.c))
        for var, value in zip(repn.linear_vars, repn.linear_coefs, strict=True):
            actual[var.index()] = value
        expected = np.asarray(expected)
        np.testing.assert_allclose(
            actual / np.max(np.abs(actual)),
            expected / np.max(np.abs(expected)),
            atol=1e-12,
        )
        assert row.equality
    assert len(list(model.component_data_objects(pyo.Var))) == len(model.c)


@pytest.mark.parametrize(
    ("fractional_bits", "unity_gain"), [(None, True), (4, True), (4, False)]
)
def test_exact_flat_lowpass(fractional_bits: int | None, unity_gain: bool) -> None:
    # These conditions uniquely specify [1, 4, 6, 4, 1]/16 times gain.
    designer = FIRDesigner(
        4,
        L1CoefficientsObjective(),
        [
            LinearConstraint([0, 1], [1, 0], [0, 0]),
            FlatnessConstraint(1, 3),
        ],
        fractional_bits=fractional_bits,
        gain=3,
        unity_gain=unity_gain,
    )
    assert pyo.check_optimal_termination(designer.solve())
    np.testing.assert_allclose(
        designer.get_impulse_response() / designer.gain,
        np.array([1, 4, 6, 4, 1]) / 16,
        atol=1e-10,
    )


def test_structural_zeros_and_constant_response() -> None:
    for order in [0, 4]:
        designer = FIRDesigner(
            order,
            LinearObjective([0], [1], [1]),
            FlatnessConstraint(0, 1),
        )
        assert len(designer._problem.constraints) == 2  # Objective rows only.
        assert pyo.check_optimal_termination(designer.solve())


def test_cascade_rejected() -> None:
    with pytest.raises(ValueError, match="does not support cascade"):
        FIRDesigner(
            4,
            LinearObjective([0], [1], [1]),
            FlatnessConstraint(0, 2),
            cascade_filter=[1, 1],
        )
