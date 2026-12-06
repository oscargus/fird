"""Solution extraction respects discrete domains before evaluating expressions."""

import numpy as np
import pyomo.environ as pyo
import pytest

from fird._solution import _solution_value
from fird.designer import FIRDesigner
from fird.farrow import FarrowDesigner, FarrowLeastSquaresObjective
from fird.joint import FIRCoefficients, FIRView, JointFIRDesigner
from fird.objective import LinearObjective, ResponseLeastSquaresObjective


@pytest.mark.parametrize("domain", [pyo.Integers, pyo.NonNegativeIntegers, pyo.Binary])
@pytest.mark.parametrize("fixed", [False, True])
def test_discrete_values_in_named_and_nonlinear_expressions(
    domain: object, fixed: bool
) -> None:
    model = pyo.ConcreteModel()
    model.discrete = pyo.Var(domain=domain)
    model.discrete.set_value(1 - 1e-7, skip_validation=True)
    if fixed:
        model.discrete.fix()
    model.continuous = pyo.Var(initialize=0.25 + 1e-7)
    model.scaled = pyo.Expression(expr=model.discrete / 8)
    expression = model.scaled**2 + model.discrete * model.continuous
    assert _solution_value(model.discrete) == 1
    assert _solution_value(expression) == 1 / 64 + 0.25 + 1e-7
    assert model.discrete.value == 1 - 1e-7


def test_uninitialized_values_preserve_pyomo_exception_behavior() -> None:
    model = pyo.ConcreteModel()
    model.integer = pyo.Var(domain=pyo.Integers)
    model.continuous = pyo.Var()
    for var in (model.integer, model.continuous):
        assert _solution_value(var, exception=False) is None
        with pytest.raises(ValueError, match="uninitialized"):
            _solution_value(var)
    assert _solution_value(0.125) == 0.125


@pytest.mark.parametrize("fractional_bits", [None, 0, 3])
@pytest.mark.parametrize("symmetry", ["none", "even", "odd", "conjugate"])
def test_fir_extraction_rounds_native_components(
    fractional_bits: int | None, symmetry: str
) -> None:
    designer = FIRDesigner(
        1,
        ResponseLeastSquaresObjective([0], 0),
        coefficient_domain="complex",
        symmetry=symmetry,
        fractional_bits=fractional_bits,
    )
    for var in designer.problem.FilterTap.values():
        var.set_value(2 - 1e-7, skip_validation=True)
    for var in designer.problem.FilterTapImag.values():
        var.set_value(-1 + 1e-7, skip_validation=True)
    expected = 2 - 1j if fractional_bits is not None else (2 - 1e-7) + (-1 + 1e-7) * 1j
    expected /= 2 ** (fractional_bits or 0)
    left = {
        "none": expected,
        "even": expected,
        "odd": -expected,
        "conjugate": expected.conjugate(),
    }[symmetry]
    np.testing.assert_array_equal(designer.get_impulse_response(), [left, expected])
    if fractional_bits is not None:
        np.testing.assert_array_equal(
            designer.get_impulse_response(apytypes=True).to_numpy(), [left, expected]
        )


def test_farrow_extraction_rounds_before_branch_scaling() -> None:
    designer = FarrowDesigner(
        [1, 1],
        FarrowLeastSquaresObjective([0], [0, 1], 0),
        fractional_bits=[2, None],
        coefficient_domain="complex",
        gain=3,
    )
    for p in range(2):
        designer.problem.coefficients[p, 0].set_value(2 - 1e-7, skip_validation=True)
        designer.problem.coefficients_imag[p, 0].set_value(
            -1 + 1e-7, skip_validation=True
        )
    expected = [np.array([0.5 - 0.25j]), np.array([(2 - 1e-7) + (-1 + 1e-7) * 1j])]
    for actual, branch in zip(designer.get_subfilters(), expected, strict=True):
        np.testing.assert_array_equal(actual, branch)
    np.testing.assert_array_equal(
        designer.get_impulse_response(1), expected[0] + expected[1]
    )
    np.testing.assert_allclose(
        designer.frequency_response([0], [0, 1]),
        [[expected[0][0] / 3, (expected[0][0] + expected[1][0]) / 3]],
        rtol=0,
        atol=1e-15,
    )


def test_joint_extraction_rounds_bank_values_before_tap_operations() -> None:
    bank = FIRCoefficients(0, fractional_bits=3)
    view = FIRView(bank)
    designer = JointFIRDesigner(
        {"filter": view, "squared": view * view},
        view.objective(LinearObjective([0], [0], [1])),
    )
    for var in designer.problem._joint_contexts[bank]._coefficients.values():
        var.set_value(2 - 1e-7, skip_validation=True)
    np.testing.assert_array_equal(designer.get_coefficients(bank), [0.25])
    np.testing.assert_array_equal(designer.get_impulse_response("filter"), [0.25])
    np.testing.assert_array_equal(designer.get_impulse_response("squared"), [0.0625])


def test_objective_rounds_binary_variables_without_rounding_continuous_values() -> None:
    designer = FIRDesigner(0, ResponseLeastSquaresObjective([0], 0))
    designer.problem.binary = pyo.Var(domain=pyo.Binary, initialize=1 - 1e-7)
    designer.problem.integer = pyo.Var(domain=pyo.Integers, initialize=-2 + 1e-7)
    designer.problem.continuous = pyo.Var(initialize=0.25 + 1e-7)
    designer.problem.objective.set_value(
        0.5 * designer.problem.binary
        + designer.problem.integer**2
        + designer.problem.continuous
    )
    assert designer.objective_value == 4.75 + 1e-7
    assert designer.problem.binary.value == 1 - 1e-7
    assert designer.problem.integer.value == -2 + 1e-7
