import numpy as np
import pyomo.environ as pyo
import pytest

from fird.bound import Bound
from fird.designer import FIRDesigner
from fird.objective import (
    ComplexityObjective,
    CompoundObjective,
    FilterOrderObjective,
    L1CoefficientsObjective,
    L2CoefficientsObjective,
    LinearObjective,
    MaxNonzeroCoefficientsObjective,
    MinimaxObjective,
    PiecewiseQuadraticObjective,
    SPTTermObjective,
)


def test_nested_weighted_quadratic_optimum() -> None:
    a = PiecewiseQuadraticObjective([0, 1], [1])
    b = PiecewiseQuadraticObjective([0, 1], [0])
    designer = FIRDesigner(0, 0.5 * (2 * a + b * 6))
    assert pyo.check_optimal_termination(designer.solve())
    np.testing.assert_allclose(designer.get_impulse_response(), [0.25], atol=1e-7)
    assert designer.objective_value == pytest.approx(0.75, abs=1e-10)
    assert len(list(designer._problem.component_data_objects(pyo.Objective))) == 1


def test_multiple_minimax_objectives_have_independent_errors() -> None:
    a = LinearObjective([0], [1], [1])
    b = LinearObjective([0], [0], [1])
    # Equal scaled errors would prefer h=2/3. Their weighted sum prefers h=1.
    designer = FIRDesigner(0, 2 * a + b)
    assert pyo.check_optimal_termination(designer.solve())
    np.testing.assert_allclose(designer.get_impulse_response(), [1], atol=1e-7)
    assert designer.objective_value == pytest.approx(1)


@pytest.mark.parametrize("fractional_bits", [None, 3])
def test_quadratic_l1_tradeoff(fractional_bits: int | None) -> None:
    designer = FIRDesigner(
        0,
        PiecewiseQuadraticObjective([0, 1], [1]) + 0.5 * L1CoefficientsObjective(),
        fractional_bits=fractional_bits,
    )
    assert pyo.check_optimal_termination(designer.solve())
    np.testing.assert_allclose(designer.get_impulse_response(), [0.75], atol=1e-5)
    assert designer.objective_value == pytest.approx(0.4375, abs=1e-7)


@pytest.mark.parametrize("minimax", [False, True])
def test_all_hardware_objectives_share_auxiliary_variables(minimax: bool) -> None:
    objectives = [
        L1CoefficientsObjective(),
        MaxNonzeroCoefficientsObjective(),
        FilterOrderObjective(),
        ComplexityObjective(),
        SPTTermObjective(),
    ]
    values = [0.75, 0.5, 0.625]
    designer = FIRDesigner(
        4,
        MinimaxObjective(objectives) if minimax else sum(objectives),
        fractional_bits=3,
        bounds=Bound(lower=values, upper=values),
    )
    assert pyo.check_optimal_termination(designer.solve())
    # Full L1=3, nonzero=3, order=4, hardware=6 adders+4 registers, SPT=5.
    assert designer.objective_value == pytest.approx(10 if minimax else 25)
    assert len(designer._problem.SPTTerms) == 3


def test_zero_weight_omits_auxiliary_variables_and_requirements() -> None:
    objective = PiecewiseQuadraticObjective([0, 1], [0.3]) + 0 * (
        L1CoefficientsObjective() + ComplexityObjective() + SPTTermObjective()
    )
    designer = FIRDesigner(0, objective)
    assert designer._L1_coefficients is None
    assert designer._Linf_coefficients is None
    assert not hasattr(designer._problem, "SPTTerms")
    assert pyo.check_optimal_termination(designer.solve())
    np.testing.assert_allclose(designer.get_impulse_response(), [0.3], atol=1e-7)


def test_compound_constructor_and_reuse() -> None:
    a = LinearObjective([0], [1], [1])
    objective = CompoundObjective([a, a], [2, 0.5])
    for _ in range(2):
        designer = FIRDesigner(0, objective, bounds=Bound(lower=0, upper=0.5))
        assert pyo.check_optimal_termination(designer.solve())
        assert designer.objective_value == pytest.approx(1.25)


@pytest.mark.parametrize("weight", [-1, -0.5, np.inf, -np.inf, np.nan])
def test_invalid_weights(weight: float) -> None:
    objective = L1CoefficientsObjective()
    with pytest.raises(ValueError, match="finite and nonnegative"):
        objective * weight
    with pytest.raises(ValueError, match="finite and nonnegative"):
        weight * objective


def test_invalid_compound_arguments() -> None:
    objective = L1CoefficientsObjective()
    with pytest.raises(ValueError, match="one entry per objective"):
        CompoundObjective([objective], [])
    with pytest.raises(TypeError, match="must be objectives"):
        CompoundObjective([1])
    with pytest.raises(TypeError, match="integers or floats"):
        CompoundObjective([objective], ["1"])
    with pytest.raises(ValueError, match="combined weights must be finite"):
        (objective * 1e308) * 2
    with pytest.raises(TypeError):
        objective + 1
    with pytest.raises(TypeError):
        objective * objective
    with pytest.raises(TypeError):
        objective - objective


@pytest.mark.parametrize("objectives", [[], [L1CoefficientsObjective()]])
def test_empty_or_all_zero_compound(objectives: list) -> None:
    objective = CompoundObjective(objectives, [0] * len(objectives))
    designer = FIRDesigner(0, objective)
    assert pyo.value(designer._problem.objective) == 0
    assert designer._L1_coefficients is None


def test_public_expression_leaves_objective_creation_to_caller() -> None:
    model = pyo.ConcreteModel()
    model.constraints = pyo.ConstraintList()
    model.coefficients = pyo.Var([0], initialize=0.25)
    expression = PiecewiseQuadraticObjective([0, 1], [1]).expression(
        model, model.coefficients, odd_order=False
    )
    assert pyo.value(expression) == pytest.approx(0.75**2)
    assert not list(model.component_data_objects(pyo.Objective))
    model.objective = pyo.Objective(expr=expression)
    minimax = MinimaxObjective(
        [
            LinearObjective([0], [1], [1]),
            LinearObjective([0], [0], [1]),
        ]
    )
    minimax.expression(model, model.coefficients)
    assert model.objective.expr is expression
    assert len(model.constraints) == 6


def test_weighted_minimax_three_objectives_and_nested_sum() -> None:
    a = LinearObjective([0], [1], [1])
    b = LinearObjective([0], [0], [1])
    c = LinearObjective([0], [0.5], [1])
    objective = MinimaxObjective([MinimaxObjective([2 * a, b]), c])
    designer = FIRDesigner(0, objective + 0.1 * L1CoefficientsObjective())
    assert pyo.check_optimal_termination(designer.solve())
    np.testing.assert_allclose(designer.get_impulse_response(), [2 / 3], atol=1e-7)
    assert designer.objective_value == pytest.approx(11 / 15)
    assert all(
        constraint.body.polynomial_degree() == 1
        for constraint in designer._problem.component_data_objects(pyo.Constraint)
    )


@pytest.mark.parametrize("fractional_bits", [None, 2])
def test_quadratic_minimax(fractional_bits: int | None) -> None:
    designer = FIRDesigner(
        0,
        MinimaxObjective(
            [
                PiecewiseQuadraticObjective([0, 1], [1]),
                PiecewiseQuadraticObjective([0, 1], [0]),
            ]
        ),
        fractional_bits=fractional_bits,
    )
    assert pyo.check_optimal_termination(designer.solve())
    np.testing.assert_allclose(designer.get_impulse_response(), [0.5], atol=1e-5)
    assert designer.objective_value == pytest.approx(0.25, abs=1e-7)


def test_minimax_rejects_empty_or_invalid_components() -> None:
    with pytest.raises(ValueError, match="at least one objective"):
        MinimaxObjective([])
    with pytest.raises(TypeError, match="must be objectives"):
        MinimaxObjective([1])


def test_converted_minimax_preserves_energy_units() -> None:
    limit = MinimaxObjective([L2CoefficientsObjective()]).to_constraint(0.25)
    design = FIRDesigner(0, LinearObjective([0], [1], [1]), constraints=limit)
    pyo.assert_optimal_termination(design.solve())
    np.testing.assert_allclose(design.get_impulse_response(), [0.5], atol=2e-6)
