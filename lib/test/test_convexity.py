import numpy as np
import pyomo.environ as pyo
import pytest

from fird.designer import FIRDesigner
from fird.farrow import FarrowDesigner, FarrowLeastSquaresObjective
from fird.joint import FIRCoefficients, FIRView, JointFIRDesigner
from fird.objective import (
    MagnitudeMinimaxObjective,
    PiecewiseQuadraticObjective,
    PowerLeastSquaresObjective,
    ResponseLeastSquaresObjective,
    ResponseMinimaxObjective,
)


@pytest.mark.parametrize("kind", ["fir", "farrow", "joint"])
@pytest.mark.parametrize("bits", [None, 3])
def test_designer_convexity_and_integer_domains(kind: str, bits: int | None) -> None:
    if kind == "fir":
        designer = FIRDesigner(
            4, PiecewiseQuadraticObjective([0, 1], [1]), fractional_bits=bits
        )
    elif kind == "farrow":
        designer = FarrowDesigner(
            [3, 3], FarrowLeastSquaresObjective([0, 0.5], [0, 1]), fractional_bits=bits
        )
    else:
        bank = FIRCoefficients(4, fractional_bits=bits)
        view = FIRView(bank)
        designer = JointFIRDesigner(
            {"filter": view}, view.objective(PiecewiseQuadraticObjective([0, 1], [1]))
        )
    assert designer.is_convex() is (bits is None)


@pytest.mark.parametrize(
    "objective",
    [
        ResponseLeastSquaresObjective([0, 0.5], [1, 1j]),
        ResponseMinimaxObjective([0, 0.5], [1, 1j]),
    ],
)
def test_complex_response_convexity(objective: object) -> None:
    designer = FIRDesigner(2, objective, coefficient_domain="complex")
    assert designer.is_convex() is True


def test_active_user_constraints_and_objective_curvature() -> None:
    designer = FIRDesigner(0, PiecewiseQuadraticObjective([0, 1], [1]))
    model = designer.problem
    x = model.FilterTap[0]
    model.user = pyo.Constraint(expr=x**2 <= 1)
    assert designer.is_convex() is True
    model.user.set_value(x**2 >= 0.25)
    assert designer.is_convex() is False
    model.user.set_value(x**2 == 1)
    assert designer.is_convex() is False
    model.user.deactivate()
    assert designer.is_convex() is True
    model.objective.set_value(-(x**2))
    assert designer.is_convex() is False
    model.objective.sense = pyo.maximize
    assert designer.is_convex() is True
    model.objective.set_value(pyo.sin(x))
    assert designer.is_convex() is False
    # Even convex unsupported nonlinear expressions are conservatively False.
    model.objective.sense = pyo.minimize
    model.objective.set_value(x**4)
    assert designer.is_convex() is False


def test_fixed_discrete_variables_and_indefinite_cross_terms() -> None:
    designer = FIRDesigner(
        1, ResponseLeastSquaresObjective([0], 1), symmetry="none", fractional_bits=2
    )
    assert designer.is_convex() is False
    for v in designer.problem.FilterTap.values():
        v.fix(0)
    assert designer.is_convex() is True
    for v in designer.problem.FilterTap.values():
        v.unfix()
        v.domain = pyo.Reals
    x, y = designer.problem.FilterTap.values()
    designer.problem.objective.set_value(x * y)
    assert designer.is_convex() is False
    designer.problem.objective.set_value((x - y) ** 2)
    assert designer.is_convex() is True


def test_magnitude_power_convexity_and_quasiconvex_minimax() -> None:
    for objective, expected in (
        (PowerLeastSquaresObjective(np.linspace(0, 1, 5), 1), True),
        (MagnitudeMinimaxObjective([0, 1], [1, 0]), False),
    ):
        designer = FIRDesigner(2, objective, symmetry="none", phase="minimum")
        assert designer.is_convex() is expected
