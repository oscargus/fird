import numpy as np
import pyomo.environ as pyo
import pytest

from fird.bound import BoundSolver
from fird.constraint import (
    FlatnessConstraint,
    L1CoefficientsConstraint,
    LinearConstraint,
    NyquistConstraint,
    ResponseErrorConstraint,
    StepResponseConstraint,
)
from fird.designer import FIRDesigner
from fird.objective import (
    L1CoefficientsObjective,
    LinearObjective,
    ResponseMinimaxObjective,
)


def test_independent_frequency_masks_and_bounds() -> None:
    # The intersection fixes both taps: at DC the cascade doubles the stage
    # amplitude, while period two reverses the outer taps' sign at f=0.5.
    stage = LinearConstraint([0], [1], [0])
    product = LinearConstraint([0, 0.5], [2, np.sqrt(2) / 2], [0, 0])
    settings = {
        "designed_constraints": stage,
        "total_constraints": product,
        "cascade_filter": [1, 1],
        "period": 2,
        "gain": 2,
    }
    designer = FIRDesigner(2, L1CoefficientsObjective(), **settings)
    pyo.assert_optimal_termination(designer.solve())
    np.testing.assert_allclose(designer.get_impulse_response(), [0.25, 1.5, 0.25])
    np.testing.assert_allclose(designer.response_error(scope="designed"), 0, atol=1e-12)
    np.testing.assert_allclose(designer.response_error(), 0, atol=1e-12)
    solver = BoundSolver(2, **settings)
    solver.solve()
    for endpoints in solver.get_bounds():
        np.testing.assert_allclose(endpoints, [1.5, 0.25])


def test_stage_and_product_complex_responses() -> None:
    f = [0.5]
    designer = FIRDesigner(
        0,
        ResponseMinimaxObjective(f, [1 + 1j], method="linear"),
        designed_constraints=ResponseErrorConstraint(f, [1j], 0, method="linear"),
        total_constraints=ResponseErrorConstraint(f, [1 + 1j], 0, method="linear"),
        coefficient_domain="complex",
        cascade_filter=[1, 1],
        gain=2,
    )
    pyo.assert_optimal_termination(designer.solve())
    np.testing.assert_allclose(designer.get_impulse_response(), [2j], atol=1e-12)
    np.testing.assert_allclose(
        designer.frequency_response(f, scope="designed"), [1j], atol=1e-12
    )
    np.testing.assert_allclose(designer.frequency_response(f), [1 + 1j], atol=1e-12)


@pytest.mark.parametrize("adaptive", [False, True])
def test_product_nyquist_uses_physical_grid_and_product_center(adaptive: bool) -> None:
    # Neither the fractional kernel nor the odd stage order is a native tap
    # grid for the product. The zero endpoints give structural zero rows.
    designer = FIRDesigner(
        1,
        L1CoefficientsObjective(),
        total_constraints=NyquistConstraint(2),
        cascade_filter=[0, 0.25, 0.25, 0],
        period=1,
        gain=1,
        fractional_bits=0,
        unity_gain=not adaptive,
    )
    pyo.assert_optimal_termination(designer.solve())
    product = np.convolve(designer.get_impulse_response(), [0, 0.25, 0.25, 0])
    np.testing.assert_allclose(product[::2], [0, designer.gain / 2, 0])


def test_total_nyquist_after_zero_insertion() -> None:
    designer = FIRDesigner(
        2,
        LinearObjective([0], [1], [1]),
        period=2,
        cascade_filter=[1, 2, 1],
        total_constraints=NyquistConstraint(2),
    )
    pyo.assert_optimal_termination(designer.solve())
    expanded = np.zeros(5)
    expanded[::2] = designer.get_impulse_response()
    product = np.convolve(expanded, [1, 2, 1])
    np.testing.assert_allclose(product[1::2], [0, 0.5, 0])
    assert expanded[2] == pytest.approx(0.25)


def test_product_flatness_and_stage_step() -> None:
    # At DC the second centered moment of the product must vanish.
    designer = FIRDesigner(
        2,
        L1CoefficientsObjective(),
        cascade_filter=[1, 2, 1],
        designed_constraints=StepResponseConstraint([2], lower=1, upper=1),
        total_constraints=FlatnessConstraint(0, 2),
    )
    pyo.assert_optimal_termination(designer.solve())
    taps = designer.get_impulse_response()
    assert sum(taps) == pytest.approx(1)
    assert np.dot(np.arange(-2, 3) ** 2, np.convolve(taps, [1, 2, 1])) == pytest.approx(
        0
    )


def test_total_scope_rejects_stage_cost_and_invalid_nyquist_layout() -> None:
    with pytest.raises(TypeError, match=r"L1CoefficientsConstraint.*total_constraints"):
        FIRDesigner(
            2, L1CoefficientsObjective(), total_constraints=L1CoefficientsConstraint(1)
        )
    for cascade, message in (
        ([1, 1], "even filter order"),
        ([1, 2, 3], "linear-phase"),
    ):
        with pytest.raises(ValueError, match=message):
            FIRDesigner(
                2,
                L1CoefficientsObjective(),
                cascade_filter=cascade,
                total_constraints=NyquistConstraint(2),
            )
