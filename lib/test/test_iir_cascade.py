import numpy as np
import pyomo.environ as pyo
import pytest
from scipy.signal import freqz

from fird.bound import BoundSolver
from fird.constraint import (
    FlatnessConstraint,
    LinearConstraint,
    NyquistConstraint,
    NyquistRippleConstraint,
    ResponseErrorConstraint,
    StepResponseConstraint,
)
from fird.designer import FIRDesigner
from fird.objective import (
    L1CoefficientsObjective,
    LinearObjective,
    PiecewiseQuadraticObjective,
    ResponseLeastSquaresObjective,
    StepResponseObjective,
)


def test_complex_iir_total_and_designed_scopes() -> None:
    f = np.linspace(-1, 1, 31)
    b = [0.8, -0.1j]
    a = [2, -0.8 + 0.1j]
    taps = np.array([0.3j, 0.4, -0.2 + 0.1j])
    plant = freqz(b, a, worN=f, fs=2)[1]
    stage = freqz(taps, worN=2 * f, fs=2)[1]
    total = stage * plant
    designer = FIRDesigner(
        2,
        ResponseLeastSquaresObjective(f, total),
        designed_constraints=ResponseErrorConstraint(
            [0], stage[15], 0, method="linear"
        ),
        total_constraints=ResponseErrorConstraint([0], total[15], 0, method="linear"),
        coefficient_domain="complex",
        cascade_filter=b,
        cascade_denominator=a,
        period=2,
        gain=3,
    )
    pyo.assert_optimal_termination(designer.solve())
    np.testing.assert_allclose(designer.get_impulse_response(), taps * 3, atol=2e-6)
    np.testing.assert_allclose(designer.frequency_response(f), total, atol=2e-6)
    np.testing.assert_allclose(
        designer.frequency_response(f, scope="designed"), stage, atol=2e-6
    )
    np.testing.assert_allclose(designer.response_error(), 0, atol=2e-6)


def test_signed_amplitude_and_coefficient_bounds() -> None:
    f = np.array([0.0, 0.5, 1.0])
    b, a = [1], [1, -0.5]
    # Negative signed amplitude must not become positive magnitude.
    target = -np.abs(freqz(b, a, worN=f, fs=2)[1])
    settings = {"cascade_filter": b, "cascade_denominator": a, "gain": 2}
    designer = FIRDesigner(0, LinearObjective(f, target, np.ones_like(f)), **settings)
    pyo.assert_optimal_termination(designer.solve())
    np.testing.assert_allclose(designer.get_impulse_response(), [-2])
    np.testing.assert_allclose(designer.response_error(), 0, atol=1e-12)
    bounds = BoundSolver(0, LinearConstraint(f, target, np.zeros_like(f)), **settings)
    bounds.solve()
    np.testing.assert_allclose(bounds.get_bounds(), [[-2], [-2]])


@pytest.mark.parametrize("a", [[], [[1]], [1, np.inf], [0, 0.5]])
def test_invalid_denominator(a: list) -> None:
    with pytest.raises(ValueError, match="cascade_denominator"):
        FIRDesigner(
            1, L1CoefficientsObjective(), cascade_filter=[1], cascade_denominator=a
        )


def test_missing_numerator_and_singular_frequencies() -> None:
    with pytest.raises(ValueError, match="numerator"):
        FIRDesigner(0, L1CoefficientsObjective(), cascade_denominator=[1, 0.5])
    with pytest.raises(ValueError, match="zero at frequency 1"):
        FIRDesigner(
            0,
            ResponseLeastSquaresObjective([1], 0),
            cascade_filter=[1],
            cascade_denominator=[1, 1],
        )
    designer = FIRDesigner(
        0,
        LinearObjective([0], [1], [1]),
        cascade_filter=[1, -1],
        cascade_denominator=[1, 1],
    )
    designer.problem.FilterTap[0].set_value(1)
    np.testing.assert_allclose(designer.frequency_response([0]), [0])
    np.testing.assert_allclose(designer.frequency_response([1], scope="designed"), [1])
    with pytest.raises(ValueError, match="zero at frequency 1"):
        designer.frequency_response([1])


def test_fir_only_specifications_and_constant_denominator() -> None:
    plant = {"cascade_filter": [1], "cascade_denominator": [1, -0.5]}
    step = StepResponseConstraint([0], lower=0)
    FIRDesigner(2, L1CoefficientsObjective(), designed_constraints=step, **plant)
    for constraint in (
        step,
        FlatnessConstraint(0, 1),
        NyquistConstraint(2),
        NyquistRippleConstraint(2, [0], 0.01),
    ):
        with pytest.raises(ValueError, match="IIR cascade"):
            FIRDesigner(
                2, L1CoefficientsObjective(), total_constraints=constraint, **plant
            )
    for objective in (
        StepResponseObjective([0], [1]),
        PiecewiseQuadraticObjective([0, 1], [1, 1]),
    ):
        with pytest.raises(ValueError, match="IIR cascade"):
            FIRDesigner(2, L1CoefficientsObjective() + objective, **plant)
    # A constant denominator scales an FIR; it does not invalidate tap constraints.
    designer = FIRDesigner(
        0,
        L1CoefficientsObjective(),
        total_constraints=StepResponseConstraint([0], lower=1, upper=1),
        cascade_filter=[3],
        cascade_denominator=[2, 0],
    )
    pyo.assert_optimal_termination(designer.solve())
    np.testing.assert_allclose(designer.get_impulse_response(), [2 / 3])
