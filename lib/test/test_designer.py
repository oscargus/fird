import numpy as np
import pyomo.environ as pyo
import pytest

from fird.constraint import (
    CoefficientBoundConstraint,
    L1CoefficientsConstraint,
    LinearConstraint,
    MaxNonzeroCoefficientsConstraint,
    NyquistConstraint,
)
from fird.designer import FIRDesigner
from fird.objective import (
    L1CoefficientsObjective,
    LinearObjective,
    MaxNonzeroCoefficientsObjective,
    PiecewiseLinearObjective,
)


def test_continuous_lp_fir() -> None:
    o = PiecewiseLinearObjective([0, 0.3, 0.5, 1], [1, 1, 0, 0], [1, 1])
    d = FIRDesigner(30, o)
    d.solve()


def test_continuous_lp_fir_fixed() -> None:
    o = PiecewiseLinearObjective([0, 0.3, 0.5, 1], [1, 1, 0, 0], [1, 1])
    d = FIRDesigner(30, o, fractional_bits=7)
    d.solve()


@pytest.mark.parametrize("fractional_bits", [None, 1])
@pytest.mark.parametrize("constraint_list", [False, True])
def test_nyquist_gain(fractional_bits: int | None, constraint_list: bool) -> None:
    nyquist = NyquistConstraint(2)
    designer = FIRDesigner(
        4,
        LinearObjective([0, 1], [1, 0], [1, 1]),
        [nyquist] if constraint_list else nyquist,
        gain=2,
        fractional_bits=fractional_bits,
    )
    results = designer.solve()

    assert pyo.check_optimal_termination(results)
    np.testing.assert_allclose(designer.get_impulse_response(), [0.5, 1, 0.5])
    assert designer.objective_value == pytest.approx(0, abs=1e-8)
    # With one fractional bit, side taps use odd integers. Scaling an already
    # quantized unity-gain design by two would exclude this exact solution.
    if fractional_bits is not None:
        assert pyo.value(designer._coefficients[1]) == 1
        np.testing.assert_allclose(
            designer.get_impulse_response(apytypes=True).to_numpy(), [0.5, 1, 0.5]
        )


@pytest.mark.parametrize("filter_order", [4, 5])
@pytest.mark.parametrize("cascade_filter", [None, [2.0]])
@pytest.mark.parametrize("period", [1, 2])
@pytest.mark.parametrize("fractional_bits", [None, 2])
@pytest.mark.parametrize("constrain_response", [False, True])
def test_gain_response(
    filter_order: int,
    cascade_filter: list[float] | None,
    period: int,
    fractional_bits: int | None,
    constrain_response: bool,
) -> None:
    # Specify the same physical filter through normalized responses, exercising
    # both parity branches with and without a cascade and a frequency period.
    taps = np.arange(1, (filter_order + 1) // 2 + 1) / 4
    frequencies = np.linspace(0, 1, 17)
    gain = 3
    desired = np.zeros_like(frequencies)
    for i, tap in enumerate(taps):
        index = i + 0.5 if filter_order % 2 else i
        weight = 2 if filter_order % 2 or i else 1
        desired += weight * tap * np.cos(index * frequencies * period * np.pi)
    desired *= (1 if cascade_filter is None else cascade_filter[0]) / gain
    response = LinearObjective(frequencies, desired, np.ones_like(frequencies))
    constraints = (
        LinearConstraint(frequencies, desired, np.full_like(frequencies, 1e-8))
        if constrain_response
        else None
    )
    objective = LinearObjective([0], [0], [1]) if constrain_response else response
    designer = FIRDesigner(
        filter_order,
        objective,
        constraints,
        fractional_bits=fractional_bits,
        cascade_filter=cascade_filter,
        period=period,
        gain=gain,
    )
    results = designer.solve()

    assert pyo.check_optimal_termination(results)
    expected = (
        np.concatenate((taps[::-1], taps))
        if filter_order % 2
        else np.concatenate((taps[:0:-1], taps))
    )
    np.testing.assert_allclose(designer.get_impulse_response(), expected, atol=1e-6)
    if not constrain_response:
        assert designer.objective_value == pytest.approx(0, abs=1e-7)


@pytest.mark.parametrize("gain", [0, -1, float("inf"), float("nan")])
def test_invalid_gain(gain: float) -> None:
    with pytest.raises(ValueError, match="gain must be finite and positive"):
        FIRDesigner(4, LinearObjective([0], [1], [1]), gain=gain)


@pytest.mark.parametrize("solver_name", [None, "highs", "appsi_highs"])
def test_solver_selection(solver_name: str | None) -> None:
    designer = FIRDesigner(4, LinearObjective([0, 1], [1, 0], [1, 1]))
    results = designer.solve(solver_name)

    assert pyo.check_optimal_termination(results)
    np.testing.assert_allclose(designer.get_impulse_response(), [0.25, 0.5, 0.25])


def test_configured_solver_and_resolve() -> None:
    solver = pyo.SolverFactory("highs")
    solver.options["time_limit"] = 60
    designer = FIRDesigner(4, LinearObjective([0, 1], [1, 0], [1, 1]))
    assert pyo.check_optimal_termination(designer.solve(solver))

    # A configured persistent solver must also see constraints added after a solve.
    CoefficientBoundConstraint(upper=0.25).add_to_problem(
        designer._problem, designer._coefficients
    )
    assert pyo.check_optimal_termination(designer.solve(solver))
    assert designer.objective_value == pytest.approx(0.25)


@pytest.mark.parametrize("fractional_bits", [None, 2])
@pytest.mark.parametrize("objective_kind", ["response", "l1", "nonzero"])
def test_coefficient_constraints_and_objectives(
    fractional_bits: int | None, objective_kind: str
) -> None:
    scale = 2 ** (fractional_bits or 0)
    objectives = {
        "response": LinearObjective([0, 1], [1, 0], [1, 1]),
        "l1": L1CoefficientsObjective(),
        "nonzero": MaxNonzeroCoefficientsObjective(),
    }
    designer = FIRDesigner(
        4,
        objectives[objective_kind],
        [
            NyquistConstraint(2),
            LinearConstraint([0], [1], [0]),
            CoefficientBoundConstraint(lower=-1, upper=1),
            L1CoefficientsConstraint(1.5 * scale),
            MaxNonzeroCoefficientsConstraint(2),
        ],
        gain=2,
        fractional_bits=fractional_bits,
    )
    assert pyo.check_optimal_termination(designer.solve())
    np.testing.assert_allclose(designer.get_impulse_response(), [0.5, 1, 0.5])
    expected_objective = {"response": 0, "l1": 1.5 * scale, "nonzero": 2}
    assert designer.objective_value == pytest.approx(expected_objective[objective_kind])
