import numpy as np
import pulp
import pytest

from fird.constraint import LinearConstraint, NyquistConstraint
from fird.designer import FIRDesigner
from fird.objective import LinearObjective, PiecewiseLinearObjective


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
    designer.solve(pulp.PULP_CBC_CMD(msg=False))

    assert designer._problem.status == pulp.LpStatusOptimal
    np.testing.assert_allclose(designer.get_impulse_response(), [0.5, 1, 0.5])
    assert designer.objective_value == pytest.approx(0, abs=1e-8)
    # With one fractional bit, side taps use odd integers. Scaling an already
    # quantized unity-gain design by two would exclude this exact solution.
    if fractional_bits is not None:
        assert pulp.value(designer._coefficients[1]) == 1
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
    designer.solve(pulp.PULP_CBC_CMD(msg=False))

    assert designer._problem.status == pulp.LpStatusOptimal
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
