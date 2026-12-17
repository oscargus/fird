from typing import Literal

import highspy
import numpy as np
import pyomo.environ as pyo
import pytest

from fird.bound import Bound
from fird.constraint import (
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
        2,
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
    taps = np.arange(1, filter_order // 2 + 2) / 4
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
        FIRDesigner(2, LinearObjective([0], [1], [1]), gain=gain)


@pytest.mark.parametrize("solver_name", [None, "highs", "appsi_highs"])
def test_solver_selection(solver_name: str | None) -> None:
    designer = FIRDesigner(2, LinearObjective([0, 1], [1, 0], [1, 1]))
    results = designer.solve(solver_name)

    assert pyo.check_optimal_termination(results)
    np.testing.assert_allclose(designer.get_impulse_response(), [0.25, 0.5, 0.25])


def test_configured_solver_and_resolve() -> None:
    solver = pyo.SolverFactory("highs")
    solver.options["time_limit"] = 60
    designer = FIRDesigner(2, LinearObjective([0, 1], [1, 0], [1, 1]))
    assert pyo.check_optimal_termination(designer.solve(solver))

    # A configured persistent solver must also see constraints added after a solve.
    Bound(upper=0.25).apply_to(designer._coefficients)
    assert pyo.check_optimal_termination(designer.solve(solver))
    assert designer.objective_value == pytest.approx(0.25)


@pytest.mark.parametrize("fractional_bits", [None, 2])
@pytest.mark.parametrize("objective_kind", ["response", "l1", "nonzero"])
def test_coefficient_constraints_and_objectives(
    fractional_bits: int | None, objective_kind: str
) -> None:
    objectives = {
        "response": LinearObjective([0, 1], [1, 0], [1, 1]),
        "l1": L1CoefficientsObjective(),
        "nonzero": MaxNonzeroCoefficientsObjective(),
    }
    designer = FIRDesigner(
        2,
        objectives[objective_kind],
        [
            NyquistConstraint(2),
            LinearConstraint([0], [1], [0]),
            L1CoefficientsConstraint(2),
            MaxNonzeroCoefficientsConstraint(2),
        ],
        gain=2,
        fractional_bits=fractional_bits,
        bounds=Bound(lower=-1, upper=1),
    )
    assert pyo.check_optimal_termination(designer.solve())
    np.testing.assert_allclose(designer.get_impulse_response(), [0.5, 1, 0.5])
    expected_objective = {"response": 0, "l1": 2, "nonzero": 2}
    assert designer.objective_value == pytest.approx(expected_objective[objective_kind])


@pytest.mark.parametrize("filter_order", [0, 1, 2, 3, 4, 5])
@pytest.mark.parametrize("symmetry", ["even", "odd"])
def test_filter_length_and_symmetry(
    filter_order: int, symmetry: Literal["even", "odd"]
) -> None:
    frequencies = np.linspace(0, 1, 17)
    designer = FIRDesigner(
        filter_order,
        LinearObjective(frequencies, np.zeros(17), np.ones(17)),
        symmetry=symmetry,
    )
    assert pyo.check_optimal_termination(designer.solve())
    taps = designer.get_impulse_response()
    assert len(taps) == filter_order + 1
    np.testing.assert_allclose(taps, taps[::-1] if symmetry == "even" else -taps[::-1])


@pytest.mark.parametrize("filter_order", [2, 3, 4, 5])
@pytest.mark.parametrize("fractional_bits", [None, 2])
@pytest.mark.parametrize("period", [1, 2])
@pytest.mark.parametrize("constrain_response", [False, True])
def test_antisymmetric_response(
    filter_order: int,
    fractional_bits: int | None,
    period: int,
    constrain_response: bool,
) -> None:
    right = np.arange(1, filter_order // 2 + 2) / 4
    if filter_order % 2:
        expected = np.concatenate((-right[::-1], right))
    else:
        right[0] = 0
        expected = np.concatenate((-right[:0:-1], right))
    frequencies = np.linspace(0, 1, 17)
    omega = frequencies * np.pi * period
    # Derive the target from an explicit DTFT, independently of the model basis.
    dtft = np.exp(-1j * np.outer(omega, np.arange(len(expected)))) @ expected
    gain = 2
    cascade = [0.25, 0.5, 0.25]
    cascade_dtft = np.exp(-1j * np.outer(frequencies * np.pi, np.arange(3))) @ cascade
    desired = -np.imag(dtft * np.exp(1j * omega * filter_order / 2))
    desired *= np.abs(cascade_dtft) / gain
    constraint = LinearConstraint(frequencies, desired, np.full(17, 1e-8))
    objective = (
        L1CoefficientsObjective()
        if constrain_response
        else LinearObjective(frequencies, desired, np.ones(17))
    )
    designer = FIRDesigner(
        filter_order,
        objective,
        constraint if constrain_response else None,
        symmetry="odd",
        fractional_bits=fractional_bits,
        gain=gain,
        cascade_filter=cascade,
        period=period,
    )
    assert pyo.check_optimal_termination(designer.solve())
    np.testing.assert_allclose(designer.get_impulse_response(), expected, atol=1e-6)
    if fractional_bits is not None:
        np.testing.assert_allclose(
            designer.get_impulse_response(apytypes=True).to_numpy(), expected
        )
    else:
        with pytest.raises(ValueError, match="requires fixed-point"):
            designer.get_impulse_response(apytypes=True)


def test_partial_fixed_point_start(monkeypatch: pytest.MonkeyPatch) -> None:

    calls = []
    original = highspy.Highs.setSolution

    def record(
        self: highspy.Highs, count: int, indices: np.ndarray, values: np.ndarray
    ) -> highspy.HighsStatus:
        calls.append(values.copy())
        return original(self, count, indices, values)

    monkeypatch.setattr(highspy.Highs, "setSolution", record)
    designer = FIRDesigner(
        2,
        LinearObjective([0], [1], [1]),
        fractional_bits=2,
        bounds=Bound(lower=-0.5, upper=0.5),
    )
    pyo.assert_optimal_termination(designer.solve("highs"))
    # The previous error value must not be sent. Average the outer pair,
    # round to grid units and clip the center to its bound.
    pyo.assert_optimal_termination(
        designer.solve("highs", initial_coefficients=[0.1, 1, 0.3])
    )
    np.testing.assert_array_equal(calls, [[2, 1]])
    assert designer.objective_value == pytest.approx(0)


@pytest.mark.parametrize("invalid", [[0, 0], [np.nan], [1j]])
def test_invalid_initial_coefficients(invalid: list) -> None:
    designer = FIRDesigner(0, LinearObjective([0], [1], [1]))
    with pytest.raises(ValueError, match="initial_coefficients"):
        designer.solve(initial_coefficients=invalid)


@pytest.mark.parametrize(
    "options",
    [{"coefficient_domain": "complex"}, {"phase": "minimum", "symmetry": "none"}],
)
def test_negative_order_rejected_before_model_build(options: dict) -> None:
    with pytest.raises(ValueError, match="filter_order must be a nonnegative integer"):
        FIRDesigner(-1, L1CoefficientsObjective(), **options)


def test_swapped_objective_and_constraint() -> None:
    objective = LinearObjective([0], [1], [1])
    limit = L1CoefficientsConstraint(1)
    with pytest.raises(TypeError, match="objective must be an Objective"):
        FIRDesigner(4, limit)
    with pytest.raises(
        TypeError, match="constraints must contain Constraint instances"
    ):
        FIRDesigner(4, objective, [limit, objective])


def test_complex_design_rejects_adaptive_gain_and_hardware_cost() -> None:
    with pytest.raises(ValueError, match="requires fixed gain"):
        FIRDesigner(
            4,
            L1CoefficientsObjective(),
            coefficient_domain="complex",
            unity_gain=False,
            fractional_bits=4,
        )
    designer = FIRDesigner(4, L1CoefficientsObjective(), coefficient_domain="complex")
    with pytest.raises(
        ValueError, match="Hardware costs are not defined for complex taps"
    ):
        designer.hardware_cost_breakdown()


def test_designer_rejects_unknown_scope_or_invalid_grid() -> None:
    designer = FIRDesigner(4, L1CoefficientsObjective())
    with pytest.raises(ValueError, match="frequencies must be nonempty"):
        designer.group_delay([])
    with pytest.raises(ValueError, match="finite 1D array"):
        designer.frequency_response([0, 0.5, 1.1])
    for evaluate in (
        designer.group_delay,
        designer.frequency_response,
        designer.response_error,
    ):
        with pytest.raises(ValueError, match="scope must be"):
            evaluate([0.5], scope="cascade")
    with pytest.raises(IndexError, match="tap index out of range"):
        designer.coefficient_components(5)


def test_nyquist_constraint_cannot_set_missing_output_center() -> None:
    with pytest.raises(ValueError, match="Total Nyquist center is structurally zero"):
        FIRDesigner(
            1,
            L1CoefficientsObjective(),
            total_constraints=NyquistConstraint(2),
            period=2,
        )


@pytest.mark.parametrize(
    ("options", "error", "message"),
    [
        ({"phase": "linear"}, ValueError, "phase must be"),
        ({"symmetry": True}, ValueError, "symmetry must be"),
        ({"unity_gain": 2}, TypeError, "unity_gain must be a bool"),
    ],
)
def test_designer_distinguishes_flags_from_mode_and_gain(
    options: dict, error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        FIRDesigner(4, L1CoefficientsObjective(), **options)


def test_total_nyquist_rejects_complex_cascade() -> None:
    with pytest.raises(
        ValueError, match="Total tap constraints require a finite real cascade"
    ):
        FIRDesigner(
            2,
            L1CoefficientsObjective(),
            total_constraints=NyquistConstraint(2),
            cascade_filter=[0.25j, 1, 0.25j],
        )


def test_frequency_response_rejects_missing_known_cascade_taps() -> None:
    designer = FIRDesigner(
        0, L1CoefficientsObjective(), cascade_filter=[], bounds=Bound(lower=1, upper=1)
    )
    with pytest.raises(
        ValueError, match="cascade_filter must be a nonempty finite 1D array"
    ):
        designer.frequency_response([0, 0.5])


def test_nonzero_count_rejects_norm_instead_of_count_mode() -> None:
    with pytest.raises(ValueError, match="count_mode must be"):
        MaxNonzeroCoefficientsObjective(count_mode="l1")
