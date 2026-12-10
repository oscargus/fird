from unittest.mock import Mock

import numpy as np
import pyomo.environ as pyo
import pytest

from fird.bound import Bound
from fird.constraint import (
    FunctionLinearConstraint,
    LinearConstraint,
    NyquistConstraint,
    NyquistRippleConstraint,
    PiecewiseLinearConstraint,
)
from fird.designer import FIRDesigner
from fird.objective import LinearObjective


@pytest.mark.parametrize(
    ("frequencies", "desired", "deviations"),
    [
        ([], [], []),
        ([[0, 1]], [[0, 1]], [[0, 0]]),
        ([0, 1], [1], [0, 0]),
        ([0, 1], [1, 0], [[0, 0]]),
    ],
)
def test_linear_rejects_invalid_sample_shapes(
    frequencies: list, desired: list, deviations: list
) -> None:
    with pytest.raises(ValueError, match=r"nonempty 1D|same shape"):
        LinearConstraint(frequencies, desired, deviations)


def test_piecewiselinear_rejects_empty_bands() -> None:
    with pytest.raises(ValueError, match="nonempty"):
        PiecewiseLinearConstraint([], [], [])


def test_unsigned_stopband_uses_signed_solver_bounds() -> None:
    constraint = LinearConstraint(
        [0], np.array([0], dtype=np.uint8), np.array([1], dtype=np.uint8)
    )
    model = pyo.ConcreteModel()
    model.constraints = pyo.ConstraintList()
    model.taps = pyo.Var([0])
    constraint.add_to_problem(model, model.taps, odd_order=False)
    row = model.constraints[1]
    assert (pyo.value(row.lower), pyo.value(row.upper)) == (-1, 1)


def test_linear_constraint_owns_sample_arrays() -> None:
    grid = np.array([0.25, 0.75])
    targets = np.array([-1.0, 1.0])
    deviations = np.array([0.25, 0.5])
    constraint = LinearConstraint(grid, targets, deviations)
    grid[:] = targets[:] = deviations[:] = 0
    axes = Mock()
    constraint.plot(axes, frequency_scale=1, zero_phase=True)
    target, lower, upper = axes.plot.call_args_list
    np.testing.assert_array_equal(target.args[0], [0.25, 0.75])
    np.testing.assert_array_equal(target.args[1], [-1, 1])
    np.testing.assert_array_equal(lower.args[1], [-1.25, 0.5])
    np.testing.assert_array_equal(upper.args[1], [-0.75, 1.5])


def test_linear_constraint_band_order() -> None:
    target = Mock(return_value=(1, 0.1))
    with pytest.raises(ValueError, match="ordered"):
        FunctionLinearConstraint([0.8, 0.2], target)
    target.assert_not_called()
    with pytest.raises(ValueError, match="ordered"):
        PiecewiseLinearConstraint([0.8, 0.2], [1, 1], [0.1])
    bounds = [0, 0.5, 0.5, 1]
    mask = PiecewiseLinearConstraint(bounds, [1, 1, 0, 0], [0, 0.1], points=2)
    np.testing.assert_array_equal(mask._frequencies, bounds)
    np.testing.assert_array_equal(mask._desired_value_points, [1, 1, 0, 0])
    np.testing.assert_array_equal(
        FunctionLinearConstraint(bounds, target, points=2)._frequencies, bounds
    )


def test_callable_signed_amplitude_does_not_discard_imaginary_part() -> None:
    with pytest.raises(ValueError, match="desired_values must be real"):
        FunctionLinearConstraint([0, 1], lambda _: np.complex128(1j), points=2)


def test_piecewiselinear_errors() -> None:
    with pytest.raises(ValueError, match="bounds must be of even length"):
        PiecewiseLinearConstraint([0, 0.2, 0.5], [1, 1, 0, 0], [0.01, 0.001])
    with pytest.raises(ValueError, match="Length of bounds"):
        PiecewiseLinearConstraint([0, 0.2, 0.5, 1], [1, 1, 0], [0.01, 0.001])
    with pytest.raises(ValueError, match="Length of deviations"):
        PiecewiseLinearConstraint([0, 0.2, 0.5, 1], [1, 1, 0, 0], [0.01, 0.001, 0.01])
    with pytest.raises(ValueError, match="Length of points"):
        PiecewiseLinearConstraint(
            [0, 0.2, 0.5, 1], [1, 1, 0, 0], [0.01, 0.001], [100, 200, 200]
        )


def test_piecewiselinearconstraint_default_points() -> None:
    c = PiecewiseLinearConstraint([0, 0.2, 0.5, 1], [1, 1, 0, 0], [0.01, 0.001])
    assert len(c._frequencies) == 200
    assert len(c._desired_value_points) == 200
    assert len(c._deviation_points) == 200


def test_piecewiselinearconstraint() -> None:
    c = PiecewiseLinearConstraint(
        [0, 0.2, 0.5, 1], [1, 1, 0, 0], [0.01, 0.001], [300, 400]
    )
    assert len(c._frequencies) == 700
    assert len(c._desired_value_points) == 700
    assert len(c._deviation_points) == 700


def test_piecewiselinearconstraint_to_objective() -> None:
    o = PiecewiseLinearConstraint(
        [0, 0.2, 0.5, 1], [1, 1, 0, 0], [0.01, 0.001], [300, 400]
    ).to_objective()
    assert isinstance(o, LinearObjective)
    assert len(o._frequencies) == 700
    assert len(o._desired_value_points) == 700
    assert len(o._weight_points) == 700


def test_functionlinearconstraint_default_points() -> None:
    c = FunctionLinearConstraint([0, 0.3], lambda f: (np.cos(f), 0.01))
    assert len(c._frequencies) == 100
    assert len(c._desired_value_points) == 100
    assert len(c._deviation_points) == 100


def test_functionlinearconstraint() -> None:
    c = FunctionLinearConstraint([0, 0.3], lambda f: (np.cos(f), 0.01), 400)
    assert len(c._frequencies) == 400
    assert len(c._desired_value_points) == 400
    assert len(c._deviation_points) == 400


def test_functionlinearconstraint_to_objective() -> None:
    o = FunctionLinearConstraint(
        [0, 0.3], lambda f: (np.cos(f), 0.01), 400
    ).to_objective()
    assert isinstance(o, LinearObjective)
    assert len(o._frequencies) == 400
    assert len(o._desired_value_points) == 400
    assert len(o._weight_points) == 400


def test_functionlinear_errors() -> None:
    with pytest.raises(ValueError, match="bounds must be of even length"):
        FunctionLinearConstraint([0, 0.3, 0.5], lambda f: (np.cos(f), 0.01))
    with pytest.raises(ValueError, match="Length of points"):
        FunctionLinearConstraint([0, 0.3], lambda f: (np.cos(f), 0.01), [100, 100])


def test_conversion_prioritizes_tight_band() -> None:
    constraint = LinearConstraint([0, 1], [0, 1], [0.1, 1])
    objective = constraint.to_objective()
    # A single tap has the same response at both frequencies. The tighter
    # first band must dominate the compromise between the two desired values.
    designer = FIRDesigner(0, objective)
    assert pyo.check_optimal_termination(designer.solve())
    np.testing.assert_allclose(designer.get_impulse_response(), [1 / 11])
    np.testing.assert_allclose(objective.to_constraint(1)._deviation_points, [0.1, 1])


@pytest.mark.parametrize("deviation", [0, -0.1, np.nan, np.inf])
def test_conversion_rejects_nonpositive_or_nonfinite_deviations(
    deviation: float,
) -> None:
    constraint = LinearConstraint([0, 1], [0, 1], [deviation, 1])
    with pytest.raises(ValueError, match="finite, positive deviations"):
        constraint.to_objective()


@pytest.mark.parametrize("fractional_bits", [None, 0, 2])
def test_coefficient_bounds_can_be_reused(fractional_bits: int | None) -> None:
    bound = Bound(upper=np.float64(1), lower=-1)
    for order in (2, 4):
        designer = FIRDesigner(
            order,
            LinearObjective([0, 0.5, 1], [1, 0.5, 0], [1, 1, 1]),
            fractional_bits=fractional_bits,
            bounds=bound,
        )
        assert pyo.check_optimal_termination(designer.solve())
        taps = designer.get_impulse_response()
        assert len(taps) == order + 1
        assert np.all(taps >= -1)
        assert np.all(taps <= 1)


def test_linear_constraint_plot_envelopes() -> None:
    axes = Mock()
    LinearConstraint([0, 1], [1, 2], [0.1, 0.2]).plot(axes, zero_phase=True)
    envelopes = [call.args[1] for call in axes.plot.call_args_list[1:]]
    np.testing.assert_allclose(np.minimum(*envelopes), [0.9, 1.8])
    np.testing.assert_allclose(np.maximum(*envelopes), [1.1, 2.2])


@pytest.mark.parametrize("points", [0, 1, [2, 0], [1, 2], [2, 2.5]])
def test_band_counts_rejected_before_sampling(points: int | list[int | float]) -> None:
    bounds = [0, 0.3, 0.5, 1]
    target = Mock()
    with pytest.raises(ValueError, match="points"):
        FunctionLinearConstraint(bounds, target, points=points)
    target.assert_not_called()
    with pytest.raises(ValueError, match="points"):
        PiecewiseLinearConstraint(bounds, [1, 1, 0, 0], [0, 0], points=points)


@pytest.mark.parametrize("plot_db", [False, True])
def test_magnitude_envelopes_include_zero(plot_db: bool) -> None:
    axes = Mock()
    constraint = LinearConstraint([0, 0.5, 1], [0.05, -0.5, 0.5], [0.1, 0.1, 0])
    constraint.plot(axes, desired_line=None, plot_db=plot_db)
    lower = np.array([0, 0.4, 0.5])
    upper = np.array([0.15, 0.6, 0.5])
    if plot_db:
        with np.errstate(divide="ignore"):
            lower, upper = 20 * np.log10(lower), 20 * np.log10(upper)
    np.testing.assert_allclose(axes.plot.call_args_list[0].args[1], lower)
    np.testing.assert_allclose(axes.plot.call_args_list[1].args[1], upper)


def test_function_plot_uses_stored_samples_per_band() -> None:
    target = Mock(side_effect=[1, 2, 3, 4, 5])
    constraint = FunctionLinearConstraint([0, 0.2, 0.6, 1], target, points=[2, 3])
    axes = Mock()
    constraint.plot(axes, frequency_scale=1, deviation_line=None)
    assert target.call_count == 5
    first, second = axes.plot.call_args_list
    np.testing.assert_allclose(first.args[0], [0, 0.2])
    np.testing.assert_allclose(first.args[1], [1, 2])
    np.testing.assert_allclose(second.args[0], [0.6, 0.8, 1])
    np.testing.assert_allclose(second.args[1], [3, 4, 5])


@pytest.mark.parametrize("m", [0, -1, 1.5])
def test_nyquist_invalid_factor(m: int | float) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        NyquistConstraint(m)


@pytest.mark.parametrize(("order", "even_symmetry"), [(3, True), (2, False)])
def test_nyquist_requires_integer_center(order: int, even_symmetry: bool) -> None:
    with pytest.raises(ValueError, match="even filter order and even symmetry"):
        FIRDesigner(
            order,
            LinearObjective([0], [1], [1]),
            NyquistConstraint(2),
            even_symmetry=even_symmetry,
        )


def test_sampled_nyquist_physical_taps_on_symbol_clock() -> None:
    model = pyo.ConcreteModel()
    model.constraints = pyo.ConstraintList()
    model.taps = pyo.Var(range(3))
    native = np.array([3, -1, 2])
    for tap, value in zip(model.taps.values(), native, strict=True):
        tap.value = value
    grid = np.array([0, 0.21, 0.9])
    cascade = np.array([0.25, 0.5, 0.25])
    NyquistRippleConstraint(3, grid, 0.01).add_to_problem(
        model,
        model.taps,
        odd_order=False,
        fractional_bits=2,
        gain=2,
        period=2,
        cascade_filter=cascade,
    )
    expanded = np.zeros(9)
    expanded[::2] = np.r_[native[:0:-1], native] / 4
    pulse = np.convolve(expanded, cascade)
    lags = np.arange(len(pulse)) - len(pulse) // 2
    decision = lags % 3 == 0
    expected = (
        np.exp(-1j * np.pi * np.outer(grid, lags[decision] / 3)) @ pulse[decision]
    )
    for i, value in enumerate(expected):
        upper, lower = model.constraints[2 * i + 1], model.constraints[2 * i + 2]
        assert pyo.value(upper.body) == pytest.approx(value.real * 4)
        assert pyo.value(lower.body) == pytest.approx(value.real * 4)
        assert pyo.value(upper.upper) == pytest.approx(1.01 * 8 / 3)
        assert pyo.value(lower.lower) == pytest.approx(0.99 * 8 / 3)


@pytest.mark.parametrize(
    ("m", "grid", "limit"), [(0, [0], 0), (1, [], 0), (2, [1.01], 0), (2, [0], -1)]
)
def test_nyquist_ripple_rejects_invalid_specs(
    m: int, grid: list[float], limit: float
) -> None:
    with pytest.raises(
        ValueError, match=r"positive integer|nonempty 1D grid|finite and nonnegative"
    ):
        NyquistRippleConstraint(m, grid, limit)
