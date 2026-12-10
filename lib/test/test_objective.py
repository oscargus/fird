import pickle
from unittest.mock import Mock

import numpy as np
import pyomo.environ as pyo
import pytest

from fird.designer import FIRDesigner
from fird.objective import (
    FunctionLinearObjective,
    LinearObjective,
    PiecewiseLinearObjective,
    PiecewiseQuadraticObjective,
    RaisedCosineLinearObjective,
    RootRaisedCosineLinearObjective,
)


def test_piecewiselinear_errors() -> None:
    with pytest.raises(ValueError, match="bounds must be of even length"):
        PiecewiseLinearObjective([0, 0.2, 0.5], [1, 1, 0, 0], [1, 10])
    with pytest.raises(ValueError, match="Length of bounds"):
        PiecewiseLinearObjective([0, 0.2, 0.5, 1], [1, 1, 0], [1, 10])
    with pytest.raises(ValueError, match="Length of weights"):
        PiecewiseLinearObjective([0, 0.2, 0.5, 1], [1, 1, 0, 0], [1, 10, 1])
    with pytest.raises(ValueError, match="Length of points"):
        PiecewiseLinearObjective(
            [0, 0.2, 0.5, 1], [1, 1, 0, 0], [0.01, 0.001], [100, 200, 200]
        )


def test_piecewiselinearobjective() -> None:
    c = PiecewiseLinearObjective([0, 0.2, 0.5, 1], [1, 1, 0, 0], [1, 10])
    assert len(c._frequencies) == 200
    assert len(c._desired_value_points) == 200
    assert len(c._weight_points) == 200


def test_piecewiselinearobjective_no_weights() -> None:
    c = PiecewiseLinearObjective([0, 0.2, 0.5, 1], [1, 1, 0, 0])
    assert len(c._frequencies) == 200
    assert len(c._desired_value_points) == 200
    assert len(c._weight_points) == 200


def test_functionlinearobjective() -> None:
    c = FunctionLinearObjective([0, 0.3], lambda f: (np.cos(f), 1))
    assert len(c._frequencies) == 100
    assert len(c._desired_value_points) == 100
    assert len(c._weight_points) == 100


def test_functionlinear_errors() -> None:
    with pytest.raises(ValueError, match="bounds must be of even length"):
        FunctionLinearObjective([0, 0.3, 0.5], lambda f: (np.cos(f), 1))
    with pytest.raises(ValueError, match="Length of points"):
        FunctionLinearObjective([0, 0.3], lambda f: (np.cos(f), 1), [100, 100])


def test_objective_to_constraint_uses_inverse_weights() -> None:
    objective = LinearObjective([0, 1], [1, 0], [1, 10])
    constraint = objective.to_constraint(0.1)
    np.testing.assert_allclose(constraint._deviation_points, [0.1, 0.01])
    np.testing.assert_allclose(constraint.to_objective()._weight_points, [1, 10])


@pytest.mark.parametrize("parameter", ["bounds", "desired_values", "weights"])
def test_quadratic_rejects_complex_parameters(parameter: str) -> None:
    inputs = {
        "bounds": np.array([0, 1]),
        "desired_values": np.array([1]),
        "weights": np.array([1]),
    }
    inputs[parameter] = inputs[parameter] + 2j
    with pytest.raises(ValueError, match=f"{parameter} must be real"):
        PiecewiseQuadraticObjective(**inputs)


@pytest.mark.parametrize("points", [0, 1, [2, 1], [1, 2]])
def test_linear_band_objectives_require_two_samples(points: int | list[int]) -> None:
    bounds = [0, 0.5, 0.5, 1]
    with pytest.raises(ValueError, match="at least two"):
        PiecewiseLinearObjective(bounds, [1, 1, 0, 0], points=points)
    with pytest.raises(ValueError, match="at least two"):
        FunctionLinearObjective(bounds, lambda f: f, points=points)


def test_linear_band_objectives_keep_shared_endpoint() -> None:
    bounds = [0, 0.5, 0.5, 1]
    piecewise = PiecewiseLinearObjective(bounds, [1, 1, 0, 0], points=[2, 2])
    callable_target = FunctionLinearObjective(bounds, lambda f: f, points=2)
    np.testing.assert_array_equal(piecewise._frequencies, bounds)
    np.testing.assert_array_equal(piecewise._desired_value_points, [1, 1, 0, 0])
    np.testing.assert_array_equal(callable_target._frequencies, bounds)


def test_callable_target_validates_queries_and_plot() -> None:
    callback = Mock(return_value=(0.5, 1))
    objective = FunctionLinearObjective([0, 0.25, 0.75, 1], callback, points=2)
    callback.reset_mock()
    np.testing.assert_array_equal(
        objective.target_response([0.125, 0.5]), [0.5, np.nan]
    )
    callback.assert_called_once_with(0.125)
    for invalid in [np.complex128(1 + 2j), np.nan, np.inf, [1]]:
        callback.return_value = (invalid, 1)
        with pytest.raises(ValueError, match="desired_values"):
            objective.target_response([0.125])
        with pytest.raises(ValueError, match="desired_values"):
            objective.plot(Mock())


def test_zero_weight_samples_do_not_add_minimax_rows() -> None:
    frequencies = np.linspace(0, 1, 100)
    weights = np.zeros(100)
    weights[30] = 2
    objective = LinearObjective(frequencies, np.ones(100), weights)
    designer = FIRDesigner(0, objective, cascade_filter=[0.5])
    assert len(designer._problem.constraints) == 2
    pyo.assert_optimal_termination(designer.solve())
    np.testing.assert_allclose(designer.get_impulse_response(), [2])
    np.testing.assert_array_equal(objective.target_response(frequencies), np.ones(100))


def test_all_zero_weights_retain_zero_optimum() -> None:
    designer = FIRDesigner(0, LinearObjective([0, 1], [1, -1], [0, 0]))
    assert len(designer._problem.constraints) == 0
    pyo.assert_optimal_termination(designer.solve())
    assert designer.objective_value == pytest.approx(0)


def test_cosine_targets_just_inside_cutoff() -> None:
    cutoff = 0.75
    grid = np.array([cutoff - 1e-10, np.nextafter(cutoff, 0), cutoff])
    # At this distance sin(x) agrees with x to better than double precision.
    expected_root = np.pi * (cutoff - grid)
    for cls, expected in [
        (RootRaisedCosineLinearObjective, expected_root),
        (RaisedCosineLinearObjective, expected_root**2),
    ]:
        np.testing.assert_allclose(
            cls(0.5, points=3).target_response(grid), expected, rtol=1e-14, atol=0
        )


def test_linear_band_objectives_reject_reversed_band_before_sampling() -> None:
    with pytest.raises(ValueError, match="ordered"):
        PiecewiseLinearObjective([0.8, 0.2], [1, 1])
    target = Mock()
    with pytest.raises(ValueError, match="ordered"):
        FunctionLinearObjective([0.8, 0.2], target)
    target.assert_not_called()


@pytest.mark.parametrize(
    "cls", [RaisedCosineLinearObjective, RootRaisedCosineLinearObjective]
)
def test_cosine_linear_target(
    cls: type[RaisedCosineLinearObjective | RootRaisedCosineLinearObjective],
) -> None:
    with pytest.raises(ValueError, match="rolloff"):
        cls(-0.2, points=5)
    with pytest.raises(ValueError, match="sps"):
        cls(0.5, sps=0, points=5)
    np.testing.assert_array_equal(
        cls(0, points=5)._desired_value_points, [1, 1, 1, 0, 0]
    )
    midpoint = np.sqrt(0.5) if cls is RootRaisedCosineLinearObjective else 0.5
    pulse = cls(0.5, points=5)
    np.testing.assert_allclose(pulse._desired_value_points, [1, 1, midpoint, 0, 0])
    np.testing.assert_array_equal(pulse._weight_points, np.ones(5))
    restored = pickle.loads(pickle.dumps(pulse))
    grid = np.linspace(0, 1, 21)
    np.testing.assert_array_equal(
        restored.target_response(grid), pulse.target_response(grid)
    )


def test_linear_plot_range_marks_only_active_samples() -> None:
    objective = LinearObjective([0, 0.5, 0.5, 1], [1, 1, 0, 0], [1, 1, 1, 0])
    axes = Mock()
    objective.plot(axes, desired_line=None)
    axes.axvline.assert_not_called()
    objective.plot(axes, fs=100, desired_line=None, plot_range=True)
    assert [call.args[0] for call in axes.axvline.call_args_list] == [0, 25]
    axes.plot.assert_not_called()


def test_objective_to_constraint_rejects_zero_weight() -> None:
    objective = LinearObjective([0], [1], [0])
    with pytest.raises(ValueError, match="positive weights"):
        objective.to_constraint(0.1)


@pytest.mark.parametrize(
    ("frequencies", "targets", "weights", "message"),
    [
        ([], [], [], "nonempty"),
        ([[0]], [1], [1], "1D"),
        ([np.inf], [1], [1], "frequencies"),
        ([1j], [1], [1], "frequencies"),
        ([0, 1], [1], [1, 1], "same shape"),
        ([0], [1], [[1]], "same shape"),
        ([0], [np.nan], [1], "desired_values"),
        ([0], [1j], [1], "desired_values"),
        ([0], [1], [1j], "weights"),
        ([0], [1], [-1], "nonnegative"),
        ([0], [1], [np.inf], "finite"),
        ([0], [1], [np.nan], "finite"),
    ],
)
def test_linear_rejects_invalid_samples(
    frequencies: list, targets: list, weights: list, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        LinearObjective(frequencies, targets, weights)


@pytest.mark.parametrize("value", [np.complex128(1 + 2j), (1, np.complex128(1j))])
def test_function_rejects_complex_samples(
    value: complex | tuple[float, complex],
) -> None:
    with pytest.raises(ValueError, match="must be real"):
        FunctionLinearObjective([0, 1], lambda _: value, points=2)


def test_piecewise_plot_omits_zero_weight_band() -> None:
    weights = [1, 0]
    objective = PiecewiseLinearObjective([0, 0.25, 0.5, 1], [1, 1, 0, 0], weights)
    weights[1] = 1  # Plot the sampled specification, not the caller's edited list.
    axes = Mock()
    objective.plot(axes, fs=8, plot_range=True)
    assert [call.args for call in axes.axvspan.call_args_list] == [(0, 1)]
    assert axes.plot.call_count == 2


def test_function_plot_uses_stored_weights_for_activity() -> None:
    callback = Mock(side_effect=[(1, weight) for weight in [0, 0, 1, 1, 0, 1, 0]])
    objective = FunctionLinearObjective(
        [0, 0.25, 0.25, 0.5, 0.5, 1], callback, points=[2, 2, 3]
    )
    axes = Mock()
    objective.plot(axes, fs=8, desired_line=None, plot_range=True)
    assert [call.args for call in axes.axvspan.call_args_list] == [(1, 2)]
    assert [call.args for call in axes.axvline.call_args_list] == [(3,)]
    axes.plot.assert_not_called()


@pytest.mark.parametrize("bound", [-1, np.inf, np.nan])
def test_objective_to_constraint_rejects_invalid_bound(bound: float) -> None:
    with pytest.raises(ValueError, match="nonnegative"):
        LinearObjective([0], [1], [1]).to_constraint(bound)


@pytest.mark.parametrize("kind", ["linear", "piecewise", "function"])
def test_objective_plot_scaling_and_kwargs(kind: str) -> None:
    objectives = {
        "linear": LinearObjective([0, 0.5], [1, 1], [1, 1]),
        "piecewise": PiecewiseLinearObjective([0, 0.5], [1, 1]),
        "function": FunctionLinearObjective([0, 0.5], lambda _: 1),
    }
    axes = Mock()
    objectives[kind].plot(axes, frequency_scale=100, label="desired")
    call = axes.plot.call_args
    assert call.args[0][0] == 0
    assert call.args[0][-1] == 50
    assert call.kwargs["label"] == "desired"
