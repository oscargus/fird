from typing import Literal
from unittest.mock import Mock

import matplotlib.pyplot as plt
import numpy as np
import pyomo.environ as pyo
import pytest
from matplotlib.figure import Figure

from fird.constraint import (
    ChromaticDispersionConstraint,
    FunctionLinearConstraint,
    FunctionQuadraticConstraint,
    GroupDelayBoundsConstraint,
    MagnitudeBoundsConstraint,
    PiecewiseFunctionConstraint,
    PiecewiseLinearConstraint,
    PiecewiseLinearMagnitudeBoundsConstraint,
    ResponseErrorConstraint,
    ResponseLeastSquaresConstraint,
    StepResponseConstraint,
)
from fird.farrow import FarrowDesigner, FarrowLeastSquaresObjective
from fird.objective import (
    FunctionLinearObjective,
    MagnitudeMinimaxObjective,
    PiecewiseLinearMagnitudeMinimaxObjective,
    PiecewiseLinearObjective,
    PiecewiseLinearPowerLeastSquaresObjective,
    PowerLeastSquaresObjective,
    ResponseLeastSquaresObjective,
    ResponseMinimaxObjective,
    StepResponseObjective,
)


def test_piecewise_linear_round_trip_keeps_bands_and_limits() -> None:
    limits = PiecewiseLinearConstraint(
        [0, 200, 200, 400, 700, 1000],
        [1, 0.5, -1, -1, 0, 0],
        [0.1, 0.05, 0.01],
        points=[3, 2, 4],
        fs=2000,
    )
    objective = limits.to_objective()
    assert isinstance(objective, PiecewiseLinearObjective)
    restored = objective.to_constraint(0.1)
    assert isinstance(restored, PiecewiseLinearConstraint)
    np.testing.assert_allclose(objective._weights, [1, 2, 10])
    np.testing.assert_allclose(restored._deviation_points, limits._deviation_points)
    grids = [[0, 100, 200], [200, 400], [700, 800, 900, 1000]]
    for spec in (limits, objective, restored):
        assert spec.fs == 2000
        np.testing.assert_array_equal(spec._frequencies, limits._frequencies)
        np.testing.assert_allclose(
            spec.target_response([0.15, 0.2, 0.55]), [0.625, -1, np.nan]
        )
        ax = Figure().subplots()
        if spec is objective:
            objective.plot(ax, zero_phase=True, plot_range=True)
            assert len(ax.patches) == 3
            lines_per_band = 1
        else:
            spec.plot(ax, zero_phase=True)
            lines_per_band = 3
        assert len(ax.lines) == len(grids) * lines_per_band
        for index, line in enumerate(ax.lines):
            np.testing.assert_allclose(line.get_xdata(), grids[index // lines_per_band])
        assert ax.lines[0].get_ydata()[-1] == 0.5
        assert ax.lines[lines_per_band].get_ydata()[0] == -1


@pytest.mark.parametrize(
    "cls",
    [FunctionLinearObjective, FunctionLinearConstraint, PiecewiseFunctionConstraint],
)
def test_callable_conversion_keeps_sampled_bands(cls: type) -> None:
    callback = Mock(side_effect=[(1, 1), (2, 2), (3, 4), (4, 2), (5, 1)])
    spec = cls([0, 200, 600, 1000], callback, [2, 3], fs=2000)
    constraint = (
        spec.to_constraint(1) if isinstance(spec, FunctionLinearObjective) else spec
    )
    objective = constraint.to_objective()
    restored = objective.to_constraint(1)
    assert isinstance(restored, PiecewiseFunctionConstraint)
    np.testing.assert_allclose(
        restored._deviation_points,
        constraint._deviation_points / max(constraint._deviation_points),
    )
    for converted in (constraint, objective, restored):
        ax = Figure().subplots()
        if converted is objective:
            objective.plot(ax, fs=None)
        else:
            converted.plot(ax, fs=None, deviation_line=None)
        first, second = ax.lines
        np.testing.assert_allclose(first.get_xdata(), [0, 0.2])
        np.testing.assert_allclose(second.get_xdata(), [0.6, 0.8, 1])
        np.testing.assert_allclose(first.get_ydata(), [1, 2])
        np.testing.assert_allclose(second.get_ydata(), [3, 4, 5])
    assert callback.call_count == 5


def test_piecewise_magnitude_conversion_clips_each_sample() -> None:
    spec = PiecewiseLinearMagnitudeMinimaxObjective(
        [-500, -100, 200, 500], [0, 1, 1, 1], [1, 2], points=[3, 2], fs=1000
    )
    mask = spec.to_constraint(0.5)
    assert isinstance(mask, PiecewiseLinearMagnitudeBoundsConstraint)
    np.testing.assert_allclose(mask.lower, [0, 0, 0.5, 0.75, 0.75])
    np.testing.assert_allclose(mask.upper, [0.5, 1, 1.5, 1.25, 1.25])
    ax = Figure().subplots()
    mask.plot(ax, plot_db=True)
    left, right, upper_left, upper_right = ax.lines
    for line in (left, upper_left):
        np.testing.assert_allclose(line.get_xdata(), [-500, -300, -100])
    for line in (right, upper_right):
        np.testing.assert_allclose(line.get_xdata(), [200, 500])


def test_group_delay_target_and_bounds_overlay() -> None:
    ax = Figure().subplots()
    bounds = GroupDelayBoundsConstraint([500, 1500], [1, 2], [3, 6], fs=4000)
    bounds.to_objective().plot(ax, fs=None, label="Target")
    bounds.plot(ax, fs=None, label="Bounds")

    target, lower, upper = ax.lines
    for line, expected in zip(
        (target, lower, upper), ([2, 4], [1, 2], [3, 6]), strict=True
    ):
        np.testing.assert_array_equal(line.get_xdata(), [0.25, 0.75])
        np.testing.assert_array_equal(line.get_ydata(), expected)
        assert line.get_linestyle() == "None"
    assert lower.get_color() == upper.get_color()
    assert ax.get_legend_handles_labels()[1] == ["Target", "Bounds"]


@pytest.mark.parametrize(
    ("lower", "upper"), [(None, [1, 3]), ([-1, 0], None), ([-1, 0], [1, 3])]
)
def test_step_plots_mark_only_specified_samples_and_bounds(
    lower: list[int] | None, upper: list[int] | None
) -> None:
    ax = Figure().subplots()
    samples = [1, 5]
    StepResponseObjective(samples, [0, 2]).plot(ax)
    StepResponseConstraint(samples, lower=lower, upper=upper).plot(ax)
    expected = [values for values in ([0, 2], lower, upper) if values is not None]
    for line, values in zip(ax.lines, expected, strict=True):
        np.testing.assert_array_equal(line.get_xdata(), samples)
        np.testing.assert_array_equal(line.get_ydata(), values)
        assert line.get_marker() != "None"
        assert line.get_linestyle() == "None"


@pytest.mark.parametrize(
    ("sampled", "piecewise", "factor"),
    [
        (MagnitudeMinimaxObjective, PiecewiseLinearMagnitudeMinimaxObjective, 20),
        (PowerLeastSquaresObjective, PiecewiseLinearPowerLeastSquaresObjective, 10),
    ],
)
def test_sampled_and_piecewise_targets(
    sampled: type, piecewise: type, factor: int
) -> None:
    ax = Figure().subplots()
    sampled([-1, 0.1], [0, 10]).plot(ax, plot_db=True)
    np.testing.assert_allclose(ax.lines[0].get_ydata(), [-np.inf, factor])
    assert ax.lines[0].get_linestyle() == "None"
    spec = piecewise([0, 0.3, 0.3, 0.6, 0.8, 1], [1, 1, 2, 2, 3, 3], points=[2, 4, 3])
    spec.plot(ax)
    assert len(ax.lines) == 4
    for line, count, value in zip(
        list(ax.lines)[1:], [2, 4, 3], [1, 2, 3], strict=True
    ):
        assert len(line.get_xdata()) == count
        np.testing.assert_allclose(line.get_ydata(), value)


def test_magnitude_masks() -> None:
    ax = Figure().subplots()
    MagnitudeBoundsConstraint([-1, 1], lower=1, upper=10).plot(ax, plot_db=True)
    np.testing.assert_allclose(ax.lines[0].get_ydata(), 0)
    np.testing.assert_allclose(ax.lines[1].get_ydata(), 20)
    PiecewiseLinearMagnitudeBoundsConstraint(
        [0, 0.2, 0.7, 1], upper=[1, 2, 3, 4], points=2
    ).plot(ax)
    np.testing.assert_allclose(ax.lines[-1].get_xdata(), [0.7, 1])
    np.testing.assert_allclose(ax.lines[-1].get_ydata(), [3, 4])


@pytest.mark.parametrize(
    "spec",
    [
        ResponseLeastSquaresObjective([-1, 1], lambda f: 1 + 2j * f),
        ResponseMinimaxObjective([-1, 1], lambda f: 1 + 2j * f),
        ResponseLeastSquaresConstraint([-1, 1], lambda f: 1 + 2j * f, bound=0.1),
    ],
)
def test_complex_target_components(
    spec: ResponseLeastSquaresObjective
    | ResponseMinimaxObjective
    | ResponseLeastSquaresConstraint,
) -> None:
    ax = Figure().subplots()
    target = np.array([1 - 2j, 1 + 2j])
    for component, values in [
        ("real", target.real),
        ("imag", target.imag),
        ("magnitude", abs(target)),
        ("phase", np.angle(target)),
    ]:
        spec.plot(ax, component=component)
        np.testing.assert_allclose(ax.lines[-1].get_xdata(), [-1, 1])
        np.testing.assert_allclose(ax.lines[-1].get_ydata(), values)


@pytest.mark.parametrize("method", ["linear", "quadratic"])
def test_error_region(method: Literal["linear", "quadratic"]) -> None:
    ax = Figure().subplots()
    spec = ResponseErrorConstraint(
        [0, 1], [0, 2 + 3j], [0, 4], weights=[1, 2], method=method, projection_count=4
    )
    spec.plot_region(1, ax=ax)
    x, y = ax.lines[0].get_data()
    np.testing.assert_allclose(abs(x + 1j * y - (2 + 3j)), 2)
    if method == "linear":
        np.testing.assert_allclose(abs(x - 2), np.sqrt(2))


def test_complex_error_magnitude_bounds() -> None:
    ax = Figure().subplots()
    spec = ResponseErrorConstraint(
        [-1, 0, 1], [0, 1j, 3 + 4j], [1, 2, 3], weights=[2, 1, 3]
    )
    spec.plot(ax, component="magnitude_bounds")
    lower, upper = ax.lines
    np.testing.assert_allclose(lower.get_xdata(), [-1, 0, 1])
    np.testing.assert_allclose(lower.get_ydata(), [0, 0, 4])
    np.testing.assert_allclose(upper.get_ydata(), [0.5, 3, 6])


def test_dispersion_and_integrated_constraints() -> None:
    ax = Figure().subplots()
    constraint = ChromaticDispersionConstraint(2, [-0.5, 1], bound=1)
    with pytest.raises(ValueError, match="physical_order"):
        constraint.plot(ax)
    constraint.plot(ax, physical_order=6)
    frequency, phase = ax.lines[0].get_data()
    omega = np.pi * frequency
    np.testing.assert_allclose(phase, 2 * omega**2 - 3 * omega)
    ax.clear()
    FunctionQuadraticConstraint([0, 1], lambda f: -f, bound=4, sample_number=3).plot(
        ax, zero_phase=True
    )
    assert len(ax.lines) == 2
    np.testing.assert_allclose(ax.lines[-1].get_ydata(), [-0.5, -1])


def test_complex_farrow_stems() -> None:
    frequencies = np.array([0, 0.5, 1])
    delays = np.array([0, 1])
    z = np.exp(-1j * np.pi * frequencies[:, None])
    target = (1 + 2j) + (3 - 1j) * z + delays * (2 + 4j) * z
    designer = FarrowDesigner(
        [2, 1],
        FarrowLeastSquaresObjective(frequencies, delays, target),
        coefficient_domain="complex",
        tap_offsets=[0, 1],
    )
    pyo.assert_optimal_termination(designer.solve())
    ax, combined = Figure().subplots(2)
    designer.plot_impulse_response(ax, x_offset=0.1)
    assert len(ax.containers) == 4
    for stems, positions, values in zip(
        ax.containers,
        [[-0.15, 0.85], [-0.05, 0.95], [1.05], [1.15]],
        [[1, 3], [2, -1], [2], [4]],
        strict=True,
    ):
        np.testing.assert_allclose(stems.markerline.get_xdata(), positions)
        np.testing.assert_allclose(stems.markerline.get_ydata(), values, atol=1e-5)

    designer.plot_impulse_response(combined, delay=0.5, x_offset=0.1, x_shift=-0.2)
    real, imag = combined.containers
    np.testing.assert_allclose(real.markerline.get_xdata(), [-0.25, 0.75])
    np.testing.assert_allclose(imag.markerline.get_xdata(), [-0.15, 0.85])
    np.testing.assert_allclose(real.markerline.get_ydata(), [1, 4], atol=1e-5)
    np.testing.assert_allclose(imag.markerline.get_ydata(), [2, 1], atol=1e-5)
    lines = designer.plot_frequency_response(
        Figure().subplots(), frequencies, delays, mode="phase"
    )
    phases = np.unwrap(np.angle(target), axis=0)
    for line, expected in zip(lines, phases.T, strict=True):
        np.testing.assert_allclose(line.get_ydata(), expected, atol=1e-5)

    fig, current = plt.subplots()
    try:
        lines = designer.plot_frequency_response(fs=48000)
        grid = np.linspace(-1, 1, 1025)
        expected = np.abs(designer.frequency_response(grid, delays))
        for line, values in zip(lines, expected.T, strict=True):
            assert line.axes is current
            np.testing.assert_allclose(line.get_xdata(), grid * 24000)
            np.testing.assert_allclose(line.get_ydata(), values)
    finally:
        plt.close(fig)


def test_response_plot_rejects_unknown_component() -> None:
    objective = ResponseLeastSquaresObjective([0, 0.5], [1, -1j])
    with pytest.raises(
        ValueError, match="component must be real, imag, magnitude, or phase"
    ):
        objective.plot(Figure().subplots(), component="complex")
