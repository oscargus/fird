from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import pyomo.environ as pyo
import pytest
from matplotlib.figure import Figure

from fird.constraint import (
    ChromaticDispersionConstraint,
    FunctionQuadraticConstraint,
    MagnitudeBoundsConstraint,
    PiecewiseLinearMagnitudeBoundsConstraint,
    ResponseErrorConstraint,
    ResponseLeastSquaresConstraint,
)
from fird.farrow import FarrowDesigner, FarrowLeastSquaresObjective
from fird.objective import (
    MagnitudeMinimaxObjective,
    PiecewiseLinearMagnitudeMinimaxObjective,
    PiecewiseLinearPowerLeastSquaresObjective,
    PowerLeastSquaresObjective,
    ResponseLeastSquaresObjective,
    ResponseMinimaxObjective,
)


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
    spec.plot(ax, frequency_scale=1)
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
    ).plot(ax, frequency_scale=1)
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
        np.testing.assert_allclose(ax.lines[-1].get_xdata(), [-np.pi, np.pi])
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
    spec.plot(ax, component="magnitude_bounds", frequency_scale=1)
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
    omega, phase = ax.lines[0].get_data()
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
