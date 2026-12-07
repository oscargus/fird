from typing import Literal

import numpy as np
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
    spec.plot_region(ax, 1)
    x, y = ax.lines[0].get_data()
    np.testing.assert_allclose(abs(x + 1j * y - (2 + 3j)), 2)
    if method == "linear":
        np.testing.assert_allclose(abs(x - 2), np.sqrt(2))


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
