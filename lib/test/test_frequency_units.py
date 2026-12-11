import numpy as np
import pyomo.environ as pyo
import pytest
from matplotlib.figure import Figure

from fird.constraint import LinearConstraint, PiecewiseFunctionConstraint
from fird.designer import FIRDesigner
from fird.farrow import FarrowUniformMinimaxObjective
from fird.joint import FIRCoefficients, FIRView
from fird.multirate import MultirateComponentQuadraticDesigner
from fird.objective import (
    FractionalDelayObjective,
    FunctionLinearObjective,
    FunctionQuadraticObjective,
    GroupDelayMinimaxObjective,
    MagnitudeMinimaxObjective,
    ResponseLeastSquaresObjective,
)


def test_stored_rate_and_plot_override() -> None:
    physical = ResponseLeastSquaresObjective([-9600, 9600], np.sign, fs=48000)
    ax = Figure().subplots()
    for spec in (
        physical,
        physical.to_constraint(1),
        physical.to_constraint(1).to_objective(),
    ):
        assert spec.fs == 48000
        spec.plot(ax, component="real")
        np.testing.assert_allclose(ax.lines[-1].get_xdata(), [-9600, 9600])
        assert ax.get_xlabel() == "Frequency (Hz)"
        spec.plot(ax, fs=None)
        np.testing.assert_allclose(ax.lines[-1].get_xdata(), [-0.4, 0.4])
        assert "Nyquist" in ax.get_xlabel()
        spec.plot(ax, fs=24000)
        np.testing.assert_allclose(ax.lines[-1].get_xdata(), [-4800, 4800])
        assert spec.fs == 48000


def test_callable_receives_physical_units_in_model_and_error_plot() -> None:
    def target(f: np.ndarray) -> np.ndarray:
        return f / 1000

    physical = ResponseLeastSquaresObjective([0, 1000], target, fs=4000)
    normalized = ResponseLeastSquaresObjective([0, 0.5], [0, 1])
    designs = [FIRDesigner(0, spec) for spec in (physical, normalized)]
    for design in designs:
        pyo.assert_optimal_termination(design.solve())
    np.testing.assert_allclose(
        designs[0].get_impulse_response(), designs[1].get_impulse_response()
    )
    grid = np.array([0, 500, 1000])
    design = designs[0]
    np.testing.assert_allclose(
        design.frequency_response(grid, fs=4000), design.frequency_response(grid / 2000)
    )
    expected = design.response_error(grid / 2000)
    np.testing.assert_allclose(design.response_error(grid, target, fs=4000), expected)
    ax = Figure().subplots()
    physical.plot(ax)
    (line,) = design.plot_frequency_response(ax, grid)
    np.testing.assert_allclose(line.get_xdata(), grid)
    (line,) = design.plot_response_error(ax, grid, target)
    np.testing.assert_allclose(line.get_xdata(), grid)
    np.testing.assert_allclose(line.get_ydata(), abs(expected))


def test_band_functions_and_reference_frequencies() -> None:
    def target(f: float) -> float:
        return f / 1000

    grid = np.array([0, 0.25, 0.5])
    for typ in (FunctionLinearObjective, FunctionQuadraticObjective):
        spec = typ([0, 1000], target, 3, fs=4000)
        np.testing.assert_allclose(spec.target_response(grid), [0, 0.5, 1])
        assert spec.to_constraint(1).fs == 4000
    bounds = PiecewiseFunctionConstraint([0, 1000], target, 3, fs=4000)
    ax = Figure().subplots()
    bounds.plot(ax)
    np.testing.assert_allclose(ax.lines[0].get_xdata(), [0, 500, 1000])
    delay = GroupDelayMinimaxObjective([500, 1000], reference_frequency=500, fs=4000)
    assert delay.to_constraint(1).to_objective().reference_frequency == 0.25
    ideal = FractionalDelayObjective([-1000, 1000], 1, fs=4000)
    converted = ideal.to_constraint(0.1).to_objective()
    np.testing.assert_allclose(converted.frequency_range, [-0.5, 0.5])
    np.testing.assert_allclose(
        converted.target_response(grid), np.exp(-1j * np.pi * grid)
    )


def test_magnitude_and_farrow_callables() -> None:
    mask = MagnitudeMinimaxObjective([0, 1000], lambda f: f / 1000, fs=4000)
    np.testing.assert_allclose(mask.target_response([0.25]), [0.5])
    spec = FarrowUniformMinimaxObjective(
        [-1000, 1000],
        frequency_points=3,
        delay_points=2,
        desired_values=lambda f, mu: f / 1000 + mu,
        fs=4000,
    )
    converted = spec.to_constraint(1)
    np.testing.assert_allclose(converted.frequency_bounds, [-1000, 1000])
    converted.frequency_bounds = [0, 500]
    np.testing.assert_allclose(converted.frequencies, [0, 0.125, 0.25])
    np.testing.assert_allclose(converted.target_response([0.25], [0.1]), [[0.6]])
    np.testing.assert_allclose(spec.frequencies, [-0.5, 0, 0.5])


def test_multirate_check_uses_bound_stage_and_output_clocks() -> None:
    stage = FIRView(FIRCoefficients(0))
    limit = stage.constraint(LinearConstraint([4800], [1], [1], fs=24000))
    design = MultirateComponentQuadraticDesigner(
        stages={"slow": stage}, stage_constraints=limit
    )
    root = design.input_signal()
    slow = root.downsample(2).fir(stage)
    design.add_response(root, [4800], [1], fs=48000)
    design.add_response(slow, [0.4], [1])
    design.add_response_bound(slow, [4800], [1], 0.5, fs=24000)
    design.check_fs()
    design.check_fs(input_fs=48000)
    with pytest.raises(ValueError, match="expected 96000"):
        design.check_fs(input_fs=96000)
    # Reusing the same taps at another rate is legal unless the check is requested.
    design.add_response(root.fir(stage), [0.2], [1])
    with pytest.raises(ValueError, match="LinearConstraint: fs=24000, expected 48000"):
        design.check_fs()


@pytest.mark.parametrize("rate", [0, -2, np.inf, np.nan])
def test_invalid_fs(rate: float) -> None:
    with pytest.raises(ValueError, match="fs"):
        ResponseLeastSquaresObjective([0], 1, fs=rate)
    with pytest.raises(ValueError, match="fs"):
        FractionalDelayObjective([0, 0.5], 1).plot(Figure().subplots(), fs=rate)
