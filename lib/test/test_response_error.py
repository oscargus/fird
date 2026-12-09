import numpy as np
import pyomo.environ as pyo
import pytest
from matplotlib.figure import Figure

from fird.bound import Bound
from fird.constraint import LinearConstraint
from fird.designer import FIRDesigner
from fird.farrow import FarrowDesigner, FarrowLeastSquaresObjective
from fird.joint import FIRCoefficients, FIRView, JointFIRDesigner
from fird.objective import (
    L2CoefficientsObjective,
    LinearObjective,
    MinimaxObjective,
    PiecewiseLinearObjective,
    PiecewiseLinearPowerLeastSquaresObjective,
)


def test_shared_edge_preserves_both_design_weights() -> None:
    spec = PiecewiseLinearPowerLeastSquaresObjective(
        [0, 0.5, 0.5, 1], [1, 1, 0, 0], [2, 7], points=2
    )
    designer = FIRDesigner(0, spec, symmetry="none", phase="minimum")
    pyo.assert_optimal_termination(designer.solve())
    error = designer.response_error()
    assert abs(error[1]) > 0.1
    np.testing.assert_allclose(
        designer.response_error(weighted=True), error * [2, 2, 7, 7]
    )
    f = [0.25, 0.5, 0.75]
    np.testing.assert_allclose(
        designer.response_error(f, weighted=True),
        designer.response_error(f) * [2, 7, 7],
    )


@pytest.mark.parametrize("ambiguous", [False, True])
def test_minimax_constraint_target_discovery(ambiguous: bool) -> None:
    targets = [LinearObjective([0], [1], [1])]
    if ambiguous:
        targets.append(LinearObjective([0], [0], [1]))
    limit = MinimaxObjective(targets).to_constraint(2)
    designer = FIRDesigner(0, L2CoefficientsObjective(), limit)
    pyo.assert_optimal_termination(designer.solve())
    if ambiguous:
        with pytest.raises(ValueError, match="select spec"):
            designer.response_error()
    else:
        np.testing.assert_allclose(designer.response_error(), [-1], atol=1e-6)
    np.testing.assert_allclose(
        designer.response_error(spec=targets[0]), [-1], atol=1e-6
    )


def test_sampled_signed_errors_and_ambiguity() -> None:
    objective = LinearObjective([0, 0.5, 1], [1, 0, -1], [2, 3, 4])
    designer = FIRDesigner(0, objective, bounds=Bound(lower=-1, upper=-1))
    pyo.assert_optimal_termination(designer.solve())
    np.testing.assert_allclose(designer.response_error(weighted=True), [-4, -3, 0])
    (line,) = designer.plot_response_error(Figure().subplots(), [1, 0], view="real")
    np.testing.assert_allclose(line.get_ydata(), [0, -2])
    assert line.get_linestyle() == "None"
    with pytest.raises(ValueError, match="design samples"):
        designer.response_error([0.25])
    np.testing.assert_allclose(designer.response_error([0.25], target=1), [-2])

    other = LinearObjective([0, 0.5, 1], [0, 0, 0], [1, 1, 1])
    designer = FIRDesigner(0, objective + other, bounds=Bound(lower=0, upper=0))
    pyo.assert_optimal_termination(designer.solve())
    with pytest.raises(ValueError, match="select spec"):
        designer.response_error()
    np.testing.assert_allclose(designer.response_error(spec=other), 0)


def test_piecewise_plot_breaks_and_joint_target_selection() -> None:
    spec = PiecewiseLinearObjective([0, 0.2, 0.6, 1], [1, 1, 0, 0], [1, 4])
    bank = FIRCoefficients(2)
    view = FIRView(bank)
    designer = JointFIRDesigner({"out": view}, view.objective(spec))
    pyo.assert_optimal_termination(designer.solve())
    f = np.array([0.05, 0.18, 0.62, 0.93])
    lines = designer.plot_response_error(
        "out", f * 24000, ax=Figure().subplots(), fs=48000, view="real"
    )
    np.testing.assert_allclose(
        np.concatenate([line.get_xdata() for line in lines]), f * 24000
    )
    actual = designer.frequency_response("out", f, normalized=True)
    expected = (actual * np.exp(1j * np.pi * f)).real - [1, 1, 0, 0]
    assert len(lines) == 2
    np.testing.assert_allclose(
        np.concatenate([line.get_ydata() for line in lines]), expected
    )
    np.testing.assert_allclose(
        designer.response_error("out", f, weighted=True), expected * [1, 1, 4, 4]
    )
    with pytest.raises(ValueError, match="outside"):
        designer.plot_response_error("out", [0.1, 0.3], ax=Figure().subplots())


def test_farrow_errors_and_peak_plot() -> None:
    f, mu = np.array([0, 0.4, 0.8]), np.array([-0.25, 0.25])
    spec = FarrowLeastSquaresObjective(f, mu)
    designer = FarrowDesigner([2], spec)
    pyo.assert_optimal_termination(designer.solve())
    expected = designer.frequency_response(f, mu) - np.exp(
        -1j * np.pi * f[:, None] * (designer.base_delay + mu)
    )
    np.testing.assert_allclose(designer.response_error(), expected)
    (line,) = designer.plot_response_error(Figure().subplots(), over_delays="peak")
    np.testing.assert_allclose(line.get_ydata(), abs(expected).max(axis=1))


def test_objective_precedence_and_constraint_fallback() -> None:
    objective = LinearObjective([0], [1], [1])
    limit = LinearConstraint([1], [0], [2])
    for cost in (objective, L2CoefficientsObjective()):
        designer = FIRDesigner(0, cost, limit, bounds=Bound(lower=1, upper=1))
        pyo.assert_optimal_termination(designer.solve())
        np.testing.assert_allclose(
            designer.response_error(), [0 if cost is objective else 1]
        )
        np.testing.assert_allclose(designer.response_error(spec=limit), [1])
