import numpy as np
import pyomo.environ as pyo
import pytest
from matplotlib.figure import Figure

from fird._plot import _plot_response
from fird.bound import Bound
from fird.constraint import LinearConstraint
from fird.designer import FIRDesigner
from fird.farrow import FarrowDesigner, FarrowLeastSquaresObjective
from fird.joint import FIRCoefficients, FIRView, JointFIRDesigner
from fird.objective import (
    FunctionLinearObjective,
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


def test_converted_error_plot_preserves_bands_with_target_override() -> None:
    spec = PiecewiseLinearObjective([0, 0.2, 0.6, 1], [1, 1, 0, 0], points=3)
    limits = spec.to_constraint(1)
    designer = FIRDesigner(0, L2CoefficientsObjective(), limits)
    pyo.assert_optimal_termination(designer.solve())
    for target in (None, [1, 1, 0, 0]):
        left, right = designer.plot_response_error(
            Figure().subplots(), [0.05, 0.15, 0.65, 0.95], target
        )
        np.testing.assert_allclose(left.get_xdata(), [0.05, 0.15])
        np.testing.assert_allclose(right.get_xdata(), [0.65, 0.95])


def test_callable_weights_use_specification_frequency_units() -> None:
    def target(frequency: float) -> tuple[float, float]:
        return 0.0, 1 + frequency

    spec = FunctionLinearObjective([0, 100], target, points=2, fs=200)
    designer = FIRDesigner(0, spec, bounds=Bound(lower=1, upper=1))
    pyo.assert_optimal_termination(designer.solve())
    np.testing.assert_allclose(designer.response_error([0.25], weighted=True), [26])


def test_farrow_errors_and_peak_plot() -> None:
    f, mu = np.array([0, 0.4, 0.8]), np.array([-0.25, 0.25])
    weights = np.array([[1, 2], [3, 4], [5, 6]])
    spec = FarrowLeastSquaresObjective(f, mu, weights=weights)
    designer = FarrowDesigner([2], spec)
    pyo.assert_optimal_termination(designer.solve())
    expected = designer.frequency_response(f, mu) - np.exp(
        -1j * np.pi * f[:, None] * (designer.base_delay + mu)
    )
    np.testing.assert_allclose(designer.response_error(), expected)
    np.testing.assert_allclose(
        designer.response_error(f[::-1], delays=mu[::-1], weighted=True),
        (expected * weights)[::-1, ::-1],
    )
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


def test_coefficient_only_design_requires_explicit_target_and_grid() -> None:
    cost = L2CoefficientsObjective()
    designer = FIRDesigner(0, cost, bounds=Bound(lower=1, upper=1))
    with pytest.raises(ValueError, match="No response target or weights"):
        designer.response_error([0, 0.5])
    with pytest.raises(
        ValueError, match="Selected specification has no response target"
    ):
        designer.response_error([0, 0.5], spec=cost)
    with pytest.raises(ValueError, match="Supply frequencies"):
        designer.response_error(target=1)
    with pytest.raises(ValueError, match="frequencies must be nonempty"):
        designer.response_error([], target=1)


def test_signed_error_target_must_be_finite_and_real() -> None:
    designer = FIRDesigner(
        0, LinearObjective([0, 1], [1, 0], [1, 1]), bounds=Bound(lower=1, upper=1)
    )
    with pytest.raises(ValueError, match="Target is undefined"):
        designer.response_error(target=[1, np.nan])
    with pytest.raises(ValueError, match="requires a real target"):
        designer.response_error(target=[1, 1j])


def test_objectives_on_different_grids_require_explicit_selection() -> None:
    low = LinearObjective([0, 0.2], [1, 1], [1, 1])
    high = LinearObjective([0.8, 1], [0, 0], [2, 2])
    designer = FIRDesigner(0, low + high, bounds=Bound(lower=1, upper=1))
    with pytest.raises(ValueError, match="No unique target on this grid"):
        designer.response_error([0.2])


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"fs": 0}, "fs must be positive and finite"),
        ({"mode": "amplitude"}, "Unknown frequency response mode"),
        (
            {"mode": "phase", "reference_delay": 1},
            "reference_delay is only used for signed amplitude",
        ),
        (
            {"mode": "signed", "reference_delay": np.nan},
            "signed amplitude requires a finite reference_delay",
        ),
        (
            {"mode": "signed", "reference_delay": 0},
            "response is not real after removing the reference delay",
        ),
    ],
)
def test_frequency_plot_rejects_invalid_units_and_phase_reference(
    options: dict, message: str
) -> None:
    designer = FIRDesigner(2, L2CoefficientsObjective(), bounds=Bound(lower=1, upper=1))
    with pytest.raises(ValueError, match=message):
        designer.plot_frequency_response(Figure().subplots(), [0.25], **options)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"x_offset": -0.1}, "x_offset must be finite and nonnegative"),
        ({"x_shift": np.nan}, "x_shift must be finite"),
    ],
)
def test_impulse_plot_rejects_invalid_offsets(options: dict, message: str) -> None:
    designer = FIRDesigner(0, L2CoefficientsObjective(), bounds=Bound(lower=1, upper=1))
    with pytest.raises(ValueError, match=message):
        designer.plot_impulse_response(Figure().subplots(), **options)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"over_delays": "mean"}, "over_delays must be each or peak"),
        ({"view": "phase"}, "view must be"),
        (
            {"view": "real", "over_delays": "peak"},
            "Peak over delays requires absolute error",
        ),
    ],
)
def test_farrow_error_plot_rejects_incompatible_views(
    options: dict, message: str
) -> None:
    designer = FarrowDesigner([1], FarrowLeastSquaresObjective([0], [-0.25, 0.25]))
    pyo.assert_optimal_termination(designer.solve())
    with pytest.raises(ValueError, match=message):
        designer.plot_response_error(Figure().subplots(), **options)


def test_signed_error_cannot_be_applied_to_complex_taps() -> None:
    designer = FIRDesigner(0, L2CoefficientsObjective(), coefficient_domain="complex")
    pyo.assert_optimal_termination(designer.solve())
    with pytest.raises(
        ValueError,
        match="Signed amplitude requires real symmetric or antisymmetric taps",
    ):
        designer.response_error([0], spec=LinearObjective([0], [1], [1]))


def test_response_plot_rejects_empty_frequency_axis() -> None:
    with pytest.raises(
        ValueError, match="frequencies must be a nonempty finite 1D grid"
    ):
        _plot_response(Figure().subplots(), [], np.array([]), "magnitude", None, 1)
