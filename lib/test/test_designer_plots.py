import numpy as np
import pyomo.environ as pyo
import pytest
from matplotlib.figure import Figure

from fird._plot import ResponseMode
from fird.bound import Bound
from fird.designer import FIRDesigner
from fird.joint import FIRCoefficients, FIRView, JointFIRDesigner
from fird.objective import CompoundObjective, L2CoefficientsObjective


@pytest.fixture(scope="module")
def fir() -> FIRDesigner:
    # Causal taps [1, -1, 1] at samples 0, 2, 4, followed by a known gain.
    designer = FIRDesigner(
        2,
        L2CoefficientsObjective(),
        bounds=Bound(lower=[-1, 1], upper=[-1, 1]),
        period=2,
        cascade_filter=[2],
    )
    pyo.assert_optimal_termination(designer.solve())
    return designer


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("magnitude", [1, 1, 3]),
        ("db", [0, 0, 20 * np.log10(3)]),
        ("power", [1, 1, 9]),
        ("signed", [1, -1, -3]),
    ],
)
def test_fir_frequency_response_modes(
    fir: FIRDesigner, mode: ResponseMode, expected: list[float]
) -> None:
    ax = Figure().subplots()
    # Removing two samples of delay reveals the negative signed amplitudes.
    (line,) = fir.plot_frequency_response(
        ax,
        [0, 1000, 2000],
        fs=8000,
        scope="designed",
        mode=mode,
        reference_delay=2 if mode == "signed" else None,
        label="Designed",
    )
    assert line.axes is ax
    assert line.get_label() == "Designed"
    np.testing.assert_array_equal(line.get_xdata(), [0, 1000, 2000])
    np.testing.assert_allclose(line.get_ydata(), expected, atol=1e-12)


def test_fir_default_grid_includes_cascade(fir: FIRDesigner) -> None:
    (line,) = fir.plot_frequency_response(Figure().subplots())
    grid = np.linspace(0, 1, 1025)
    np.testing.assert_allclose(line.get_xdata(), grid)
    np.testing.assert_allclose(
        line.get_ydata(), 2 * abs(2 * np.cos(2 * np.pi * grid) - 1)
    )


def test_fir_stems_show_only_designed_taps(fir: FIRDesigner) -> None:
    ax = Figure().subplots()
    fir.plot_impulse_response(ax, x_shift=-0.25, markerfmt="rx", label="Designed")
    (stems,) = ax.containers
    assert stems.get_label() == "Designed"
    assert stems.markerline.get_marker() == "x"
    np.testing.assert_allclose(stems.markerline.get_xdata(), [-0.25, 1.75, 3.75])
    np.testing.assert_allclose(stems.markerline.get_ydata(), [1, -1, 1])


def test_joint_plots_use_the_named_view_period_and_gain() -> None:
    bank = FIRCoefficients(1, bounds=Bound(lower=1, upper=1))
    view = FIRView(bank.scaled(3), period=2, gain=2)
    designer = JointFIRDesigner(
        {"base": FIRView(bank), "wide": view}, CompoundObjective([])
    )
    pyo.assert_optimal_termination(designer.solve())

    response_ax, taps_ax = Figure().subplots(2)
    (line,) = designer.plot_frequency_response(
        "wide", [0, 0.25, 0.5], ax=response_ax, normalized=True
    )
    assert line.axes is response_ax
    np.testing.assert_allclose(line.get_ydata(), [3, 1.5 * np.sqrt(2), 0], atol=1e-12)

    designer.plot_impulse_response("wide", ax=taps_ax)
    (stems,) = taps_ax.containers
    np.testing.assert_array_equal(stems.markerline.get_xdata(), [0, 2])
    np.testing.assert_allclose(stems.markerline.get_ydata(), [3, 3])
