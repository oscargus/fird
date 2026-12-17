from typing import Literal
from unittest.mock import Mock

import numpy as np
import pyomo.environ as pyo
import pytest

from fird.bound import Bound
from fird.constraint import (
    LinearConstraint,
    MaxNonzeroCoefficientsConstraint,
)
from fird.designer import FIRDesigner
from fird.objective import PiecewiseQuadraticObjective


def test_quadratic_constant_optimum() -> None:
    # Integral of W*(h-D)^2 on bands of widths 0.2 and 0.3. Weights enter once:
    # h = (0.2*1*1 + 0.3*4*0)/(0.2*1 + 0.3*4) = 1/7.
    objective = PiecewiseQuadraticObjective([0, 0.2, 0.7, 1], [1, 0], [1, 4])
    designer = FIRDesigner(0, objective)
    assert pyo.check_optimal_termination(designer.solve())
    np.testing.assert_allclose(designer.get_impulse_response(), [1 / 7], atol=1e-7)
    assert designer.objective_value == pytest.approx(6 / 35, abs=1e-12)
    assert designer._problem.objective.expr.polynomial_degree() == 2
    assert not hasattr(designer._problem, "delta")


def test_quadratic_linear_target_and_weight() -> None:
    # Integral_0^1 (1+2*f)*(h-f)^2 df: h=7/12, minimum=11/72.
    designer = FIRDesigner(0, PiecewiseQuadraticObjective([0, 1], [0, 1], [1, 3]))
    assert pyo.check_optimal_termination(designer.solve())
    np.testing.assert_allclose(designer.get_impulse_response(), [7 / 12], atol=1e-7)
    assert designer.objective_value == pytest.approx(11 / 72, abs=1e-12)


@pytest.mark.parametrize("filter_order", [4, 5])
@pytest.mark.parametrize("symmetry", ["even", "odd"])
@pytest.mark.parametrize("fractional_bits", [None, 2])
@pytest.mark.parametrize("period", [1, 3])
@pytest.mark.parametrize("linear_values", [False, True])
@pytest.mark.parametrize("linear_weights", [False, True])
def test_quadratic_matches_independent_quadrature(
    filter_order: int,
    symmetry: Literal["even", "odd"],
    fractional_bits: int | None,
    period: int,
    linear_values: bool,
    linear_weights: bool,
) -> None:
    bounds = [0.03, 0.31, 0.6, 0.93]
    desired = [0.4, 0.9, -0.3, 0.2] if linear_values else [0.4, -0.3]
    weights = [0.5, 1.2, 0, 2] if linear_weights else [0.5, 2]
    objective = PiecewiseQuadraticObjective(bounds, desired, weights)
    gain = 3
    designer = FIRDesigner(
        filter_order,
        objective,
        symmetry=symmetry,
        fractional_bits=fractional_bits,
        gain=gain,
        period=period,
    )
    for i, var in designer._coefficients.items():
        if not var.fixed:
            var.set_value((i + 1) if fractional_bits is not None else (i + 1) / 4)
    taps = designer.get_impulse_response()
    nodes, gauss_weights = np.polynomial.legendre.leggauss(80)
    integral = 0.0
    for band in range(2):
        lo, hi = bounds[2 * band : 2 * band + 2]
        frequencies = (lo + hi) / 2 + nodes * (hi - lo) / 2
        omega = period * np.pi * frequencies
        dtft = np.exp(-1j * np.outer(omega, np.arange(len(taps)))) @ taps
        zero_phase = dtft * np.exp(1j * omega * filter_order / 2)
        response = (zero_phase.real if symmetry == "even" else -zero_phase.imag) / gain
        if linear_values:
            target = np.interp(frequencies, [lo, hi], desired[2 * band : 2 * band + 2])
        else:
            target = desired[band]
        if linear_weights:
            band_weights = np.interp(
                frequencies, [lo, hi], weights[2 * band : 2 * band + 2]
            )
        else:
            band_weights = weights[band]
        integral += (
            (hi - lo)
            / 2
            * np.dot(gauss_weights, band_weights * (response - target) ** 2)
        )
    assert designer.objective_value == pytest.approx(integral, rel=2e-11, abs=2e-12)


@pytest.mark.parametrize("width", [1e-10, 1e-5, 0.2])
def test_quadratic_narrow_band(width: float) -> None:
    objective = PiecewiseQuadraticObjective([0.3, 0.3 + width], [0.5, 0.8], [1, 2])
    designer = FIRDesigner(2, objective)
    designer._coefficients[0].set_value(0.25)
    designer._coefficients[1].set_value(-0.125)
    nodes, weights = np.polynomial.legendre.leggauss(24)
    halfwidth = ((0.3 + width) - 0.3) / 2
    frequencies = (0.3 + 0.3 + width) / 2 + halfwidth * nodes
    response = 0.25 - 0.25 * np.cos(np.pi * frequencies)
    target = 0.65 + 0.15 * nodes
    integral = halfwidth * np.dot(
        weights, (1.5 + 0.5 * nodes) * (response - target) ** 2
    )
    assert designer.objective_value == pytest.approx(integral, rel=1e-11)


@pytest.mark.parametrize("tap", [-2, 2j, 1.2 + 1.6j])
def test_quadratic_constant_cascade_gain(tap: complex) -> None:
    designer = FIRDesigner(
        0, PiecewiseQuadraticObjective([0, 1], [1]), gain=3, cascade_filter=[0, tap, 0]
    )
    assert pyo.check_optimal_termination(designer.solve())
    np.testing.assert_allclose(designer.get_impulse_response(), [1.5], atol=1e-6)
    assert designer.objective_value == pytest.approx(0, abs=1e-12)


def test_quadratic_with_linear_constraints() -> None:
    frequencies = np.linspace(0, 0.3, 301)
    constraint = LinearConstraint(frequencies, np.ones(301), np.full(301, 0.01))
    designer = FIRDesigner(24, PiecewiseQuadraticObjective([0.5, 1], [0]), constraint)
    assert pyo.check_optimal_termination(designer.solve())
    taps = designer.get_impulse_response()
    dense = np.linspace(0, 0.3, 3001)
    response = np.exp(-1j * np.outer(dense * np.pi, np.arange(len(taps)))) @ taps
    assert np.max(np.abs(np.abs(response) - 1)) < 0.01001
    assert 0 < designer.objective_value < 1e-4


def test_quadratic_preserves_integer_and_binary_domains() -> None:
    designer = FIRDesigner(
        4,
        PiecewiseQuadraticObjective([0.5, 1], [0]),
        [MaxNonzeroCoefficientsConstraint(2)],
        fractional_bits=3,
        bounds=Bound(lower=-1, upper=1),
    )
    assert all(var.is_integer() for var in designer._coefficients.values())
    assert all(var.is_binary() for var in designer._Linf_coefficients.values())
    assert designer._problem.objective.expr.polynomial_degree() == 2


@pytest.mark.parametrize(
    ("bounds", "desired", "weights"),
    [
        ([], [], None),
        ([0, 0.2, 0.5], [1], None),
        ([0, 0], [1], None),
        ([0.5, 0.2], [1], None),
        ([0, 0.5, 0.4, 1], [1, 0], None),
        ([-0.1, 1], [1], None),
        ([0, 1.1], [1], None),
        ([0, np.inf], [1], None),
        ([0, 1], [], None),
        ([0, 1], [1, 2, 3], None),
        ([0, 1], [np.nan], None),
        ([0, 1], [1], [-1]),
        ([0, 1], [1], [1, 2, 3]),
        ([0, 1], [1], [np.inf]),
    ],
)
def test_quadratic_invalid_specifications(
    bounds: list, desired: list, weights: list | None
) -> None:
    with pytest.raises(ValueError, match=r"bounds|bands|desired_values|weights"):
        PiecewiseQuadraticObjective(bounds, desired, weights)


@pytest.mark.parametrize("tap", [0.5, 0.5j])
def test_quadratic_rejects_nonconstant_cascade(tap: complex) -> None:
    with pytest.raises(NotImplementedError, match="constant cascade magnitude"):
        FIRDesigner(
            4, PiecewiseQuadraticObjective([0, 1], [1]), cascade_filter=[0.5, tap]
        )


def test_quadratic_plot() -> None:
    axes = Mock()
    PiecewiseQuadraticObjective([0, 0.3, 0.5, 1], [1, 0]).plot(
        axes, fs=200, plot_range=True, label="desired"
    )
    np.testing.assert_allclose(axes.plot.call_args_list[0].args[0], [0, 30])
    np.testing.assert_allclose(axes.plot.call_args_list[1].args[1], [0, 0])
    assert axes.plot.call_args.kwargs["label"] == "desired"
    assert axes.axvspan.call_count == 2
