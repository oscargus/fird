"""Adaptive gain preserves normalized specifications and physical hardware."""

from typing import Literal

import numpy as np
import pyomo.environ as pyo
import pytest
from pyomo.opt import TerminationCondition

from fird.bound import Bound, BoundSolver
from fird.constraint import (
    L1CoefficientsConstraint,
    LinearConstraint,
    NyquistConstraint,
    PiecewiseQuadraticConstraint,
    SPTTermConstraint,
)
from fird.designer import FIRDesigner
from fird.objective import (
    ComplexityObjective,
    FilterOrderObjective,
    L1CoefficientsObjective,
    LinearObjective,
    MaxNonzeroCoefficientsObjective,
    MinimaxObjective,
    Objective,
    PiecewiseQuadraticObjective,
    SharingObjective,
    SPTTermObjective,
)
from fird.sharing import CSD
from fird.util import coefficient_value_statistics


@pytest.mark.parametrize("unity_gain", [True, False])
@pytest.mark.parametrize(
    ("objective", "fixed_cost", "adaptive_cost"),
    [
        (SPTTermObjective(), 2, 1),
        (ComplexityObjective(), 1, 0),
        (ComplexityObjective(sharing=CSD), 1, 0),
        (SharingObjective(config=CSD), 1, 0),
        (2 * SPTTermObjective(), 4, 2),
        (MinimaxObjective([SPTTermObjective(), SPTTermObjective()]), 2, 1),
    ],
)
def test_gain_adapts_to_reduce_actual_hardware(
    unity_gain: bool, objective: Objective, fixed_cost: int, adaptive_cost: int
) -> None:
    # Unity gain forces coefficient 3 = 4-1. Adaptation permits 2 or 4,
    # which each cost one SPT term and no multiplier adders.
    designer = FIRDesigner(
        0,
        objective,
        LinearConstraint([0], [1], [0]),
        bounds=Bound(lower=0, upper=5),
        fractional_bits=0,
        gain=3,
        unity_gain=unity_gain,
    )
    assert pyo.check_optimal_termination(designer.solve())
    assert designer.objective_value == pytest.approx(
        fixed_cost if unity_gain else adaptive_cost
    )
    tap = designer.get_impulse_response()[0]
    assert tap == pytest.approx(designer.gain)
    assert 2 - 1e-8 <= designer.gain <= 4 + 1e-8
    assert tap == pytest.approx(3) if unity_gain else round(tap) in (2, 4)
    np.testing.assert_allclose(
        designer.get_impulse_response(apytypes=True).to_numpy(), [tap]
    )
    assert all(
        row.body.polynomial_degree() in (0, 1)
        for row in designer._problem.component_data_objects(pyo.Constraint)
    )


@pytest.mark.parametrize("adapted_gain", [2, 4])
@pytest.mark.parametrize("stopband_ratio", [0.25, 0.375])
def test_stopband_deviation_is_relative(
    adapted_gain: float, stopband_ratio: float
) -> None:
    # Fixed taps have H(0)=g and H(1)=ratio*g. Check both ends of the
    # adaptation range; scaling only desired values mishandles the stopband.
    coefficients = np.array(
        [
            adapted_gain * (1 + stopband_ratio) / 2,
            adapted_gain * (1 - stopband_ratio) / 4,
        ]
    )
    designer = FIRDesigner(
        2,
        MaxNonzeroCoefficientsObjective(),
        LinearConstraint([0, 1], [1, 0], [0, 0.3]),
        bounds=Bound(lower=coefficients, upper=coefficients),
        fractional_bits=5,
        gain=3,
        unity_gain=False,
    )
    result = pyo.SolverFactory("highs").solve(designer._problem, load_solutions=False)
    if stopband_ratio < 0.3:
        assert pyo.check_optimal_termination(result)
        designer._problem.solutions.load_from(result)
        assert designer.gain == pytest.approx(adapted_gain)
    else:
        assert result.solver.termination_condition == TerminationCondition.infeasible


@pytest.mark.parametrize("symmetry", ["even", "odd"])
@pytest.mark.parametrize("period", [1, 3])
def test_cascade_period_and_symmetry(
    symmetry: Literal["even", "odd"], period: int
) -> None:
    # Order-one amplitude is 2*c*cos(pi*period*f/2) or 2*c*sin(...).
    frequency = 0 if symmetry == "even" else 1 / period
    designer = FIRDesigner(
        1,
        SPTTermObjective(),
        LinearConstraint([frequency], [1], [0]),
        bounds=Bound(lower=0.5, upper=0.5),
        fractional_bits=1,
        cascade_filter=[0, 2],
        period=period,
        symmetry=symmetry,
        gain=3,
        unity_gain=False,
    )
    assert pyo.check_optimal_termination(designer.solve())
    assert designer.gain == pytest.approx(2)
    assert designer.objective_value == pytest.approx(1)


def test_nyquist_center_tracks_gain_exactly() -> None:
    designer = FIRDesigner(
        4,
        FilterOrderObjective(),
        [NyquistConstraint(3), LinearConstraint([0], [1], [0])],
        bounds=Bound(lower=[0.375, 0.375, 0], upper=[0.375, 0.375, 0]),
        fractional_bits=3,
        unity_gain=False,
    )
    assert pyo.check_optimal_termination(designer.solve())
    assert designer.gain == pytest.approx(1.125)
    assert designer.get_impulse_response()[2] / designer.gain == pytest.approx(1 / 3)


def test_physical_bounds_l1_and_spt_limits_remain_absolute() -> None:
    designer = FIRDesigner(
        0,
        SPTTermObjective(),
        [
            LinearConstraint([0], [1], [0]),
            L1CoefficientsConstraint(2.5),
            SPTTermConstraint(1),
        ],
        bounds=Bound(lower=1.5, upper=4.5),
        fractional_bits=0,
        gain=3,
        unity_gain=False,
    )
    assert pyo.check_optimal_termination(designer.solve())
    np.testing.assert_allclose(designer.get_impulse_response(), [2])
    assert designer.gain == pytest.approx(2)
    assert designer.objective_value == pytest.approx(1)


@pytest.mark.parametrize("unity_gain", [True, False])
def test_bounds_and_csd_statistics_cover_adaptive_range(unity_gain: bool) -> None:
    specification = LinearConstraint([0], [1], [0])
    solver = BoundSolver(
        0, specification, fractional_bits=0, gain=3, unity_gain=unity_gain
    )
    solver.solve()
    lower, upper = solver.get_bounds()
    np.testing.assert_allclose(lower, [3 if unity_gain else 2])
    np.testing.assert_allclose(upper, [3 if unity_gain else 4])
    stats = coefficient_value_statistics(lower[0], upper[0], 0)
    sparse = coefficient_value_statistics(lower[0], upper[0], 0, max_spt_terms=1)
    assert stats["value_count"] == (1 if unity_gain else 3)
    assert sparse["value_count"] == (0 if unity_gain else 2)
    if not unity_gain:
        designer = FIRDesigner(
            0,
            SPTTermObjective(),
            specification,
            bounds=solver.to_bound(),
            fractional_bits=0,
            gain=3,
            unity_gain=False,
        )
        assert pyo.check_optimal_termination(designer.solve())
        assert designer.objective_value == pytest.approx(1)


@pytest.mark.parametrize("gain_scale", [2 / 3, 1, 4 / 3])
@pytest.mark.parametrize("symmetry", ["even", "odd"])
def test_quadratic_limit_matches_normalized_quadrature(
    gain_scale: float, symmetry: Literal["even", "odd"]
) -> None:
    constraint = PiecewiseQuadraticConstraint([0.1, 0.8], [0.2, 0.9], 0.7, [1, 3])
    designer = FIRDesigner(
        3,
        L1CoefficientsObjective(),
        constraint,
        fractional_bits=3,
        gain=2,
        unity_gain=False,
        symmetry=symmetry,
        cascade_filter=[0, 2],
        period=2,
    )
    designer._problem.GainScale.set_value(gain_scale)
    for i, var in designer._coefficients.items():
        var.set_value(i + 1)
    taps = designer.get_impulse_response()
    nodes, weights = np.polynomial.legendre.leggauss(40)
    frequencies = 0.45 + 0.35 * nodes
    omega = 2 * np.pi * frequencies
    response = np.exp(-1j * np.outer(omega, np.arange(len(taps)))) @ taps
    response *= np.exp(1j * omega * 1.5)
    amplitude = response.real if symmetry == "even" else -response.imag
    amplitude *= 2 / designer.gain
    desired = np.interp(frequencies, [0.1, 0.8], [0.2, 0.9])
    band_weights = np.interp(frequencies, [0.1, 0.8], [1, 3])
    integral = 0.35 * np.dot(weights, band_weights * (amplitude - desired) ** 2)
    row = designer._problem.constraints[1]
    assert row.body.polynomial_degree() == 2
    assert pyo.value(row.body) / gain_scale**2 == pytest.approx(integral - 0.7)


def test_quadratic_constraint_solves_with_relative_error() -> None:
    designer = FIRDesigner(
        0,
        L1CoefficientsObjective(),
        PiecewiseQuadraticConstraint([0, 1], [1], 0.01),
        fractional_bits=2,
        gain=3,
        unity_gain=False,
    )
    assert pyo.check_optimal_termination(designer.solve())
    np.testing.assert_allclose(designer.get_impulse_response(), [2], atol=1e-6)
    assert (2 / designer.gain - 1) ** 2 <= 0.01 + 1e-7


@pytest.mark.parametrize("fractional_bits", [None, -1, 1.5, True])
def test_adaptation_requires_fixed_point(fractional_bits: object) -> None:
    with pytest.raises(
        ValueError, match="requires nonnegative integer fractional_bits"
    ):
        FIRDesigner(
            0, FilterOrderObjective(), fractional_bits=fractional_bits, unity_gain=False
        )


@pytest.mark.parametrize(
    "objective",
    [
        LinearObjective([0], [1], [1]),
        PiecewiseQuadraticObjective([0, 1], [1]),
        SPTTermObjective() + LinearObjective([0], [1], [1]),
        MinimaxObjective(
            [SPTTermObjective(), PiecewiseQuadraticObjective([0, 1], [1])]
        ),
    ],
)
def test_adaptation_rejects_error_objectives(objective: Objective) -> None:
    with pytest.raises(ValueError, match="not response error minimization"):
        FIRDesigner(0, objective, fractional_bits=2, unity_gain=False)


def test_default_gain_is_fixed() -> None:
    designer = FIRDesigner(0, LinearObjective([0], [1], [1]), gain=3)
    assert designer.gain == 3
    assert not hasattr(designer._problem, "GainScale")
    assert pyo.check_optimal_termination(designer.solve())
    np.testing.assert_allclose(designer.get_impulse_response(), [3])
