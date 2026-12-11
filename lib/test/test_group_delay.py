import numpy as np
import pyomo.environ as pyo
import pytest
from scipy.signal import freqz, group_delay

from fird.bound import BoundSolver
from fird.constraint import (
    GroupDelayBoundsConstraint,
    GroupDelayRippleConstraint,
    MagnitudeBoundsConstraint,
    ResponseErrorConstraint,
)
from fird.designer import FIRDesigner
from fird.objective import (
    GroupDelayMinimaxObjective,
    GroupDelayRippleObjective,
    L1CoefficientsObjective,
)


@pytest.mark.parametrize("reference", ["absolute", "fitted", "anchored", "ripple"])
def test_delay_cost_in_samples(reference: str) -> None:
    grid = np.array([0.6, -0.75, 0.1, 0.1])
    profile = np.array([0.3, -0.7, 0.1, 0.2])
    weights = np.array([1.0, 0.5, 2.0, 1.0])
    taps = np.array([1.0, -0.25 + 0.5j, 0.125j])
    b, a = [0.75, 0.125j], [1, -0.5]
    ref = -0.2
    settings = {
        "free_offset": reference == "fitted",
        "reference_frequency": ref if reference == "anchored" else None,
    }
    objective = (
        GroupDelayRippleObjective(grid, profile)
        if reference == "ripple"
        else GroupDelayMinimaxObjective(grid, profile, weights, **settings)
    )
    designer = FIRDesigner(
        2,
        objective,
        coefficient_domain="complex",
        fractional_bits=3,
        gain=2,
        period=3,
        cascade_filter=b,
        cascade_denominator=a,
    )
    for i, tap in enumerate(taps):
        designer.problem.FilterTap[i].fix(8 * tap.real)
        designer.problem.FilterTapImag[i].fix(8 * tap.imag)
    pyo.assert_optimal_termination(designer.solve("scip_direct"))

    def response(f: np.ndarray) -> np.ndarray:
        return freqz(taps, worN=3 * f, fs=2)[1] * freqz(b, a, worN=f, fs=2)[1] / 2

    points = np.append(grid, ref)
    step = 1e-6
    measured = -np.angle(response(points + step) / response(points - step)) / (
        2 * np.pi * step
    )
    np.testing.assert_allclose(designer.group_delay(points), measured, atol=1e-7)
    delta = measured[:-1] - profile
    if reference == "ripple":
        expected = np.ptp(delta)
    elif reference == "fitted":
        # A weighted interval of radius t / w_i about each residual must intersect.
        expected = np.max(
            (delta[:, None] - delta) / (1 / weights[:, None] + 1 / weights)
        )
    else:
        expected = np.max(
            weights * np.abs(delta - (measured[-1] if reference == "anchored" else 0))
        )
    assert designer.objective_value == pytest.approx(expected, abs=1e-6)


def test_compensation_can_design_taps_and_preserve_scope() -> None:
    grid = np.linspace(0, 1, 7)
    objective = GroupDelayMinimaxObjective(grid, 0, min_magnitude=0.8)
    plant = {"cascade_filter": [0.25], "cascade_denominator": [1, -0.75]}
    unity_dc = ResponseErrorConstraint([0], 1, 0, method="linear")
    designer = FIRDesigner(
        1, objective, symmetry="none", designed_constraints=unity_dc, **plant
    )
    assert not designer.is_convex()
    pyo.assert_optimal_termination(designer.solve("scip_direct"))
    np.testing.assert_allclose(designer.get_impulse_response(), [4, -3], atol=2e-5)
    check = np.linspace(0, 1, 301)
    np.testing.assert_allclose(designer.group_delay(check), 0, atol=2e-5)
    expected_stage = -group_delay(([0.25], [1, -0.75]), w=check, fs=2)[1]
    np.testing.assert_allclose(
        designer.group_delay(check, scope="designed"), expected_stage, atol=2e-5
    )
    bound = GroupDelayBoundsConstraint([0], 0, 0, min_magnitude=0.8)
    endpoints = BoundSolver(
        1,
        symmetry="none",
        designed_constraints=unity_dc,
        total_constraints=bound,
        **plant,
    )
    endpoints.solve("scip_direct")
    np.testing.assert_allclose(endpoints.get_bounds(), [[4, -3], [4, -3]], atol=2e-5)


def test_conversions_and_cascade_scope() -> None:
    f = [0, 0.5]
    obj = GroupDelayMinimaxObjective(
        f, [1, 2], [1, 4], reference_frequency=0.1, min_magnitude=0.7
    )
    bounds = obj.to_constraint(0.2)
    np.testing.assert_allclose(bounds.lower, [0.8, 1.95])
    np.testing.assert_allclose(bounds.upper, [1.2, 2.05])
    restored = bounds.to_objective()
    np.testing.assert_allclose(restored.weights, obj.weights)
    assert restored.min_magnitude == 0.7
    assert restored.reference_frequency == 0.1
    ripple = GroupDelayRippleObjective(f, [1, 2]).to_constraint(0.4)
    assert isinstance(ripple, GroupDelayRippleConstraint)
    np.testing.assert_allclose(ripple.to_objective().desired_delay, [1, 2])
    # A two-sample plant delay contributes only in total scope. Set a hard
    # stage mask as well as an independently constructed total delay mask.
    designer = FIRDesigner(
        0,
        L1CoefficientsObjective(),
        cascade_filter=[0, 0, 2],
        designed_constraints=[
            GroupDelayBoundsConstraint(f, 0, 0),
            MagnitudeBoundsConstraint(f, lower=1, upper=1),
        ],
        total_constraints=[
            GroupDelayBoundsConstraint(f, 2, 2),
            MagnitudeBoundsConstraint(f, lower=2, upper=2),
        ],
    )
    pyo.assert_optimal_termination(designer.solve("scip_direct"))
    np.testing.assert_allclose(designer.group_delay(f), 2)


@pytest.mark.parametrize("symmetry", ["even", "odd", "conjugate"])
def test_symmetric_complex_moment_and_compound_cost(symmetry: str) -> None:
    f = np.array([-0.43, 0.27])
    target = np.array([1.2, 1.4])
    criterion = GroupDelayMinimaxObjective(f, target)
    designer = FIRDesigner(
        3,
        2 * criterion + GroupDelayRippleObjective(f),
        coefficient_domain="complex",
        symmetry=symmetry,
        period=2,
    )
    for i, tap in enumerate([1 + 0.2j, -0.5 + 0.5j]):
        designer.problem.FilterTap[i].fix(tap.real)
        designer.problem.FilterTapImag[i].fix(tap.imag)
    pyo.assert_optimal_termination(designer.solve("scip_direct"))
    taps = designer.get_impulse_response()
    step = 1e-6
    phase_change = (
        freqz(taps, worN=2 * (f + step), fs=2)[1]
        / freqz(taps, worN=2 * (f - step), fs=2)[1]
    )
    measured = -np.angle(phase_change) / (2 * np.pi * step)
    np.testing.assert_allclose(designer.group_delay(f), measured, atol=1e-7)
    expected = 2 * np.max(abs(measured - target)) + np.ptp(measured)
    assert designer.objective_value == pytest.approx(expected, abs=1e-6)


def test_floor_rules_out_nulls_and_reference_nulls() -> None:
    for spec in (
        GroupDelayBoundsConstraint([0.1], 0, 10),
        GroupDelayRippleObjective([0.1, 0.3]),
    ):
        designer = (
            FIRDesigner(0, spec)
            if isinstance(spec, GroupDelayRippleObjective)
            else FIRDesigner(0, L1CoefficientsObjective(), spec)
        )
        designer.problem.FilterTap[0].fix(0)
        results = pyo.SolverFactory("scip_direct").solve(
            designer.problem, load_solutions=False
        )
        assert (
            results.solver.termination_condition == pyo.TerminationCondition.infeasible
        )
        with pytest.raises(ValueError, match="undefined"):
            designer.group_delay([0.1])
    with pytest.raises(ValueError, match="undefined"):
        FIRDesigner(
            1,
            GroupDelayMinimaxObjective([0.3], reference_frequency=0),
            cascade_filter=[1, -1],
        )
    plant = FIRDesigner(
        0, L1CoefficientsObjective(), cascade_filter=[1], cascade_denominator=[1, -1]
    )
    plant.problem.FilterTap[0].fix(1)
    with pytest.raises(ValueError, match="plant pole"):
        plant.group_delay([0])
    np.testing.assert_array_equal(plant.group_delay([0], scope="designed"), [0])


@pytest.mark.parametrize(
    "settings",
    [
        {"min_magnitude": 0},
        {"min_magnitude": np.nan},
        {"free_offset": True, "reference_frequency": 0.3},
        {"reference_frequency": 2},
        {"weights": -1},
    ],
)
def test_invalid_delay_settings(settings: dict) -> None:
    with pytest.raises(
        ValueError, match=r"min_magnitude|mutually exclusive|frequencies|weights"
    ):
        GroupDelayMinimaxObjective([0], 1, **settings)


def test_group_delay_requires_nonempty_finite_targets() -> None:
    with pytest.raises(ValueError, match="frequencies must be nonempty"):
        GroupDelayBoundsConstraint([], 3, 4)
    with pytest.raises(ValueError, match="upper must be finite"):
        GroupDelayBoundsConstraint([0.1, 0.3], [2, 2], [3, np.nan])
    with pytest.raises(TypeError, match="free_offset must be a bool"):
        GroupDelayBoundsConstraint([0.1], 2, 3, free_offset=0.25)


def test_delay_floor_must_remain_representable() -> None:
    with pytest.raises(
        ValueError, match="magnitude-floor scaling is not representable"
    ):
        FIRDesigner(2, GroupDelayMinimaxObjective([0.25], 1, min_magnitude=1e-200))
