from itertools import product
from unittest.mock import Mock

import numpy as np
import pyomo.environ as pyo
import pytest
from matplotlib.figure import Figure
from pyomo.opt import SolverResults

from fird import MagnitudeFormulation, Phase
from fird._magnitude import _power_extrema, _spectral_factor
from fird.bound import Bound, BoundSolver
from fird.constraint import (
    MagnitudeBoundsConstraint,
    PiecewiseLinearMagnitudeBoundsConstraint,
    PiecewiseLinearPowerLeastSquaresConstraint,
    PowerLeastSquaresConstraint,
    ResponseErrorConstraint,
)
from fird.designer import FIRDesigner
from fird.magnitude import _MagnitudeFormulation, _Phase
from fird.objective import (
    L1CoefficientsObjective,
    L2CoefficientsObjective,
    MagnitudeMinimaxObjective,
    PiecewiseLinearMagnitudeMinimaxObjective,
    PiecewiseLinearPowerLeastSquaresObjective,
    PowerLeastSquaresObjective,
    ResponseLeastSquaresObjective,
)


def _designer(
    order: int, objective: object, constraints: object = None, **kwargs: object
) -> FIRDesigner:
    return FIRDesigner(
        order, objective, constraints, symmetry="none", phase="minimum", **kwargs
    )


@pytest.mark.parametrize(("lower", "upper"), [(0, 1e200), (1e-200, 1), (0, 1e-200)])
def test_magnitude_bounds_require_representable_power(
    lower: float, upper: float
) -> None:
    with pytest.raises(ValueError, match="squared magnitude bounds"):
        MagnitudeBoundsConstraint([0], lower=lower, upper=upper)


def test_magnitude_objective_conversion_checks_power_limits() -> None:
    with pytest.raises(ValueError, match="squared magnitude bounds"):
        MagnitudeMinimaxObjective([0], 1).to_constraint(1e200)
    largest = np.sqrt(np.finfo(float).max)
    mask = MagnitudeBoundsConstraint([0], lower=0, upper=largest)
    model = pyo.ConcreteModel()
    model.Autocorrelation = pyo.Var([0])
    model.constraints = pyo.ConstraintList()
    mask.add_to_problem(model, model.Autocorrelation)
    assert pyo.value(model.constraints[1].upper) == largest**2


@pytest.mark.parametrize(
    "phase", ["unrestricted", "minimum", Phase.UNRESTRICTED, Phase.MINIMUM]
)
def test_recover_known_factor(phase: _Phase) -> None:
    taps = np.array([0.8, -0.25, 0.1])
    f = np.linspace(0, 1, 41)
    power = np.abs(np.polynomial.polynomial.polyval(np.exp(-1j * np.pi * f), taps)) ** 2
    designer = FIRDesigner(
        2, PowerLeastSquaresObjective(f, power), symmetry="none", phase=phase, gain=3
    )
    assert designer.phase is Phase(phase)
    assert not isinstance(designer.phase, str)
    pyo.assert_optimal_termination(designer.solve(initial_coefficients=3 * taps))
    np.testing.assert_allclose(designer.get_impulse_response(), 3 * taps, atol=3e-7)
    np.testing.assert_allclose(
        np.abs(designer.frequency_response(-f)) ** 2, power, atol=3e-7
    )
    assert np.max(np.abs(np.roots(designer.get_impulse_response()))) < 1
    assert designer.objective_value < 1e-10
    exported = designer.get_impulse_response()
    exported[:] = 0
    assert designer.get_impulse_response()[0] != 0


def test_power_least_squares_normal_equations_and_weights() -> None:
    f = np.linspace(0, 1, 51)
    desired = 1 + 0.2 * np.cos(np.pi * f) + 0.1 * np.cos(4 * np.pi * f)
    weights = np.linspace(1, 3, len(f))
    basis = np.column_stack([np.ones(len(f)), 2 * np.cos(np.pi * f)])
    expected = np.linalg.solve(
        basis.T @ (weights[:, None] * basis), basis.T @ (weights * desired)
    )
    designer = _designer(1, PowerLeastSquaresObjective(f, desired, weights))
    pyo.assert_optimal_termination(
        designer.solve(objective_scale=2, constraint_scale=3)
    )
    taps = designer.get_impulse_response()
    correlation = np.correlate(taps, taps, "full")[1:]
    np.testing.assert_allclose(correlation, expected, atol=2e-7)
    error = np.abs(designer.frequency_response(f)) ** 2 - desired
    assert designer.objective_value == pytest.approx(
        np.sum(weights * error**2), abs=1e-10
    )


@pytest.mark.parametrize("minimax", [False, True])
def test_power_error_budget_and_recovery(minimax: bool) -> None:
    limit = PowerLeastSquaresConstraint([0, 1000], 1, 0.25, weights=[1, 3], fs=2000)
    cost = MagnitudeMinimaxObjective([0], 0) if minimax else L2CoefficientsObjective()
    designer = FIRDesigner(
        0, cost, total_constraints=limit, symmetry="none", phase="minimum", gain=2
    )
    pyo.assert_optimal_termination(designer.solve())
    power = abs(designer.get_impulse_response()[0] / 2) ** 2
    assert power == pytest.approx(0.75, abs=1e-6)
    assert 4 * (power - 1) ** 2 == pytest.approx(limit.bound, abs=1e-6)
    np.testing.assert_allclose(designer.response_error(spec=limit), power - 1)
    objective = limit.to_objective()
    assert type(objective) is PowerLeastSquaresObjective
    assert objective.fs == 2000
    restored = objective.to_constraint(0.5)
    assert type(restored) is PowerLeastSquaresConstraint
    assert restored.bound == 0.5
    objective.desired_values[:] = 0
    np.testing.assert_array_equal(restored.target_response([0, 1]), [1, 1])


def test_power_budget_preserves_callables_without_resampling() -> None:
    target = Mock(return_value=1)
    weights = Mock(return_value=2)
    for function in (target, weights):
        function.__deepcopy__ = Mock(side_effect=AssertionError)
    cost = PowerLeastSquaresObjective([0, 100], target, weights, fs=1000)
    restored = cost.to_constraint(0.1).to_objective()
    assert target.call_count == weights.call_count == 1
    np.testing.assert_allclose(restored.target_response([0.5]), [1])
    np.testing.assert_allclose(target.call_args.args[0], [250])
    np.testing.assert_allclose(restored._error_weights(np.array([0.5]), None), [2])
    np.testing.assert_allclose(weights.call_args.args[0], [250])


def test_complex_power_budget_at_signed_frequencies() -> None:
    limit = PowerLeastSquaresConstraint([-0.5, 0.5], [0.25, 1], 0.03, weights=[1, 2])
    designer = FIRDesigner(
        1,
        L2CoefficientsObjective(),
        limit,
        coefficient_domain="complex",
        symmetry="none",
        phase="minimum",
        gain=2,
    )
    pyo.assert_optimal_termination(designer.solve())
    h0, h1 = designer.get_impulse_response() / 2
    powers = np.abs(h0 + np.array([1j, -1j]) * h1) ** 2
    errors = powers - [0.25, 1]
    np.testing.assert_allclose(errors @ (errors * [1, 2]), limit.bound, atol=1e-6)


def test_piecewise_power_budget_bands_and_weights() -> None:
    limit = PiecewiseLinearPowerLeastSquaresConstraint(
        [-500, -250, -250, 0, 250, 500],
        [1, 3, 0, 0, 1, 1],
        5,
        weights=[2, 1, 3],
        points=[3, 2, 2],
        fs=1000,
    )
    objective = limit.to_objective()
    assert type(objective) is PiecewiseLinearPowerLeastSquaresObjective
    restored = objective.to_constraint(7)
    assert type(restored) is PiecewiseLinearPowerLeastSquaresConstraint
    assert restored.fs == 1000
    np.testing.assert_allclose(restored.target_response([-0.75, 0.25]), [2, np.nan])
    ax = Figure().subplots()
    restored.plot(ax)
    for line, grid in zip(
        ax.lines, [[-500, -375, -250], [-250, 0], [250, 500]], strict=True
    ):
        np.testing.assert_allclose(line.get_xdata(), grid)
    designer = _designer(0, L2CoefficientsObjective(), restored)
    designer.problem.Autocorrelation[0].set_value(1)
    (row,) = designer.problem.constraints.values()
    assert pyo.value(row.body) == pytest.approx(12)
    assert pyo.value(row.upper) == 7


def test_power_budget_linked_taps_and_validation() -> None:
    objective = PowerLeastSquaresObjective([0], 1)
    limit = objective.to_constraint(0.2)
    designer = FIRDesigner(
        0,
        L2CoefficientsObjective(),
        limit,
        symmetry="none",
        phase="unrestricted",
        fractional_bits=2,
        bounds=Bound(lower=0, upper=1),
    )
    pyo.assert_optimal_termination(designer.solve())
    np.testing.assert_allclose(designer.get_impulse_response(), [0.75])
    with pytest.raises(ValueError, match="phase mode"):
        FIRDesigner(0, L2CoefficientsObjective(), limit)
    for invalid in (-1, np.inf, np.nan):
        with pytest.raises(ValueError, match="bound"):
            objective.to_constraint(invalid)
        with pytest.raises(ValueError, match="bound"):
            PiecewiseLinearPowerLeastSquaresConstraint([0, 1], 1, invalid)


def test_weighted_magnitude_minimax_in_amplitude_units() -> None:
    designer = _designer(0, MagnitudeMinimaxObjective([0, 1], [1, 3], [1, 2]), gain=2)
    pyo.assert_optimal_termination(designer.solve())
    np.testing.assert_allclose(designer.get_impulse_response(), [14 / 3], atol=5e-7)
    assert designer.objective_value == pytest.approx(4 / 3, abs=3e-7)
    pyo.assert_optimal_termination(designer.solve())
    assert designer.objective_value == pytest.approx(4 / 3, abs=3e-7)


def test_minimax_keeps_feasible_upper_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    # A constant magnitude of two achieves the initial upper bound of one.
    # Every tighter trial is infeasible.
    designer = _designer(0, MagnitudeMinimaxObjective([0, 1], [1, 3]))
    backend = designer._magnitude
    designer.problem.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)
    feasible = backend._feasible
    accepted = False

    def solve_trial(*args: object, **kwargs: object) -> SolverResults:
        nonlocal accepted
        result = feasible(*args, **kwargs)
        if pyo.check_optimal_termination(result) and not accepted:
            accepted = True
        else:
            # A rejected refinement can leave intermediate variable values;
            # a repeat solve at the numerical boundary need not succeed.
            backend.model.Autocorrelation[0].set_value(0)
            result.solver.termination_condition = pyo.TerminationCondition.infeasible
        return result

    monkeypatch.setattr(backend, "_feasible", solve_trial)
    result = designer.solve(assert_optimal=True)
    pyo.assert_optimal_termination(result)
    np.testing.assert_allclose(designer.get_impulse_response(), [2])
    assert result.problem.lower_bound <= designer.objective_value <= 1
    assert result.problem.upper_bound == pytest.approx(1)
    assert all(
        row in designer.problem.dual for row in designer.problem.error_bounds.values()
    )


def test_minimax_conversion_and_magnitude_masks() -> None:
    f = np.linspace(0, 1, 41)
    objective = MagnitudeMinimaxObjective(f, lambda f: 1 + 0 * f, weights=2)
    mask = objective.to_constraint(0.1)
    np.testing.assert_allclose(mask.lower, 0.95)
    np.testing.assert_allclose(mask.upper, 1.05)
    designer = _designer(2, PowerLeastSquaresObjective(f, 2), mask)
    pyo.assert_optimal_termination(designer.solve())
    np.testing.assert_allclose(np.abs(designer.frequency_response(f)), 1.05, atol=2e-6)
    with pytest.raises(ValueError, match="nonnegative"):
        objective.to_constraint(-1)


@pytest.mark.parametrize("retry_succeeds", [True, False])
def test_minimax_optimal_without_primal(
    monkeypatch: pytest.MonkeyPatch, retry_succeeds: bool
) -> None:
    designer = _designer(0, MagnitudeMinimaxObjective([0], 2))
    solver = pyo.SolverFactory("highs")
    solve = solver.solve
    empty_results = 0

    def omit_primal(*args: object, **kwargs: object) -> SolverResults:
        nonlocal empty_results
        result = solve(*args, **kwargs)
        # Drop the exact-target solution after a looser trial has populated
        # the model. Those earlier variable values are not a new incumbent.
        if designer.problem.Autocorrelation[0].value is not None and (
            empty_results == 0 or not retry_succeeds
        ):
            pyo.assert_optimal_termination(result)
            result.solution.clear()
            empty_results += 1
        return result

    monkeypatch.setattr(solver, "solve", omit_primal)
    result = designer.solve(solver)
    if retry_succeeds:
        assert empty_results == 1
        pyo.assert_optimal_termination(result)
        np.testing.assert_allclose(designer.get_impulse_response(), [2])
    else:
        assert empty_results == 2
        assert result.solver.termination_condition == pyo.TerminationCondition.error
        with pytest.raises(ValueError, match="successfully"):
            designer.get_impulse_response()


def test_global_positivity_checks_stationary_points() -> None:
    correlation = np.array([0.53, -0.2, 0.25])
    f, power = _power_extrema(correlation)
    assert np.min(power) == pytest.approx(-0.01)
    assert f[np.argmin(power)] == pytest.approx(np.arccos(0.2) / np.pi)
    designer = _designer(2, PowerLeastSquaresObjective([0, 1], [1, 1]))
    for variable, value in zip(
        designer.problem.Autocorrelation.values(), correlation, strict=True
    ):
        variable.fix(float(value))
    result = designer.solve()
    assert not pyo.check_optimal_termination(result)
    with pytest.raises(ValueError, match="successfully"):
        designer.get_impulse_response()


def test_positivity_refinement_recovers_valid_spectrum() -> None:
    # The initial positivity grid misses this narrow negative dip entirely.
    x = np.array([-1, 0.5, 1])
    f = np.arccos(x) / np.pi
    designer = _designer(2, PowerLeastSquaresObjective(f, (x - 0.23) ** 2 - 1e-4))
    pyo.assert_optimal_termination(designer.solve())
    taps = designer.get_impulse_response()
    r = np.correlate(taps, taps, "full")[2:]
    assert np.min(_power_extrema(r)[1]) >= -2e-7
    assert np.max(np.abs(np.roots(taps))) < 1
    assert len(designer.problem.positivity) > 33


def test_infeasible_masks_and_unread_solution() -> None:
    designer = _designer(
        0,
        MagnitudeMinimaxObjective([0], 1),
        [
            MagnitudeBoundsConstraint([0], lower=2, upper=3),
            MagnitudeBoundsConstraint([0], upper=1),
        ],
    )
    with pytest.raises(ValueError, match="successfully"):
        _ = designer.objective_value
    assert not pyo.check_optimal_termination(designer.solve())
    with pytest.raises(RuntimeError, match="infeasible"):
        designer.solve(assert_optimal=True)
    with pytest.raises(ValueError, match="successfully"):
        designer.get_impulse_response()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"fractional_bits": 8},
        {"unity_gain": False},
        {"period": 2},
        {"cascade_filter": [1]},
        {"bounds": object()},
        {"spectral_floor": 0},
        {"spectral_floor": -1},
        {"spectral_floor": np.nan},
        {"gain": 0},
    ],
)
def test_unsupported_settings(kwargs: dict) -> None:
    with pytest.raises(ValueError, match=r"require|spectral_floor|gain"):
        _designer(2, PowerLeastSquaresObjective([0], 1), **kwargs)


def test_invalid_magnitude_coefficient_domain() -> None:
    with pytest.raises(ValueError, match="coefficient_domain must be"):
        _designer(2, PowerLeastSquaresObjective([0], 1), coefficient_domain="invalid")


def test_explicit_symmetry_and_unsupported_compositions() -> None:
    objective = MagnitudeMinimaxObjective([0], 1)
    with pytest.raises(ValueError, match="symmetry"):
        FIRDesigner(2, objective, phase="minimum")
    for unsupported in (
        2 * objective,
        objective + PowerLeastSquaresObjective([0], 1),
        ResponseLeastSquaresObjective([0], 1),
    ):
        with pytest.raises(ValueError, match="standalone"):
            _designer(2, unsupported)
    with pytest.raises(ValueError, match="only MagnitudeBoundsConstraint"):
        _designer(2, objective, ResponseErrorConstraint([0], 0, 1))
    with pytest.raises(ValueError, match="unavailable"):
        _designer(2, objective).coefficient_components(0)
    with pytest.raises(ValueError, match="phase mode"):
        FIRDesigner(2, PowerLeastSquaresObjective([0], 1))


@pytest.mark.parametrize(
    ("frequencies", "desired", "weights"),
    [
        ([], 1, 1),
        ([1.1], 1, 1),
        ([np.nan], 1, 1),
        ([0], -1, 1),
        ([0], 1j, 1),
        ([0], 1, 0),
        ([0], np.inf, 1),
    ],
)
def test_input_validation(
    frequencies: object, desired: object, weights: object
) -> None:
    with pytest.raises(ValueError, match=r"frequencies|desired_values|weights"):
        MagnitudeMinimaxObjective(frequencies, desired, weights)


def test_invalid_magnitude_bounds() -> None:
    with pytest.raises(ValueError, match="exceed"):
        MagnitudeBoundsConstraint([0], lower=2, upper=1)
    with pytest.raises(ValueError, match="nonnegative"):
        MagnitudeBoundsConstraint([0], upper=-1)


def test_zero_filter_requires_unrestricted_phase() -> None:
    designer = FIRDesigner(
        2,
        PowerLeastSquaresObjective([0, 0.5, 1], 0),
        symmetry="none",
        phase="unrestricted",
        spectral_floor=0,
    )
    pyo.assert_optimal_termination(designer.solve())
    np.testing.assert_allclose(designer.get_impulse_response(), 0, atol=1e-6)


def test_lowpass_minimax_and_recovered_masks() -> None:
    bands = [0, 0.3, 0.55, 1]
    objective = PiecewiseLinearMagnitudeMinimaxObjective(
        bands, [1, 1, 0, 0], weights=[1, 5], points=[101, 151]
    )
    constraint = PiecewiseLinearMagnitudeBoundsConstraint(
        bands,
        lower=[0.97, 0.97, 0, 0],
        upper=[1.03, 1.03, 0.02, 0.02],
        points=[101, 151],
    )
    designer = _designer(16, objective, constraint)
    pyo.assert_optimal_termination(designer.solve())
    magnitude = abs(designer.frequency_response(objective.frequencies))
    assert (
        np.max(objective.weights * abs(magnitude - objective.desired_values))
        == designer.objective_value
    )
    assert designer.objective_value < 0.011
    assert np.all(magnitude >= constraint.lower - 2e-6)
    assert np.all(magnitude <= constraint.upper + 2e-6)
    assert np.max(abs(np.roots(designer.get_impulse_response()))) < 1


def test_piecewise_sampling_and_conversions() -> None:
    bands = [0, 0.2, 0.2, 1]
    objective = PiecewiseLinearMagnitudeMinimaxObjective(
        bands, [1, 2, 3, 4], weights=[2, 3], points=[3, 2]
    )
    np.testing.assert_allclose(objective.frequencies, [0, 0.1, 0.2, 0.2, 1])
    np.testing.assert_allclose(objective.desired_values, [1, 1.5, 2, 3, 4])
    np.testing.assert_allclose(objective.weights, [2, 2, 2, 3, 3])
    mask = objective.to_constraint(0.3)
    np.testing.assert_allclose(
        mask.lower, objective.desired_values - 0.3 / objective.weights
    )
    power = PiecewiseLinearPowerLeastSquaresObjective([0, 1], [1, 4], points=3)
    np.testing.assert_allclose(power.desired_values, [1, 2.5, 4])
    mask = PiecewiseLinearMagnitudeBoundsConstraint(
        [0, 1], lower=[0, 1], upper=[1, 3], points=3
    )
    np.testing.assert_allclose(mask.upper, [1, 2, 3])
    np.testing.assert_allclose(mask.lower, [0, 0.5, 1])
    designer = _designer(
        0,
        PiecewiseLinearMagnitudeMinimaxObjective([0, 1], 1),
        PiecewiseLinearMagnitudeBoundsConstraint([0, 1], upper=2),
    )
    pyo.assert_optimal_termination(designer.solve())
    assert designer.objective_value < 2e-6
    designer = _designer(0, PiecewiseLinearPowerLeastSquaresObjective([0, 1], 1))
    pyo.assert_optimal_termination(designer.solve())
    assert designer.objective_value < 1e-10


@pytest.mark.parametrize(
    ("bands", "values", "points"),
    [
        ([], [], 2),
        ([0], [1], 2),
        ([-1.1, 1], [1, 1], 2),
        ([0.5, 0], [1, 1], 2),
        ([0, 1], [1, 2, 3], 2),
        ([0, 1], [1, -1], 2),
        ([0, 1], [1, 1], 1),
        ([0, 1], [1, 1], True),
    ],
)
def test_piecewise_validation(bands: list, values: list, points: object) -> None:
    with pytest.raises(
        ValueError, match=r"bounds|bands|desired|broadcast|sample_number"
    ):
        PiecewiseLinearMagnitudeMinimaxObjective(bands, values, points=points)


@pytest.mark.parametrize("phase", [Phase.UNRESTRICTED, Phase.MINIMUM])
@pytest.mark.parametrize("minimax", [False, True])
def test_fixedpoint_magnitude_against_enumeration(phase: Phase, minimax: bool) -> None:
    frequencies = np.array([0, 0.3, 0.75, 1])
    target = np.array([0.85, 0.8, 0.4, 0.3])
    weights = np.array([1, 2, 1.5, 1])
    gain = 1.5
    radius = 0.9
    candidates = np.array(list(product(np.arange(-1, 1.01, 0.5), repeat=3)))
    if phase is Phase.MINIMUM:
        candidates = np.array(
            [h for h in candidates if h[0] != 0 and np.all(abs(np.roots(h)) <= radius)]
        )
    basis = np.exp(-1j * np.pi * frequencies[:, None] * np.arange(3))
    magnitude = abs(candidates @ basis.T / gain)
    # Match the positive global floor, including frequencies between samples.
    valid = [
        np.min(_power_extrema(np.correlate(h / gain, h / gain, "full")[2:])[1]) >= 1e-8
        for h in candidates
    ]
    magnitude = magnitude[valid]
    errors = (
        np.max(weights * abs(magnitude - target), axis=1)
        if minimax
        else np.sum(weights * (magnitude**2 - target**2) ** 2, axis=1)
    )
    objective = (
        MagnitudeMinimaxObjective(frequencies, target, weights)
        if minimax
        else PowerLeastSquaresObjective(frequencies, target**2, weights)
    )
    designer = FIRDesigner(
        2,
        objective,
        MagnitudeBoundsConstraint(frequencies, upper=2),
        phase=phase,
        symmetry="none",
        fractional_bits=1,
        bounds=Bound(lower=-1, upper=1),
        gain=gain,
        minimum_phase_radius=radius,
    )
    assert not designer.is_convex()
    pyo.assert_optimal_termination(
        designer.solve(objective_scale=2, constraint_scale=3)
    )
    taps = designer.get_impulse_response()
    np.testing.assert_array_equal(taps * 2, np.rint(taps * 2))
    assert designer.objective_value == pytest.approx(np.min(errors), abs=3e-6)
    np.testing.assert_array_equal(
        designer.get_impulse_response(apytypes=True).to_numpy(), taps
    )
    assert pyo.value(designer.coefficient_components(1)[0]) == taps[1]
    if phase is Phase.MINIMUM:
        assert np.all(abs(np.roots(taps)) <= radius + 1e-6)
    pyo.assert_optimal_termination(
        designer.solve("scip_direct", initial_coefficients=taps + 0.1)
    )
    assert designer.objective_value == pytest.approx(np.min(errors), abs=3e-6)


@pytest.mark.parametrize(
    ("mode", "bounded", "expected"),
    [
        ("auto", False, MagnitudeFormulation.AUTOCORRELATION),
        (MagnitudeFormulation.AUTO, True, MagnitudeFormulation.TAPS),
        ("autocorrelation", False, MagnitudeFormulation.AUTOCORRELATION),
        (
            MagnitudeFormulation.AUTOCORRELATION,
            False,
            MagnitudeFormulation.AUTOCORRELATION,
        ),
        ("taps", True, MagnitudeFormulation.TAPS),
        (MagnitudeFormulation.TAPS, True, MagnitudeFormulation.TAPS),
    ],
)
def test_magnitude_formulation_resolves_to_enum(
    mode: _MagnitudeFormulation, bounded: bool, expected: MagnitudeFormulation
) -> None:
    designer = _designer(
        1,
        PowerLeastSquaresObjective([0], 1),
        magnitude_formulation=mode,
        bounds=Bound(lower=-1, upper=1) if bounded else None,
    )
    assert designer.magnitude_formulation is expected
    assert not isinstance(designer.magnitude_formulation, str)


def test_phase_validation() -> None:
    objective = PowerLeastSquaresObjective([0], 1)
    with pytest.raises(ValueError, match="phase must be"):
        FIRDesigner(1, objective, symmetry="none", phase="invalid")
    with pytest.raises(ValueError, match="spectral_floor"):
        FIRDesigner(
            1, objective, symmetry="none", phase=Phase.MINIMUM, spectral_floor=0
        )
    with pytest.raises(ValueError, match="do not support magnitude phase modes"):
        BoundSolver(1, phase=Phase.UNRESTRICTED)


def test_magnitude_formulation_outside_magnitude_design() -> None:
    designer = FIRDesigner(1, L1CoefficientsObjective(), magnitude_formulation="auto")
    assert designer.phase is None
    assert designer.magnitude_formulation is None
    BoundSolver(1, magnitude_formulation=MagnitudeFormulation.AUTO)
    with pytest.raises(ValueError, match="phase mode"):
        BoundSolver(1, magnitude_formulation=MagnitudeFormulation.TAPS)


def test_fixedpoint_magnitude_physical_bounds_and_custom_constraints() -> None:
    designer = FIRDesigner(
        1,
        PowerLeastSquaresObjective([0, 1], [1, 0.25]),
        phase="minimum",
        symmetry="none",
        magnitude_formulation=MagnitudeFormulation.TAPS,
        fractional_bits=2,
        gain=2,
        bounds=Bound(lower=[0.6, 0.1], upper=[1.1, 0.6]),
    )
    real, imag = designer.coefficient_components(1)
    assert imag == 0
    designer.problem.constraints.add(real == 0.5)
    pyo.assert_optimal_termination(designer.solve())
    taps = designer.get_impulse_response()
    np.testing.assert_array_equal(taps, [1, 0.5])
    with pytest.raises(IndexError, match="tap index"):
        designer.coefficient_components(2)


@pytest.mark.parametrize("phase", ["unrestricted", "minimum"])
def test_tap_formulation_continuous(phase: str) -> None:
    designer = FIRDesigner(
        1,
        PowerLeastSquaresObjective([0, 1], [1, 0.25]),
        symmetry="none",
        phase=phase,
        magnitude_formulation="taps",
        bounds=Bound(lower=[0.7, 0.2], upper=[0.8, 0.3]),
    )
    pyo.assert_optimal_termination(designer.solve())
    np.testing.assert_allclose(designer.get_impulse_response(), [0.75, 0.25], atol=2e-5)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"magnitude_formulation": "invalid"},
        {"magnitude_formulation": "autocorrelation", "fractional_bits": 2},
        {"magnitude_formulation": "taps"},
        {"fractional_bits": 2, "bounds": Bound(lower=-1)},
        {"fractional_bits": True},
        {"fractional_bits": -1},
        {"fractional_bits": 1.5},
        {"minimum_phase_radius": 1},
        {"minimum_phase_radius": 0},
        {"minimum_phase_radius": np.nan},
    ],
)
def test_magnitude_formulation_validation(kwargs: dict) -> None:
    with pytest.raises(
        ValueError, match=r"formulation|requires|fractional_bits|minimum_phase_radius"
    ):
        _designer(1, PowerLeastSquaresObjective([0], 1), **kwargs)


def test_fixedpoint_minimum_phase_infeasible_and_unread_solution() -> None:
    designer = FIRDesigner(
        1,
        PowerLeastSquaresObjective([0], 1),
        symmetry="none",
        phase="minimum",
        fractional_bits=2,
        bounds=Bound(lower=[0.25, 0.5], upper=[0.25, 0.5]),
    )
    assert not pyo.check_optimal_termination(designer.solve())
    with pytest.raises(ValueError, match="successfully"):
        designer.get_impulse_response()


@pytest.mark.parametrize("sign", [-1, 1])
def test_fixedpoint_minimum_phase_higher_order_and_gain(sign: int) -> None:
    taps = sign * np.array([64, -24, -6, 1]) / 128
    frequencies = np.linspace(0, 1, 9)
    gain = 3.7
    power = (
        abs(np.exp(-1j * np.pi * frequencies[:, None] * np.arange(4)) @ taps / gain)
        ** 2
    )
    designer = FIRDesigner(
        3,
        PowerLeastSquaresObjective(frequencies, power),
        phase="minimum",
        symmetry="none",
        fractional_bits=7,
        gain=gain,
        bounds=Bound(lower=taps, upper=taps),
        minimum_phase_radius=0.6,
    )
    pyo.assert_optimal_termination(designer.solve())
    np.testing.assert_array_equal(designer.get_impulse_response(), taps)
    assert designer.objective_value < 1e-12
    np.testing.assert_allclose(np.sort(np.roots(taps)), [-0.25, 0.125, 0.5])


def test_fixedpoint_minimum_phase_radius_excludes_roots() -> None:
    designer = FIRDesigner(
        1,
        PowerLeastSquaresObjective([0], 1),
        phase="minimum",
        symmetry="none",
        fractional_bits=2,
        bounds=Bound(lower=[1, -0.75], upper=[1, -0.75]),
        minimum_phase_radius=0.5,
    )
    assert not pyo.check_optimal_termination(designer.solve())


def test_fixedpoint_unrestricted_zero_filter() -> None:
    designer = FIRDesigner(
        0,
        PowerLeastSquaresObjective([0], 0),
        phase="unrestricted",
        symmetry="none",
        fractional_bits=2,
        bounds=Bound(lower=0, upper=0),
        spectral_floor=0,
    )
    pyo.assert_optimal_termination(designer.solve())
    np.testing.assert_array_equal(designer.get_impulse_response(), [0])


def test_magnitude_formulation_requires_phase() -> None:
    with pytest.raises(ValueError, match="phase mode"):
        FIRDesigner(1, PowerLeastSquaresObjective([0], 1), magnitude_formulation="taps")


@pytest.mark.parametrize(
    ("correlation", "message"),
    [
        ([1, np.nan], "requires finite autocorrelations"),
        ([0, 0], "zero filter is not strictly minimum phase"),
        ([0, 0.25], "nonzero spectral factors require positive energy"),
        ([1, 0.9], "failed autocorrelation verification"),
    ],
)
def test_invalid_spectral_factor_input(correlation: list[float], message: str) -> None:
    with pytest.raises(RuntimeError, match=message):
        _spectral_factor(np.asarray(correlation), strict=True)


def test_magnitude_specification_cannot_use_phasors_as_amplitudes_or_grid() -> None:
    with pytest.raises(ValueError, match="piecewise values and weights must be real"):
        PiecewiseLinearMagnitudeMinimaxObjective([0, 0.5], [1, -1j])
    with pytest.raises(ValueError, match="frequencies must be real"):
        MagnitudeBoundsConstraint([1, 1j], upper=1)


def test_continuous_magnitude_solution_has_no_fixed_point_export() -> None:
    designer = _designer(0, PowerLeastSquaresObjective([0, 1], [1, 1]))
    pyo.assert_optimal_termination(designer.solve())
    with pytest.raises(
        ValueError, match="APyTypes impulse response requires fixed-point"
    ):
        designer.get_impulse_response(apytypes=True)


@pytest.mark.parametrize(
    ("tap", "weight", "upper", "message"),
    [
        (1.1, 1, 1.01, "violates a magnitude mask"),
        (1.1, 1, 2, "violates the magnitude model"),
        (1 + 1e-8, 1000, 2, "violates the minimax error bound"),
    ],
)
def test_bad_recovered_factor_is_not_exported(
    monkeypatch: pytest.MonkeyPatch, tap: float, weight: int, upper: float, message: str
) -> None:
    # A small recovery error can pass the power checks yet exceed the much
    # tighter weighted amplitude tolerance.
    designer = _designer(
        0,
        MagnitudeMinimaxObjective([0], 1, weight),
        MagnitudeBoundsConstraint([0], upper=upper),
    )
    monkeypatch.setattr("fird._magnitude._spectral_factor", lambda *_: np.array([tap]))
    with pytest.raises(RuntimeError, match=message):
        designer.solve()
    with pytest.raises(ValueError, match="before reading coefficients"):
        designer.get_impulse_response()


def test_positivity_refinement_reports_persistent_violations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    designer = _designer(0, PowerLeastSquaresObjective([0], 1))
    # Simulate a numerical checker that keeps finding negative power at DC
    # despite the solver reporting success for the corresponding cut.
    monkeypatch.setattr(
        "fird._magnitude._power_extrema", lambda _: (np.array([0]), np.array([-1e-3]))
    )
    with pytest.raises(
        RuntimeError, match="power-positivity refinement did not converge"
    ):
        designer.solve()


@pytest.mark.parametrize(
    ("bits", "native", "message"),
    [
        (2, 1.49, "violates the coefficient grid"),
        (None, 0, "could not verify strict minimum phase of optimized taps"),
    ],
)
def test_magnitude_rejects_solver_returning_invalid_taps(
    monkeypatch: pytest.MonkeyPatch, bits: int | None, native: float, message: str
) -> None:
    designer = _designer(
        0,
        PowerLeastSquaresObjective([0], 1),
        fractional_bits=bits,
        bounds=Bound(lower=-2, upper=2),
        magnitude_formulation="taps",
    )
    backend = designer._magnitude
    feasible = backend._feasible

    def perturbed_result(*args: object, **kwargs: object) -> SolverResults:
        result = feasible(*args, **kwargs)
        pyo.assert_optimal_termination(result)
        backend.model.Coefficients[0].set_value(native, skip_validation=True)
        return result

    monkeypatch.setattr(backend, "_feasible", perturbed_result)
    with pytest.raises(RuntimeError, match=message):
        designer.solve()


def test_factor_with_correct_autocorrelation_but_wrong_phase(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Time reversal preserves autocorrelation but places the zero outside
    # the unit circle. A backend failure must not certify this factor.
    monkeypatch.setattr(
        "fird._magnitude.minimum_phase", lambda *args, **kwargs: np.array([0.25, 1.0])
    )
    with pytest.raises(RuntimeError, match="could not verify strict minimum phase"):
        _spectral_factor(np.array([1.0625, 0.25]), strict=True)


def test_spectral_factor_rejects_nonfinite_numerical_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The single-lag factor has no reconstruction loop. Even here, do not
    # export a nonfinite numerical result as a valid filter.
    numeric = Mock(wraps=np)
    numeric.sqrt.return_value = np.array([np.nan])
    monkeypatch.setattr("fird._magnitude.np", numeric)
    with pytest.raises(
        RuntimeError, match="spectral factorization returned nonfinite coefficients"
    ):
        _spectral_factor(np.array([1.0]), strict=False)
