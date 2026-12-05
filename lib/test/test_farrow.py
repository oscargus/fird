from unittest.mock import Mock

import numpy as np
import pyomo.environ as pyo
import pytest

from fird.designer import FarrowDesigner
from fird.farrow import (
    FarrowCoefficientBoundConstraint,
    FarrowCoefficientNormConstraint,
    FarrowCoefficientObjective,
    FarrowDCConstraint,
    FarrowFixedCoefficientConstraint,
    FarrowLeastSquaresObjective,
    FarrowMinimaxObjective,
    FarrowResponseConstraint,
    FarrowStopbandEnergyObjective,
)


@pytest.fixture
def scip() -> str:
    if not pyo.SolverFactory("scip_direct").available(exception_flag=False):
        pytest.skip("No SCIP solver available")
    return "scip_direct"


def _set_coefficients(designer: FarrowDesigner, values: list[list[float]]) -> None:
    for p, branch in enumerate(values):
        for n, value in enumerate(branch):
            designer.problem.coefficients[p, n].set_value(value * designer._scales[p])


def _violation(designer: FarrowDesigner) -> float:
    return max(
        max(
            0,
            float(pyo.value(c.lower - c.body)) if c.lower is not None else 0,
            float(pyo.value(c.body - c.upper)) if c.upper is not None else 0,
        )
        for c in designer.problem.constraints.values()
    )


@pytest.mark.parametrize("method", ["quadratic", "linear"])
def test_minimax_known_optimum(method: str, scip: str) -> None:
    # A real constant approximating {1+j, j}: best h=1/2, error=sqrt(5/4).
    objective = FarrowMinimaxObjective([0], [0, 1], [[1 + 1j, 1j]], method=method)
    designer = FarrowDesigner([1], objective)
    assert pyo.check_optimal_termination(designer.solve())
    np.testing.assert_allclose(designer.get_subfilters()[0], [0.5], atol=2e-5)
    if method == "quadratic":
        assert designer.objective_value == pytest.approx(np.sqrt(1.25), abs=2e-5)
    else:
        assert (
            np.sqrt(1.25)
            <= designer.objective_value
            <= np.sqrt(1.25) / np.cos(np.pi / 16) + 1e-6
        )
    assert _violation(designer) < 1e-6


def test_weighted_minimax(scip: str) -> None:
    # min max(|h|, 3|h-1|) -> h=3/4, delta=3/4.
    designer = FarrowDesigner([1], FarrowMinimaxObjective([0], [0, 1], [0, 1], [1, 3]))
    assert pyo.check_optimal_termination(designer.solve())
    assert designer.get_subfilters()[0][0] == pytest.approx(0.75, abs=2e-5)
    assert designer.objective_value == pytest.approx(0.75, abs=2e-5)


@pytest.mark.parametrize("fractional_bits", [None, 2, [2, None]])
def test_mixed_precision_and_gain(fractional_bits: object, scip: str) -> None:
    # Two degree-one polynomial samples: c0/gain=.3, (c0+c1)/gain=.7.
    designer = FarrowDesigner(
        [1, 1],
        FarrowLeastSquaresObjective([0], [0, 1], [0.3, 0.7]),
        FarrowCoefficientBoundConstraint(-2, 2),
        fractional_bits=fractional_bits,
        gain=2,
    )
    assert pyo.check_optimal_termination(designer.solve())
    expected_c0 = 0.6 if fractional_bits is None else 0.5
    assert designer.get_subfilters()[0][0] == pytest.approx(expected_c0, abs=2e-5)
    assert designer.frequency_response([0], [0, 1])[0, 1] == pytest.approx(
        0.7 if fractional_bits != 2 else 0.75, abs=3e-4
    )
    if fractional_bits is not None:
        assert designer.problem.coefficients[0, 0].is_integer()
        assert designer.problem.coefficients[1, 0].is_integer() == (
            fractional_bits == 2
        )


def test_weighted_least_squares() -> None:
    designer = FarrowDesigner(
        [1], FarrowLeastSquaresObjective([0], [0, 1], [0, 1], [1, 3])
    )
    assert pyo.check_optimal_termination(designer.solve())
    assert designer.get_subfilters()[0][0] == pytest.approx(0.75, abs=1e-6)
    assert designer.objective_value == pytest.approx(0.75, abs=1e-6)


def test_ragged_subfilters_offsets_and_horner_response() -> None:
    designer = FarrowDesigner(
        [4, 2, 1],
        FarrowLeastSquaresObjective([0.1], [0]),
        tap_offsets=[0, 2, 1],
        gain=3,
        fractional_bits=[2, None, 1],
    )
    values = [[0.25, 0.5, -0.5, 0.25], [0.3, -0.3], [0.5]]
    _set_coefficients(designer, values)
    assert designer.polynomial_order == 2
    assert designer.base_delay == 1.5
    assert [len(c) for c in designer.get_subfilters()] == [4, 2, 1]
    padded = np.array([[0.25, 0.5, -0.5, 0.25], [0, 0, 0.3, -0.3], [0, 0.5, 0, 0]])
    np.testing.assert_allclose(designer.get_subfilters(padded=True), padded)
    f = np.linspace(0, 1, 31)
    delays = [-0.5, 0, 0.25, 0.5]
    for j, mu in enumerate(delays):
        h = sum(mu**p * c for p, c in enumerate(padded))
        np.testing.assert_allclose(designer.get_impulse_response(mu), h)
        response = np.exp(-1j * np.pi * f[:, None] * np.arange(4)) @ h / 3
        np.testing.assert_allclose(
            designer.frequency_response(f, delays)[:, j], response, atol=1e-15
        )


@pytest.mark.parametrize("method", ["quadratic", "linear"])
def test_response_bounds_and_complex_target(method: str, scip: str) -> None:
    objective = FarrowMinimaxObjective([0, 0.3, 0.6], [-0.5, 0, 0.5], method=method)
    designer = FarrowDesigner(
        [5, 3, 3],
        objective,
        [FarrowDCConstraint(), FarrowCoefficientBoundConstraint(-2, 2)],
        tap_offsets=[0, 1, 1],
        symmetry="alternating",
    )
    assert pyo.check_optimal_termination(designer.solve())
    target = np.exp(
        -1j * np.pi * objective.frequencies[:, None] * (2 + objective.delays)
    )
    error = np.max(
        np.abs(
            designer.frequency_response(objective.frequencies, objective.delays)
            - target
        )
    )
    assert error <= designer.objective_value + 2e-5
    assert designer.objective_value < 0.15
    assert _violation(designer) < 1e-6


def test_callable_target_and_broadcasting() -> None:
    frequencies, delays = [0, 0.3], [-0.5, 0, 0.5]
    designer = FarrowDesigner(
        [2, 1],
        FarrowLeastSquaresObjective(
            frequencies,
            delays,
            desired_values=lambda f, mu: (1 + mu) * np.exp(-1j * np.pi * f),
            weights=[[1], [2]],
        ),
    )
    _set_coefficients(designer, [[0.3, 0.7], [0.2]])
    response = designer.frequency_response(frequencies, delays)
    target = (1 + np.array(delays)) * np.exp(
        -1j * np.pi * np.array(frequencies)[:, None]
    )
    expected = np.sum(np.array([[1], [2]]) * np.abs(response - target) ** 2)
    assert designer.objective_value == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("fractional_bits", [None, 3])
def test_analytic_energy_matches_independent_quadrature(
    fractional_bits: int | None,
) -> None:
    bounds = [0.1, 0.3, 0.65, 1]
    designer = FarrowDesigner(
        [3, 2, 1],
        FarrowStopbandEnergyObjective(bounds, (-0.4, 0.7), [0.3, 2]),
        tap_offsets=[0, 1, 3],
        fractional_bits=fractional_bits,
        gain=2,
    )
    _set_coefficients(designer, [[0.25, -0.125, 0.5], [-0.375, 0.125], [0.25]])
    nodes, weights = np.polynomial.legendre.leggauss(70)
    delays = 0.55 * nodes + 0.15
    expected = 0
    for (a, b), w in zip(np.array(bounds).reshape(-1, 2), [0.3, 2], strict=True):
        frequencies = (b - a) / 2 * nodes + (a + b) / 2
        # Independent direct FIR evaluation, not the model's basis helper.
        response = np.column_stack(
            [
                np.exp(-1j * np.pi * frequencies[:, None] * np.arange(4))
                @ designer.get_impulse_response(mu)
                / 2
                for mu in delays
            ]
        )
        expected += (
            w
            * (b - a)
            / 2
            * 0.55
            * np.sum(weights[:, None] * weights * np.abs(response) ** 2)
        )
    assert designer.objective_value == pytest.approx(expected, rel=1e-12, abs=1e-14)


def test_exact_dc_gain_for_all_delays(scip: str) -> None:
    designer = FarrowDesigner(
        [3, 2, 1],
        FarrowMinimaxObjective([0.1, 0.4], [-0.4, 0.2, 0.5]),
        FarrowDCConstraint(),
        gain=2,
        fractional_bits=[3, 2, 1],
    )
    assert pyo.check_optimal_termination(designer.solve())
    for mu in np.linspace(-1, 1, 21):
        assert sum(designer.get_impulse_response(mu)) == pytest.approx(2, abs=1e-6)


def test_symmetry_fixed_coefficients_and_branch_bounds(scip: str) -> None:
    designer = FarrowDesigner(
        [3, 3],
        FarrowLeastSquaresObjective([0, 0.3, 0.6], [-0.5, 0, 0.5]),
        [
            FarrowFixedCoefficientConstraint(0, 1, 0.75),
            FarrowCoefficientBoundConstraint(-0.2, 0.8, subfilters=[0]),
            FarrowCoefficientBoundConstraint(-0.3, 0.3, subfilters=[1]),
        ],
        symmetry="alternating",
        fractional_bits=3,
    )
    assert pyo.check_optimal_termination(designer.solve())
    even, odd = designer.get_subfilters()
    np.testing.assert_allclose(even, even[::-1], atol=1e-6)
    np.testing.assert_allclose(odd, -odd[::-1], atol=1e-6)
    assert even[1] == pytest.approx(0.75)
    assert max(abs(odd)) <= 0.25 + 1e-6
    assert _violation(designer) < 1e-6


@pytest.mark.parametrize("norm", ["l1", "nonzero"])
def test_complexity_objective_with_hard_error_bound(norm: str, scip: str) -> None:
    designer = FarrowDesigner(
        [3],
        FarrowCoefficientObjective(norm),
        [
            FarrowResponseConstraint(
                [0, 0.25, 0.5, 1],
                [0],
                0.05,
                base_target := np.exp(-1j * np.pi * np.array([0, 0.25, 0.5, 1]))[
                    :, None
                ],
            ),
            FarrowCoefficientBoundConstraint(-2, 2),
        ],
    )
    assert pyo.check_optimal_termination(designer.solve())
    response = designer.frequency_response([0, 0.25, 0.5, 1], [0])
    assert np.max(np.abs(response - base_target)) <= 0.05002
    if norm == "nonzero":
        assert designer.objective_value == pytest.approx(1, abs=1e-6)
        assert np.count_nonzero(np.abs(designer.get_subfilters()[0]) > 1e-5) == 1
    else:
        assert designer.objective_value == pytest.approx(0.95, abs=2e-5)


@pytest.mark.parametrize("norm", ["l1", "nonzero"])
def test_complexity_bound_and_conversion(norm: str, scip: str) -> None:
    complexity = FarrowCoefficientObjective(norm, subfilters=[1])
    designer = FarrowDesigner(
        [2, 2],
        FarrowMinimaxObjective([0, 0.5], [-0.5, 0.5]),
        [
            complexity.to_constraint(0),
            FarrowCoefficientBoundConstraint(-2, 2, subfilters=[1]),
        ],
    )
    assert pyo.check_optimal_termination(designer.solve())
    np.testing.assert_allclose(designer.get_subfilters()[1], [0, 0], atol=1e-5)


def test_energy_minimization_with_passband_bound(scip: str) -> None:
    designer = FarrowDesigner(
        [7, 5, 3],
        FarrowStopbandEnergyObjective([0.75, 1]),
        [
            FarrowResponseConstraint(np.linspace(0, 0.3, 11), [-0.5, 0, 0.5], 0.08),
            FarrowDCConstraint(),
        ],
        tap_offsets=[0, 1, 2],
        symmetry="alternating",
    )
    assert pyo.check_optimal_termination(designer.solve())
    assert 0 < designer.objective_value < 0.05
    assert _violation(designer) < 1e-6


@pytest.mark.parametrize(
    ("objective", "constraint", "bits", "expected"),
    [
        (FarrowMinimaxObjective([0], [0]), None, None, "scip_direct"),
        (FarrowMinimaxObjective([0], [0], method="linear"), None, None, "highs"),
        (FarrowMinimaxObjective([0], [0], method="linear"), None, 3, "highs"),
        (FarrowLeastSquaresObjective([0], [0]), None, None, "highs"),
        (FarrowLeastSquaresObjective([0], [0]), None, 3, "scip_direct"),
        (
            FarrowCoefficientObjective(),
            FarrowResponseConstraint([0], [0], 0.1),
            None,
            "scip_direct",
        ),
    ],
)
def test_solver_selection(
    monkeypatch: pytest.MonkeyPatch,
    objective: object,
    constraint: object,
    bits: int | None,
    expected: str,
) -> None:
    designer = FarrowDesigner([1], objective, constraint, fractional_bits=bits)
    solver = Mock()
    solver.options = {}
    factory = Mock(return_value=solver)
    monkeypatch.setattr(pyo, "SolverFactory", factory)
    assert designer.solve() is solver.solve.return_value
    factory.assert_called_once_with(expected)
    if expected == "scip_direct":
        assert solver.options["display/verblevel"] == 0
    solver.solve.assert_called_once_with(designer.problem)
    factory.reset_mock()
    designer.solve("custom_solver")
    factory.assert_called_once_with("custom_solver")
    factory.reset_mock()
    solver.options["display/verblevel"] = 4
    designer.solve(solver)
    factory.assert_not_called()
    assert solver.options["display/verblevel"] == 4


@pytest.mark.parametrize(
    "kwargs",
    [
        {"lengths": []},
        {"lengths": [0]},
        {"lengths": [2.5]},
        {"tap_offsets": [-1]},
        {"tap_offsets": [0, 1]},
        {"fractional_bits": -1},
        {"fractional_bits": [1, 2]},
        {"fractional_bits": True},
        {"symmetry": "even"},
        {"symmetry": ["bad"]},
        {"symmetry": [None, None]},
        {"base_delay": np.inf},
        {"gain": 0},
        {"gain": np.nan},
    ],
)
def test_invalid_designer_arguments(kwargs: dict) -> None:
    arguments = {"lengths": [3], "objective": FarrowMinimaxObjective([0], [0])}
    arguments.update(kwargs)
    with pytest.raises(ValueError, match="must"):
        FarrowDesigner(**arguments)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"frequencies": []},
        {"frequencies": [1.1]},
        {"delays": [[0]]},
        {"delays": [np.nan]},
        {"desired_values": np.inf},
        {"desired_values": [1, 2, 3]},
        {"weights": 0},
        {"weights": -1},
        {"weights": np.inf},
        {"method": "bad"},
        {"projection_count": 3},
        {"projection_count": 4.5},
    ],
)
def test_invalid_response_arguments(kwargs: dict) -> None:
    arguments = {"frequencies": [0, 1], "delays": [0, 1]}
    arguments.update(kwargs)
    with pytest.raises(ValueError, match="must"):
        FarrowMinimaxObjective(**arguments)


@pytest.mark.parametrize(
    "bounds", [[0.5], [-0.1, 1], [0.5, 0.5], [0.7, 0.5], [0, 0.7, 0.5, 1]]
)
def test_invalid_energy_bands(bounds: list) -> None:
    with pytest.raises(ValueError, match="bounds must"):
        FarrowStopbandEnergyObjective(bounds)


def test_invalid_constraints_and_grid_values() -> None:
    objective = FarrowLeastSquaresObjective([0], [0])
    with pytest.raises(ValueError, match="fractional-bit grid"):
        FarrowDesigner(
            [1],
            objective,
            FarrowFixedCoefficientConstraint(0, 0, 0.3),
            fractional_bits=2,
        )
    with pytest.raises(ValueError, match="feasible grid"):
        FarrowDesigner(
            [1],
            objective,
            FarrowCoefficientBoundConstraint(0.1, 0.2),
            fractional_bits=2,
        )
    with pytest.raises(ValueError, match="finite coefficient bounds"):
        FarrowDesigner([1], FarrowCoefficientObjective("nonzero"))
    with pytest.raises(ValueError, match="out of range"):
        FarrowDesigner([1], objective, FarrowFixedCoefficientConstraint(1, 0, 0))
    with pytest.raises(TypeError, match="FarrowObjective"):
        FarrowDesigner([1], object())
    with pytest.raises(TypeError, match="FarrowConstraint"):
        FarrowDesigner([1], objective, [object()])
    with pytest.raises(ValueError, match="nonnegative"):
        FarrowResponseConstraint([0], [0], -1)
    with pytest.raises(ValueError, match="norm"):
        FarrowCoefficientNormConstraint(2, "bad")


@pytest.mark.parametrize("method", ["quadratic", "linear"])
def test_to_constraint_preserves_specification(method: str) -> None:
    objective = FarrowMinimaxObjective(
        [0.1], [-0.2, 0.3], [1, 1j], [2, 3], method=method, projection_count=12
    )
    constraint = objective.to_constraint(0.03)
    np.testing.assert_array_equal(constraint.weights, objective.weights)
    np.testing.assert_array_equal(constraint.desired_values, objective.desired_values)
    np.testing.assert_allclose(constraint.error_bounds, 0.03)
    assert constraint.method == method
    assert constraint.projection_count == 12


@pytest.mark.parametrize("projection_count", [4, 7, 16])
def test_linear_polygon_is_conservative(projection_count: int) -> None:
    # At f=1/2, two real taps span the complex plane as c0 - j*c1.
    designer = FarrowDesigner(
        [2],
        FarrowCoefficientObjective(),
        FarrowResponseConstraint(
            [0.5],
            [0],
            1,
            desired_values=0,
            weights=2,
            method="linear",
            projection_count=projection_count,
        ),
    )
    # Only inspect the response constraints, excluding auxiliary L1 variables.
    constraints = list(designer.problem.constraints.values())[:projection_count]
    for theta in np.linspace(0, 2 * np.pi, 101):
        for radius, feasible in [
            (np.cos(np.pi / projection_count), True),
            (1.001, False),
        ]:
            _set_coefficients(
                designer, [[radius * np.cos(theta) / 2, -radius * np.sin(theta) / 2]]
            )
            violations = [pyo.value(c.body - c.upper) for c in constraints]
            assert (max(violations) <= 1e-12) == feasible


def test_explicit_base_delay_target() -> None:
    f = np.array([0.1, 0.6, 1])
    mu = np.array([-0.5, 0.3])
    designer = FarrowDesigner(
        [2, 1], FarrowLeastSquaresObjective(f, mu), base_delay=0.25
    )
    _set_coefficients(designer, [[0.4, 0.6], [0.2]])
    expected_target = np.exp(-1j * np.pi * f[:, None] * (0.25 + mu))
    expected = np.sum(np.abs(designer.frequency_response(f, mu) - expected_target) ** 2)
    assert designer.objective_value == pytest.approx(expected, abs=1e-12)


def test_coefficient_bounds_intersect_on_grid() -> None:
    designer = FarrowDesigner(
        [2, 1],
        FarrowLeastSquaresObjective([0], [0]),
        [
            FarrowCoefficientBoundConstraint(-1.1, 1.1),
            FarrowCoefficientBoundConstraint(-0.3, 0.6, subfilters=[1]),
        ],
        fractional_bits=[2, 1],
    )
    assert designer.problem.coefficients[0, 0].bounds == (-4, 4)
    assert designer.problem.coefficients[1, 0].bounds == (0, 1)


def test_reusing_specifications_does_not_change_models() -> None:
    objective = FarrowMinimaxObjective([0, 0.5], [-0.5, 0.5])
    dc = FarrowDCConstraint()
    first = FarrowDesigner([3, 1], objective, dc)
    second = FarrowDesigner([5, 3], objective, dc, gain=2)
    assert first.problem is not second.problem
    assert len(first.problem.coefficients) == 4
    assert len(second.problem.coefficients) == 8
    _set_coefficients(first, [[0, 1, 0], [0]])
    _set_coefficients(second, [[0, 0, 2, 0, 0], [0, 0, 0]])
    for designer in (first, second):
        np.testing.assert_allclose(designer.frequency_response([0], [-0.5, 0, 0.5]), 1)
