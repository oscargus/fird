from unittest.mock import Mock

import numpy as np
import pyomo.environ as pyo
import pytest

from fird import Norm
from fird.bound import FarrowBound, FarrowComplexBound
from fird.designer import FarrowDesigner
from fird.farrow import (
    FarrowCoefficientConstraint,
    FarrowCoefficientObjective,
    FarrowDCConstraint,
    FarrowFixedCoefficientConstraint,
    FarrowLeastSquaresObjective,
    FarrowMinimaxConstraint,
    FarrowMinimaxObjective,
    FarrowSPTTermConstraint,
    FarrowSPTTermObjective,
    FarrowStopbandEnergyObjective,
    FarrowUniformMinimaxConstraint,
    FarrowUniformMinimaxObjective,
)
from fird.objective import LinearObjective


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
        fractional_bits=fractional_bits,
        gain=2,
        bounds=FarrowBound(lower=-2, upper=2),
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


def test_complex_repeated_solve_restores_objective(scip: str) -> None:
    bounds = FarrowBound(lower=-3, upper=3)
    designer = FarrowDesigner(
        [3],
        FarrowLeastSquaresObjective([0], [0], 0),
        coefficient_domain="complex",
        fractional_bits=0,
        bounds=FarrowComplexBound(real=bounds, imag=bounds),
    )
    model = designer.problem
    original = model.objective.expr
    components = set(model.component_map())
    solver = pyo.SolverFactory(scip)
    for fixed_value in (1, 2):
        model.coefficients[0, 0].fix(fixed_value)
        pyo.assert_optimal_termination(designer.solve(solver))
        assert model.objective.expr is original
        assert set(model.component_map()) == components
        np.testing.assert_allclose(designer.frequency_response([0], [0]), 0, atol=1e-8)
        assert designer.objective_value == pytest.approx(0, abs=1e-8)

    def fail_with_factored_model(problem: pyo.ConcreteModel, *, tee: bool) -> None:
        assert problem.objective.expr is not original
        assert len(problem.objective_factorization.constraints) > 0
        raise RuntimeError("solver failed")

    failing = Mock(options={})
    failing.solve.side_effect = fail_with_factored_model
    with pytest.raises(RuntimeError, match="solver failed"):
        designer.solve(failing, objective_scale=2, constraint_scale=3)
    assert model.objective.expr is original
    assert set(model.component_map()) == components


@pytest.mark.parametrize("as_constraint", [False, True])
def test_default_errors_keep_design_samples(as_constraint: bool) -> None:
    spec = FarrowMinimaxObjective([0, 0.5], [0], [[1], [2j]], weights=[[2], [3]])
    if as_constraint:
        spec = spec.to_constraint(10)
        designer = FarrowDesigner([2, 1], FarrowCoefficientObjective("l2"), spec)
    else:
        designer = FarrowDesigner([2, 1], spec)
    _set_coefficients(designer, [[0, 1], [1]])
    spec.desired_values[:] = 0
    spec.weights[:] = 5
    spec.frequencies[:] = 0.25
    spec.delays[:] = 1
    np.testing.assert_allclose(designer.response_error(weighted=True), [[0], [-9j]])
    np.testing.assert_allclose(designer.response_error(target=2), [[-1], [-2 - 1j]])
    np.testing.assert_allclose(
        designer.response_error(spec=spec, weighted=True),
        5 * (1 + np.exp(-0.25j * np.pi)),
    )


def test_callable_reporting_reuses_the_model_samples() -> None:
    target = Mock(return_value=1)
    designer = FarrowDesigner([1], FarrowLeastSquaresObjective([0, 0.5], [0], target))
    _set_coefficients(designer, [[1]])
    target.return_value = 2
    np.testing.assert_allclose(designer.response_error(), 0)
    np.testing.assert_allclose(designer.response_error([0.5]), 0)
    assert target.call_count == 1
    np.testing.assert_allclose(designer.response_error([0.25, 0.5]), [[-1], [0]])


def test_default_errors_keep_design_base_delay() -> None:
    designer = FarrowDesigner([2], FarrowLeastSquaresObjective([0.5], [0]))
    _set_coefficients(designer, [[0, 0]])
    designer.base_delay = 1
    np.testing.assert_allclose(designer.response_error(), -np.exp(-0.25j * np.pi))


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


def test_complex_response_without_model_basis(monkeypatch: pytest.MonkeyPatch) -> None:
    designer = FarrowDesigner(
        [2, 1],
        FarrowLeastSquaresObjective([0], [0]),
        coefficient_domain="complex",
        tap_offsets=[1, 3],
        gain=2,
    )
    taps = (np.array([1j, 2 - 1j]), np.array([-3 + 2j]))
    for p, branch in enumerate(taps):
        for n, value in enumerate(branch):
            designer.problem.coefficients[p, n].set_value(value.real)
            designer.problem.coefficients_imag[p, n].set_value(value.imag)
    monkeypatch.setattr(designer, "_basis", Mock(side_effect=AssertionError))
    f = np.linspace(-1, 1, 31)
    delays = np.array([0.75, -0.5, 0])
    expected = (
        sum(
            value
            * np.exp(-1j * np.pi * f[:, None] * (designer.tap_offsets[p] + n))
            * delays**p
            for p, branch in enumerate(taps)
            for n, value in enumerate(branch)
        )
        / 2
    )
    np.testing.assert_allclose(
        designer.frequency_response(f, delays), expected, atol=1e-14
    )


@pytest.mark.parametrize("method", ["quadratic", "linear"])
def test_response_bounds_and_complex_target(method: str, scip: str) -> None:
    objective = FarrowMinimaxObjective([0, 0.3, 0.6], [-0.5, 0, 0.5], method=method)
    designer = FarrowDesigner(
        [5, 3, 3],
        objective,
        [FarrowDCConstraint()],
        tap_offsets=[0, 1, 1],
        symmetry="alternating",
        bounds=FarrowBound(lower=-2, upper=2),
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
        ],
        symmetry="alternating",
        bounds=FarrowBound(lower=[-0.2, -0.3], upper=[0.8, 0.3]),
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
            FarrowMinimaxConstraint(
                [0, 0.25, 0.5, 1],
                [0],
                0.05,
                (
                    base_target := np.exp(-1j * np.pi * np.array([0, 0.25, 0.5, 1]))[
                        :, None
                    ]
                ),
            )
        ],
        bounds=FarrowBound(lower=-2, upper=2),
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
        [complexity.to_constraint(0)],
        bounds=FarrowBound(subfilters=[1], lower=-2, upper=2),
    )
    assert pyo.check_optimal_termination(designer.solve())
    np.testing.assert_allclose(designer.get_subfilters()[1], [0, 0], atol=1e-5)


def test_energy_minimization_with_passband_bound(scip: str) -> None:
    designer = FarrowDesigner(
        [7, 5, 3],
        FarrowStopbandEnergyObjective([0.75, 1]),
        [
            FarrowMinimaxConstraint(np.linspace(0, 0.3, 11), [-0.5, 0, 0.5], 0.08),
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
        (FarrowMinimaxObjective([0], [0], method="linear"), None, 3, "scip_direct"),
        (FarrowLeastSquaresObjective([0], [0]), None, None, "highs"),
        (FarrowLeastSquaresObjective([0], [0]), None, 3, "scip_direct"),
        (
            FarrowCoefficientObjective(),
            FarrowMinimaxConstraint([0], [0], 0.1),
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
    assert solver.options == {}
    solver.solve.assert_called_once_with(designer.problem, tee=False)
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
        {"frequencies": np.array([0.2j])},
        {"delays": [[0]]},
        {"delays": np.array([1j])},
        {"delays": [np.nan]},
        {"desired_values": np.inf},
        {"desired_values": [1, 2, 3]},
        {"weights": 0},
        {"weights": -1},
        {"weights": np.array([2 + 3j])},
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
    with pytest.raises(ValueError, match="error_bounds must be real"):
        FarrowMinimaxConstraint([0], [0], np.array([1 + 1j]))
    with pytest.raises(ValueError, match="weights must be real"):
        FarrowStopbandEnergyObjective([0, 1], weights=np.array([1 + 1j]))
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
            [1], objective, fractional_bits=2, bounds=FarrowBound(lower=0.1, upper=0.2)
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
        FarrowMinimaxConstraint([0], [0], -1)
    with pytest.raises(ValueError, match="norm"):
        FarrowCoefficientConstraint(2, "bad")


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
        FarrowMinimaxConstraint(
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
        bounds=FarrowBound(lower=-1.1, upper=1.1),
        fractional_bits=[2, 1],
    )
    FarrowBound(lower=-0.3, upper=0.6, subfilters=[1]).apply_to(
        designer.problem.coefficients, designer.fractional_bits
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


def test_mixed_grid_partial_start() -> None:
    designer = FarrowDesigner(
        [3, 2],
        FarrowMinimaxObjective([0], [0, 1], method="linear"),
        coefficient_domain="complex",
        symmetry=["conjugate", "odd"],
        fractional_bits=[2, None],
        tap_offsets=[1, 0],
        gain=2,
    )
    model = designer.problem
    model.coefficients[0, 2].setub(2)
    model.coefficients_imag[0, 0].fix(1)
    solver = Mock()
    solver.warm_start_capable.return_value = True
    designer.solve(
        solver, initial_coefficients=[[1 + 2j, 0.375 + 3j, 1 - 2j], [0.3j, 0.1j]]
    )
    first, second = designer.get_subfilters()
    np.testing.assert_allclose(first, [0.5 + 0.25j, 0.5, 0.5 - 0.25j])
    np.testing.assert_allclose(second, [0.1j, -0.1j])
    assert solver.solve.call_args.kwargs["warmstart"]
    with pytest.raises(ValueError, match="one array"):
        designer.solve(initial_coefficients=[first])
    with pytest.raises(ValueError, match="finite numeric taps"):
        designer.solve(initial_coefficients=[np.zeros(3), [np.nan, 0]])
    np.testing.assert_array_equal(designer.get_subfilters()[0], first)


def test_continuous_subfilters_seed_fixed_point_with_reused_solver() -> None:
    objective = FarrowMinimaxObjective([0], [0, 1], [[0.2, 0.8]], method="linear")
    solver = pyo.SolverFactory("highs")
    continuous = FarrowDesigner([1, 1], objective)
    pyo.assert_optimal_termination(continuous.solve(solver))
    fixed = FarrowDesigner([1, 1], objective, fractional_bits=[2, 3])
    pyo.assert_optimal_termination(
        fixed.solve(solver, initial_coefficients=continuous.get_subfilters())
    )
    warm_cost = fixed.objective_value
    pyo.assert_optimal_termination(fixed.solve())
    assert fixed.objective_value == pytest.approx(warm_cost)


@pytest.mark.parametrize("symmetry", ["odd", "even", "conjugate", None])
@pytest.mark.parametrize("length", [4, 5])
def test_mirrored_sparsity_indicators(symmetry: str | None, length: int) -> None:
    objective = FarrowCoefficientObjective("nonzero")
    designer = FarrowDesigner(
        [length],
        objective,
        objective.to_constraint(length),
        symmetry=[symmetry],
        bounds=FarrowBound(lower=-1, upper=1),
    )
    indicators = designer.problem.nonzero_coefficients
    start = length // 2 if symmetry is not None else 0
    assert set(indicators) == {(0, n) for n in range(start, length)}
    designer.problem.coefficients[0, 0].fix(1)
    center_active = length % 2 and symmetry != "odd"
    if center_active:
        designer.problem.coefficients[0, length // 2].fix(1)
    pyo.assert_optimal_termination(designer.solve())
    expected = (1 if symmetry is None else 2) + center_active
    assert designer.objective_value == pytest.approx(expected)


@pytest.mark.parametrize(
    ("offsets", "expected"), [(None, (1, 0, 2)), ([0, 0, 0], (0, 0, 0))]
)
def test_default_offsets_center_on_longest_branch(
    offsets: list[int] | None, expected: tuple[int, ...]
) -> None:
    designer = FarrowDesigner(
        [5, 8, 4], FarrowMinimaxObjective([0], [0]), tap_offsets=offsets
    )
    assert designer.tap_offsets == expected
    assert designer.base_delay == 3.5


@pytest.mark.parametrize(
    ("frequency_bounds", "delay_bounds", "frequency_endpoints", "delay_endpoints"),
    [
        (0.6, [0.2], [0, 0.6], [-0.2, 0.2]),
        ([-0.8], 0, [-0.8, 0], [0, 0]),
        ([-0.7, 0.2], [-0.1, 0.4], [-0.7, 0.2], [-0.1, 0.4]),
    ],
)
def test_farrow_uniform_specifications(
    frequency_bounds: object,
    delay_bounds: object,
    frequency_endpoints: list,
    delay_endpoints: list,
) -> None:
    options = {
        "delay_bounds": delay_bounds,
        "frequency_points": 5,
        "delay_points": 3,
        "method": "linear",
        "projection_count": 8,
        "weights": [1, 2, 3],
    }
    objective = FarrowUniformMinimaxObjective(frequency_bounds, **options)
    constraint = FarrowUniformMinimaxConstraint(frequency_bounds, 0.2, **options)
    converted = objective.to_constraint(0.2)
    assert isinstance(converted, FarrowUniformMinimaxConstraint)
    for spec in (objective, constraint, converted):
        np.testing.assert_allclose(
            spec.frequencies, np.linspace(*frequency_endpoints, 5)
        )
        np.testing.assert_allclose(spec.delays, np.linspace(*delay_endpoints, 3))
        assert spec.method == "linear"
        assert spec.projection_count == 8
    converted.frequency_points = 7
    assert objective.frequency_points == 5
    default = FarrowUniformMinimaxObjective(1, frequency_points=2, delay_points=3)
    np.testing.assert_array_equal(default.delays, [-0.5, 0, 0.5])


@pytest.mark.parametrize(
    "overrides",
    [
        {"delay_bounds": -1},
        {"frequency_bounds": [0.5, 0.1]},
        {"frequency_bounds": [0, 2]},
        {"delay_bounds": [0, 1, 2]},
        {"delay_bounds": np.nan},
        {"frequency_points": 0},
        {"delay_points": 1.5},
    ],
)
def test_invalid_farrow_uniform_grid(overrides: dict) -> None:
    options = {"frequency_bounds": 0.5, "frequency_points": 3, "delay_points": 3}
    with pytest.raises(ValueError, match=next(iter(overrides))):
        FarrowUniformMinimaxObjective(**(options | overrides))


def test_edit_uniform_farrow_grid() -> None:
    constraint = FarrowUniformMinimaxConstraint(
        0.6, 0.1, frequency_points=1, delay_points=3, weights=[1, 2, 1]
    )
    constraint.frequency_points = 5
    np.testing.assert_allclose(constraint.frequencies, np.linspace(0, 0.6, 5))
    constraint.frequency_bounds = [-0.5, 0.75]
    constraint.delay_bounds = 0.25
    np.testing.assert_allclose(constraint.delays, [-0.25, 0, 0.25])
    np.testing.assert_allclose(constraint.frequencies, np.linspace(-0.5, 0.75, 5))
    assert constraint.error_bounds.shape == (5, 3)
    with pytest.raises(ValueError, match="weights varies"):
        constraint.delay_points = 7
    assert constraint.delay_points == 3


def test_farrow_fixed_coefficient_must_respect_symmetry_and_prior_fix() -> None:
    objective = FarrowLeastSquaresObjective([0, 0.4], [0])
    with pytest.raises(
        ValueError, match="antisymmetric center coefficient must be zero"
    ):
        FarrowDesigner(
            [3],
            objective,
            FarrowFixedCoefficientConstraint(0, 1, 0.5),
            symmetry=["odd"],
        )
    with pytest.raises(ValueError, match="conflicts with its bounds or fixed value"):
        FarrowDesigner(
            [3],
            objective,
            [
                FarrowFixedCoefficientConstraint(0, 0, 0.25),
                FarrowFixedCoefficientConstraint(0, 2, 0.5),
            ],
            symmetry=["even"],
        )


def test_farrow_rejects_nonfinite_branch_targets() -> None:
    with pytest.raises(ValueError, match="DC gain must be finite"):
        FarrowDCConstraint(np.nan)
    with pytest.raises(ValueError, match="value must be finite"):
        FarrowFixedCoefficientConstraint(0, 1, np.nan)


def test_farrow_energy_requires_delay_pair_and_active_band() -> None:
    with pytest.raises(
        ValueError, match="delay_bounds must contain two increasing endpoints"
    ):
        FarrowStopbandEnergyObjective([0.7, 1], delay_bounds=[-0.5])
    with pytest.raises(ValueError, match="with a positive weight"):
        FarrowStopbandEnergyObjective([0.7, 1], weights=[0])


@pytest.mark.parametrize("norm", [Norm.L1, Norm.L2, Norm.NONZERO])
def test_coefficient_norm_inputs_and_conversions(norm: Norm) -> None:
    assert not isinstance(norm, str)
    for mode in (norm, norm.value):
        objective = FarrowCoefficientObjective(mode)
        constraint = FarrowCoefficientConstraint(2, mode)
        assert objective.norm is norm
        assert constraint.norm is norm
        assert objective.to_constraint(2).norm is norm
        assert constraint.to_objective().norm is norm


def test_l0_is_nonzero_alias() -> None:
    assert Norm.L0 is Norm.NONZERO
    assert Norm.L0.value == "nonzero"
    objective = FarrowCoefficientObjective(Norm.L0, count_mode="separate")
    constraint = objective.to_constraint(2)
    assert constraint.norm is Norm.NONZERO
    assert constraint.to_objective().norm is Norm.L0
    assert constraint.count_mode == "separate"


def test_default_coefficient_norm() -> None:
    assert FarrowCoefficientObjective().norm is Norm.L1
    assert FarrowCoefficientConstraint(2).norm is Norm.L1


def test_farrow_tap_norm_and_count_mode_are_compatible() -> None:
    with pytest.raises(ValueError, match="norm must be"):
        FarrowCoefficientObjective("linf")
    with pytest.raises(ValueError, match="separate counting requires norm='nonzero'"):
        FarrowCoefficientObjective("l2", count_mode="separate")
    with pytest.raises(ValueError, match="separate counting requires norm='nonzero'"):
        FarrowCoefficientConstraint(1, Norm.L2, count_mode="separate")


def test_farrow_requires_delay_origin_for_implicit_target() -> None:
    objective = FarrowLeastSquaresObjective([0, 0.5], [-0.5, 0.5])
    with pytest.raises(ValueError, match="default target requires a finite base_delay"):
        objective.target_response([0.25], [0])


def test_farrow_response_evaluation_rejects_invalid_coordinates() -> None:
    designer = FarrowDesigner([3], FarrowLeastSquaresObjective([0, 0.5], [-0.5, 0.5]))
    with pytest.raises(ValueError, match="delay must be finite"):
        designer.get_impulse_response(np.nan)
    with pytest.raises(ValueError, match="frequencies must be between -1 and 1"):
        designer.frequency_response([0.5, 1.1], [0])


def test_farrow_cost_and_budget_must_select_existing_branches() -> None:
    with pytest.raises(ValueError, match="subfilter index is out of range"):
        FarrowDesigner([3, 2], FarrowCoefficientObjective(subfilters=[1, 2]))
    with pytest.raises(ValueError, match="supply max_terms or per_coefficient_terms"):
        FarrowSPTTermConstraint()
    with pytest.raises(
        ValueError, match="imaginary SPT terms require complex coefficients"
    ):
        FarrowDesigner([3], FarrowSPTTermObjective(component="imag"), fractional_bits=4)


def test_farrow_complex_hardware_cost_unavailable() -> None:
    designer = FarrowDesigner(
        [3], FarrowLeastSquaresObjective([0], [0]), coefficient_domain="complex"
    )
    with pytest.raises(
        ValueError, match="Hardware costs are not defined for complex taps"
    ):
        designer.hardware_cost_breakdown()


def test_farrow_target_cannot_return_nonfinite_delays() -> None:
    objective = FarrowLeastSquaresObjective(
        [0], [0], desired_values=lambda f, mu: np.where(mu > 0.5, np.nan, 1)
    )
    with pytest.raises(ValueError, match="desired_values must be finite"):
        objective.target_response([0], [0.6])


def test_farrow_complex_design_rejects_incompatible_branch_spec() -> None:
    with pytest.raises(ValueError, match="complex design requires sampled response"):
        FarrowDesigner(
            [3],
            FarrowLeastSquaresObjective([0], [0]),
            FarrowDCConstraint(),
            coefficient_domain="complex",
        )


def test_farrow_coefficient_only_design_has_no_default_delays() -> None:
    designer = FarrowDesigner([1], FarrowCoefficientObjective())
    with pytest.raises(
        ValueError, match="Supply delays: there is no design delay grid"
    ):
        designer.response_error([0], target=1)
    with pytest.raises(
        ValueError, match="Supply delays: there is no unique design delay grid"
    ):
        designer.plot_frequency_response(Mock(), [0])


def test_farrow_requires_coefficient_domain_not_precision() -> None:
    with pytest.raises(ValueError, match="coefficient_domain must be"):
        FarrowDesigner([2], FarrowCoefficientObjective(), coefficient_domain="fixed")


def test_farrow_error_evaluation_cannot_leave_design_delay_interval() -> None:
    spec = FarrowUniformMinimaxObjective(
        frequency_bounds=0.8, delay_bounds=0.5, frequency_points=3, delay_points=2
    )
    designer = FarrowDesigner([3], spec)
    with pytest.raises(
        ValueError, match="Requested delays fall outside the specification range"
    ):
        designer.response_error([0.25], delays=[0.6])


def test_farrow_does_not_interpret_signed_amplitude_as_complex_target() -> None:
    designer = FarrowDesigner([3], FarrowLeastSquaresObjective([0], [0]))
    spec = LinearObjective([0], [1], [1])
    with pytest.raises(
        ValueError, match="Signed amplitude requires a linear-phase FIR output"
    ):
        designer.response_error([0], target=1, spec=spec, delays=[0])


@pytest.mark.parametrize("field", ["desired_values", "weights", "error_bounds"])
def test_farrow_mask_missing_one_delay_column(field: str) -> None:
    frequencies = np.array([0, 0.25, 0.5, 0.75])
    delays = np.array([-0.5, 0, 0.5])
    target = np.exp(-1j * np.pi * frequencies[:, None] * (2 + delays))
    samples = {
        "desired_values": target,
        "error_bounds": np.full(target.shape, 0.01),
        "weights": np.ones(target.shape),
    }
    samples[field] = samples[field][:, :-1]
    with pytest.raises(ValueError, match=f"{field} must broadcast"):
        FarrowMinimaxConstraint(frequencies, delays, **samples)
