from itertools import product
from unittest.mock import Mock

import apytypes as apy
import numpy as np
import pyomo.environ as pyo
import pytest

from fird.constraint import ResponseErrorConstraint
from fird.designer import FIRDesigner
from fird.farrow import (
    FarrowDesigner,
    FarrowLeastSquaresObjective,
    FarrowMinimaxObjective,
)
from fird.objective import (
    ChromaticDispersionObjective,
    ResponseLeastSquaresObjective,
    ResponseMinimaxObjective,
)


def _solve(designer: FIRDesigner | FarrowDesigner) -> None:
    pyo.assert_optimal_termination(designer.solve())


@pytest.mark.parametrize("fractional_bits", [0, 2, 7])
@pytest.mark.parametrize("gain", [1, 3])
def test_fir_components_quantized_in_physical_units(
    fractional_bits: int, gain: int
) -> None:
    desired = 0.31 - 0.38j
    designer = FIRDesigner(
        0,
        ResponseLeastSquaresObjective([0], desired),
        coefficient_domain="complex",
        fractional_bits=fractional_bits,
        gain=gain,
    )
    assert designer.problem.FilterTap[0].is_integer()
    assert designer.problem.FilterTapImag[0].is_integer()
    _solve(designer)
    scale = 2**fractional_bits
    expected = (
        np.rint(gain * desired.real * scale) + 1j * np.rint(gain * desired.imag * scale)
    ) / scale
    np.testing.assert_allclose(designer.get_impulse_response(), [expected], atol=1e-6)
    np.testing.assert_allclose(
        designer.frequency_response([-1, 0, 1]), expected / gain, atol=1e-6
    )
    assert designer.objective_value == pytest.approx(
        abs(expected / gain - desired) ** 2, abs=1e-7
    )
    real, imag = designer.coefficient_components(0)
    assert pyo.value(real) + 1j * pyo.value(imag) == pytest.approx(expected, abs=1e-6)


def test_joint_integer_optimization_beats_rounding_continuous_taps() -> None:
    frequencies = np.array([-0.4, 0, 0.15])
    basis = np.exp(-1j * np.pi * frequencies[:, None] * np.arange(2))
    continuous_taps = np.full(2, 0.24 + 0.24j)
    desired = basis @ continuous_taps / 2
    weights = np.array([1, 2, 3])
    candidates = np.array(list(product(range(-2, 3), repeat=4)))
    taps = (candidates[:, :2] + 1j * candidates[:, 2:]) / 2
    costs = np.sum(
        weights[:, None] * abs(basis @ taps.T / 2 - desired[:, None]) ** 2, axis=0
    )
    rounded = (
        np.rint(continuous_taps.real * 2) / 2
        + 1j * np.rint(continuous_taps.imag * 2) / 2
    )
    assert (
        costs.min() < np.sum(weights * abs(basis @ rounded / 2 - desired) ** 2) - 1e-3
    )
    designer = FIRDesigner(
        1,
        ResponseLeastSquaresObjective(frequencies, desired, weights),
        coefficient_domain="complex",
        fractional_bits=1,
        gain=2,
    )
    for tap in range(2):
        for component in designer.coefficient_components(tap):
            designer.problem.constraints.add(pyo.inequality(-1, component, 1))
    model = designer.problem
    original = model.objective.expr
    components = set(model.component_map())

    def fail_with_factored_model(problem: pyo.ConcreteModel, *, tee: bool) -> None:
        assert problem.objective.expr is not original
        assert len(problem.objective_factorization.constraints) > 0
        raise RuntimeError("solver failed")

    failing = Mock(options={})
    failing.solve.side_effect = fail_with_factored_model
    with pytest.raises(RuntimeError, match="solver failed"):
        designer.solve(failing)
    assert model.objective.expr is original
    assert set(model.component_map()) == components
    pyo.assert_optimal_termination(designer.solve(initial_coefficients=continuous_taps))
    assert model.objective.expr is original
    assert set(model.component_map()) == components
    assert designer.objective_value == pytest.approx(costs.min(), abs=2e-6)
    result = designer.get_impulse_response()
    np.testing.assert_allclose(result.real * 2, np.rint(result.real * 2), atol=1e-6)
    np.testing.assert_allclose(result.imag * 2, np.rint(result.imag * 2), atol=1e-6)


@pytest.mark.parametrize("method", ["linear", "quadratic"])
@pytest.mark.parametrize("farrow", [False, True])
def test_integer_minimax_and_response_bounds_match_enumeration(
    method: str, farrow: bool
) -> None:
    targets = np.array([0.31 + 0.18j, 0.08 + 0.64j])
    weights = np.array([1, 2])
    candidates = np.array(
        [a + 1j * b for a, b in product(np.arange(-4, 5) / 4, repeat=2)]
    )
    feasible = abs(candidates) <= 0.6 + 1e-12
    if method == "linear":
        angles = np.arange(16) * 2 * np.pi / 16
        radius = np.cos(np.pi / 16)
        feasible = (
            np.max((candidates[:, None] * np.exp(-1j * angles)).real, axis=1)
            <= 0.6 * radius + 1e-12
        )
        errors = (candidates[:, None, None] - targets[None, :, None]) * np.exp(
            -1j * angles
        )
        costs = np.max(weights[None, :, None] * errors.real, axis=(1, 2)) / radius
    else:
        costs = np.max(weights * abs(candidates[:, None] - targets), axis=1)
    if farrow:
        objective = FarrowMinimaxObjective([0], [0, 1], targets, weights, method=method)
        bound = FarrowMinimaxObjective([0], [0], 0, method=method).to_constraint(0.6)
        designer = FarrowDesigner(
            [1], objective, bound, coefficient_domain="complex", fractional_bits=2
        )
    else:
        objective = ResponseMinimaxObjective([0, 0.5], targets, weights, method=method)
        designer = FIRDesigner(
            0,
            objective,
            ResponseErrorConstraint([0], 0, 0.6, method=method),
            coefficient_domain="complex",
            fractional_bits=2,
        )
    _solve(designer)
    assert designer.objective_value == pytest.approx(costs[feasible].min(), abs=2e-5)


@pytest.mark.parametrize("length", [3, 4])
@pytest.mark.parametrize("symmetry", ["even", "odd"])
def test_fixed_complex_symmetry_cascade_and_period(length: int, symmetry: str) -> None:
    a, b = 0.25 + 0.5j, -0.5 + 0.25j
    sign = 1 if symmetry == "even" else -1
    taps = np.array(
        [a, b, sign * b, sign * a]
        if length == 4
        else [a, b if sign == 1 else 0, sign * a]
    )
    frequencies = np.linspace(-1, 1, 13)
    cascade = np.array([1, 0.25j])
    desired = (
        np.polynomial.polynomial.polyval(np.exp(-2j * np.pi * frequencies), taps) / 3
    )
    desired *= np.polynomial.polynomial.polyval(
        np.exp(-1j * np.pi * frequencies), cascade
    )
    designer = FIRDesigner(
        length - 1,
        ResponseLeastSquaresObjective(frequencies, desired),
        coefficient_domain="complex",
        fractional_bits=2,
        symmetry=symmetry,
        gain=3,
        period=2,
        cascade_filter=cascade,
    )
    _solve(designer)
    np.testing.assert_allclose(designer.get_impulse_response(), taps, atol=1e-6)
    np.testing.assert_allclose(
        designer.get_impulse_response(apytypes=True).to_numpy(), taps, atol=1e-6
    )


@pytest.mark.parametrize("fractional_bits", [0, 3])
def test_complex_apytypes_export_preserves_components_and_width(
    fractional_bits: int,
) -> None:
    designer = FIRDesigner(
        1,
        ResponseLeastSquaresObjective([0, 0.5], 0),
        coefficient_domain="complex",
        fractional_bits=fractional_bits,
    )
    for n, (real, imag) in enumerate([(-65, 129), (17, -1)]):
        designer.problem.FilterTap[n].set_value(real)
        designer.problem.FilterTapImag[n].set_value(imag)
    exported = designer.get_impulse_response(apytypes=True)
    assert isinstance(exported, apy.APyCFixedArray)
    assert exported.frac_bits == fractional_bits
    assert exported.bits >= 9
    np.testing.assert_array_equal(
        exported.to_numpy(), np.array([-65 + 129j, 17 - 1j]) / 2**fractional_bits
    )


@pytest.mark.parametrize("fractional_bits", [2, [None, 2], [2, 1]])
def test_farrow_complex_branch_precision_and_gain(fractional_bits: object) -> None:
    frequencies, delays = np.linspace(-1, 1, 7), np.array([-0.5, 0, 0.5])
    branches = (np.array([0.5 + 0.25j, -0.25 + 0.5j]), np.array([0.5 - 0.5j]))
    target = sum(
        np.polynomial.polynomial.polyval(np.exp(-1j * np.pi * frequencies), taps)[
            :, None
        ]
        * np.exp(-1j * np.pi * frequencies[:, None] * p)
        * delays[None, :] ** p
        / 3
        for p, taps in enumerate(branches)
    )
    designer = FarrowDesigner(
        [2, 1],
        FarrowLeastSquaresObjective(frequencies, delays, target),
        coefficient_domain="complex",
        fractional_bits=fractional_bits,
        tap_offsets=[0, 1],
        gain=3,
    )
    # Make the small squared-error differences visible at solver tolerances,
    # including in the continuous branch of a mixed-precision design.
    pyo.assert_optimal_termination(designer.solve(objective_scale=1e6))
    for p, expected in enumerate(branches):
        np.testing.assert_allclose(designer.get_subfilters()[p], expected, atol=2e-5)
        for n in range(len(expected)):
            fixed = designer.fractional_bits[p] is not None
            assert designer.problem.coefficients[p, n].is_integer() == fixed
            assert designer.problem.coefficients_imag[p, n].is_integer() == fixed
    np.testing.assert_allclose(
        designer.frequency_response(frequencies, delays), target, atol=2e-5
    )


def test_analytic_dispersion_objective_with_complex_integer_taps() -> None:
    objective = ChromaticDispersionObjective(0.4, (-1, 1))
    designer = FIRDesigner(
        1, objective, coefficient_domain="complex", fractional_bits=2, gain=2
    )
    _solve(designer)
    gram, cross, constant = objective._quadratic_terms(np.arange(2))
    expected = (np.rint(cross.real * 8) + 1j * np.rint(cross.imag * 8)) / 4
    np.testing.assert_allclose(designer.get_impulse_response(), expected, atol=1e-6)
    normalized = expected / 2
    cost = (
        np.vdot(normalized, gram @ normalized).real
        - 2 * np.vdot(normalized, cross).real
        + constant
    )
    assert designer.objective_value == pytest.approx(cost, abs=1e-6)


def test_unsymmetric_real_fixed_point_response_design() -> None:
    frequencies = np.linspace(-1, 1, 7)
    taps = np.array([0.5, -0.25])
    desired = np.polynomial.polynomial.polyval(np.exp(-1j * np.pi * frequencies), taps)
    designer = FIRDesigner(
        1,
        ResponseLeastSquaresObjective(frequencies, desired),
        symmetry="none",
        fractional_bits=2,
    )
    _solve(designer)
    np.testing.assert_allclose(designer.get_impulse_response(), taps, atol=1e-6)


@pytest.mark.parametrize("fractional_bits", [-1, 1.5, True, "2"])
def test_invalid_complex_fir_precision(fractional_bits: object) -> None:
    with pytest.raises(ValueError, match="fractional_bits"):
        FIRDesigner(
            0,
            ResponseLeastSquaresObjective([0], 1j),
            coefficient_domain="complex",
            fractional_bits=fractional_bits,
        )
