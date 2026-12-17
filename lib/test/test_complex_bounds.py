"""Component endpoints checked against independent disks and FIR responses."""

import numpy as np
import pyomo.environ as pyo
import pytest
from scipy.integrate import quad

from fird import Symmetry
from fird.bound import BoundSolver, FarrowBoundSolver
from fird.constraint import ResponseErrorConstraint
from fird.farrow import FarrowMinimaxObjective
from fird.objective import ChromaticDispersionObjective


@pytest.mark.parametrize("method", ["linear", "quadratic"])
@pytest.mark.parametrize("fractional_bits", [None, 2])
def test_scalar_complex_endpoints_against_disk_and_grid(
    method: str, fractional_bits: int | None
) -> None:
    solver = BoundSolver(
        0,
        ResponseErrorConstraint(
            [0], 0.25 - 0.5j, 0.3, weights=2, method=method, projection_count=8
        ),
        coefficient_domain="complex",
        fractional_bits=fractional_bits,
        gain=2,
    )
    results = solver.solve()
    assert len(results) == 4
    assert all(pyo.check_optimal_termination(result) for result in results)
    radius = 0.3 * (np.cos(np.pi / 8) if method == "linear" else 1)
    for component, center in (("real", 0.5), ("imag", -1)):
        lower, upper = solver.get_bounds(component=component)
        expected = np.array([center - radius, center + radius])
        if fractional_bits is not None:
            expected = (
                np.array([np.ceil(expected[0] * 4), np.floor(expected[1] * 4)]) / 4
            )
        np.testing.assert_allclose([lower[0], upper[0]], expected, atol=2e-6)
        lower[:] = upper[:] = 99
        assert solver.get_bounds(component=component)[0][0] != 99
    with pytest.raises(ValueError, match="Select component"):
        solver.get_bounds()
    with pytest.raises(ValueError, match="component must"):
        solver.get_bounds(component="magnitude")


@pytest.mark.parametrize("symmetry", ["none", "even", "odd", "conjugate"])
@pytest.mark.parametrize("length", [3, 4])
@pytest.mark.parametrize("fractional_bits", [None, 3])
def test_complex_fir_bound_layout_and_symmetry(
    symmetry: str, length: int, fractional_bits: int | None
) -> None:
    taps = (np.arange(length) + 1 + 1j * (np.arange(length)[::-1] - 1)) / 4
    if symmetry == "even":
        taps = (taps + taps[::-1]) / 2
    elif symmetry == "odd":
        taps = (taps - taps[::-1]) / 2
    elif symmetry == "conjugate":
        taps = (taps + taps[::-1].conj()) / 2
    frequencies = np.linspace(-1, 1, length, endpoint=False)
    target = (
        np.polynomial.polynomial.polyval(np.exp(-1j * np.pi * frequencies), taps) / 2
    )
    solver = BoundSolver(
        length - 1,
        ResponseErrorConstraint(frequencies, target, 1e-4),
        coefficient_domain="complex",
        symmetry=symmetry,
        fractional_bits=fractional_bits,
        gain=2,
    )
    expected = taps if symmetry == "none" else taps[length // 2 :]
    assert len(solver.solve()) == 4 * len(expected)
    bounds = solver.to_bound()
    assert bounds.real.symmetry is (
        Symmetry.EVEN if symmetry == "conjugate" else Symmetry(symmetry)
    )
    assert bounds.imag.symmetry is (
        Symmetry.ODD if symmetry == "conjugate" else Symmetry(symmetry)
    )
    for component, values in (("real", expected.real), ("imag", expected.imag)):
        lower, upper = solver.get_bounds(component=component)
        assert np.all(lower <= values + 2e-6)
        assert np.all(upper >= values - 2e-6)
        assert np.max(upper - lower) < 0.001
        if fractional_bits is not None:
            np.testing.assert_allclose(lower, values, atol=1e-12)
            np.testing.assert_allclose(upper, values, atol=1e-12)


@pytest.mark.parametrize("fractional_bits", [None, 2, (None, 2)])
def test_coupled_complex_farrow_endpoints(fractional_bits: object) -> None:
    constraints = FarrowMinimaxObjective(
        [0], [0, 1], [[0.25 + 0.125j, 0.5 + 0.375j]]
    ).to_constraint(0.125)
    solver = FarrowBoundSolver(
        [1, 1],
        constraints,
        coefficient_domain="complex",
        fractional_bits=fractional_bits,
        gain=2,
    )
    assert len(solver.solve()) == 8
    for component, centers in (("real", [0.5, 0.5]), ("imag", [0.25, 0.5])):
        lower, upper = solver.get_bounds(component=component)
        np.testing.assert_allclose(
            [branch[0] for branch in lower],
            np.array(centers) - np.array([0.25, 0.5]),
            atol=2e-6,
        )
        np.testing.assert_allclose(
            [branch[0] for branch in upper],
            np.array(centers) + np.array([0.25, 0.5]),
            atol=2e-6,
        )
        lower[0][:] = 99
        assert solver.get_bounds(component=component)[0][0][0] != 99


def test_farrow_complex_branch_symmetry_and_offsets() -> None:
    solver = FarrowBoundSolver(
        [3, 2],
        coefficient_domain="complex",
        fractional_bits=[None, 2],
        symmetry=["conjugate", "odd"],
        tap_offsets=[1, 0],
        gain=3,
    )
    for (p, _), var in solver.problem.coefficients.items():
        var.setlb(-2 if p == 0 else -8)
        var.setub(2 if p == 0 else 8)
    for (p, _), var in solver.problem.coefficients_imag.items():
        var.setlb(-1 if p == 0 else -4)
        var.setub(1 if p == 0 else 4)
    assert len(solver.solve()) == 10
    real_lower, real_upper = solver.get_bounds(component="real")
    imag_lower, imag_upper = solver.get_bounds(component="imag")
    for p, length in enumerate([3, 2]):
        np.testing.assert_allclose(real_lower[p], np.full(length, -2))
        np.testing.assert_allclose(real_upper[p], np.full(length, 2))
        expected = np.full(length, -1.0)
        if p == 0:
            expected[1] = 0
        np.testing.assert_allclose(imag_lower[p], expected)
        np.testing.assert_allclose(imag_upper[p], -expected)
    assert solver.tap_offsets == (1, 0)


def test_analytic_dispersion_error_component_endpoints() -> None:
    cross = quad(lambda w: np.cos(0.4 * w * w), -np.pi, np.pi)[0] / (2 * np.pi)
    cross += 1j * quad(lambda w: np.sin(0.4 * w * w), -np.pi, np.pi)[0] / (2 * np.pi)
    solver = BoundSolver(
        0,
        ChromaticDispersionObjective(0.4).to_constraint(1 - abs(cross) ** 2 + 0.2**2),
        coefficient_domain="complex",
        gain=3,
    )
    solver.solve()
    for component, center in (("real", cross.real * 3), ("imag", cross.imag * 3)):
        lower, upper = solver.get_bounds(component=component)
        np.testing.assert_allclose(
            [lower[0], upper[0]], [center - 0.6, center + 0.6], atol=2e-5
        )


@pytest.mark.parametrize("farrow", [False, True])
def test_incomplete_imaginary_bounds_do_not_expose_partial_real_bounds(
    farrow: bool,
) -> None:
    if farrow:
        solver = FarrowBoundSolver([1], coefficient_domain="complex")
        var = solver.problem.coefficients[0, 0]
    else:
        solver = BoundSolver(0, coefficient_domain="complex")
        var = solver.problem.FilterTap[0]
    var.setlb(-1)
    var.setub(1)
    with pytest.raises(RuntimeError, match=r"minimum.*imag|minimum.*Imag"):
        solver.solve()
    assert len(solver.results) >= 2
    for component in ("real", "imag"):
        with pytest.raises(RuntimeError, match="solve"):
            solver.get_bounds(component=component)


def test_unsymmetric_real_endpoints_and_component_validation() -> None:
    solver = BoundSolver(0, ResponseErrorConstraint([0], 0.5, 0.25), symmetry="none")
    solver.solve()
    np.testing.assert_allclose(solver.get_bounds(), [[0.25], [0.75]], atol=2e-6)
    with pytest.raises(ValueError, match="imaginary component"):
        solver.get_bounds(component="imag")
    with pytest.raises(ValueError, match="requires real symmetric"):
        solver.to_bound()
