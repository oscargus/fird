"""Independent checks for shared complex taps and two-sided power designs."""

import numpy as np
import pyomo.environ as pyo
import pytest

from fird import CoefficientDomain
from fird.bound import Bound, ComplexBound
from fird.constraint import MagnitudeBoundsConstraint, ResponseErrorConstraint
from fird.designer import FIRDesigner
from fird.joint import FIRCoefficients, FIRView, JointFIRBoundSolver, JointFIRDesigner
from fird.objective import (
    MagnitudeMinimaxObjective,
    PowerLeastSquaresObjective,
    ResponseLeastSquaresObjective,
)


@pytest.mark.parametrize("bits", [None, 2])
def test_joint_decimated_bank_is_shared_in_both_components(bits: int | None) -> None:
    limits = Bound(lower=-1, upper=1)
    bank = FIRCoefficients(
        3,
        coefficient_domain=CoefficientDomain.COMPLEX,
        fractional_bits=bits,
        bounds=ComplexBound(real=limits, imag=limits),
    )
    full, decimated = FIRView(bank, gain=2), FIRView(bank.decimate(2, 1))
    expected = np.array([0.25, 0.5j, -0.75j, -0.25 + 0.5j])
    grid = np.linspace(-1, 1, 4, endpoint=False)
    z = np.exp(-1j * np.pi * grid)
    objective = full.objective(
        ResponseLeastSquaresObjective(
            grid, np.polynomial.polynomial.polyval(z, expected) / 2
        )
    )
    constraints = decimated.constraint(
        ResponseErrorConstraint(
            grid,
            np.polynomial.polynomial.polyval(z, expected[1::2]),
            1e-7,
            method="linear",
        )
    )
    designer = JointFIRDesigner(
        {"full": full, "odd": decimated}, objective, constraints
    )
    pyo.assert_optimal_termination(
        designer.solve(initial_coefficients={bank: expected})
    )
    np.testing.assert_allclose(designer.get_coefficients(bank), expected, atol=2e-5)
    np.testing.assert_allclose(
        designer.get_impulse_response("odd"), expected[1::2], atol=2e-5
    )
    np.testing.assert_allclose(
        designer.frequency_response("full", grid, normalized=True),
        np.polynomial.polynomial.polyval(z, expected) / 2,
        atol=2e-5,
    )


def test_joint_complex_bound_roundtrip() -> None:
    bank = FIRCoefficients(
        0,
        coefficient_domain="complex",
        bounds=ComplexBound(
            real=Bound(lower=-1, upper=2), imag=Bound(lower=-3, upper=-2)
        ),
    )
    view = FIRView(bank)
    solver = JointFIRBoundSolver({"v": view})
    assert all(pyo.check_optimal_termination(r) for r in solver.solve())
    with pytest.raises(ValueError, match="component"):
        solver.get_bounds()
    np.testing.assert_allclose(solver.get_bounds(component="imag")[bank], [[-3], [-2]])
    assert isinstance(solver.to_bound()[bank], ComplexBound)


def test_joint_conjugate_bank_mirrors_only_the_imaginary_component() -> None:
    bank = FIRCoefficients(
        2,
        coefficient_domain="complex",
        symmetry="conjugate",
        bounds=ComplexBound(
            real=Bound(lower=[1, 0.5], upper=[1, 0.5]),
            imag=Bound(lower=[0, -0.75], upper=[0, -0.75]),
        ),
    )
    full, pair = FIRView(bank), FIRView(bank.decimate(2))
    designer = JointFIRDesigner({"full": full, "pair": pair})
    pyo.assert_optimal_termination(designer.solve())
    np.testing.assert_array_equal(
        designer.get_impulse_response("full"), [0.5 + 0.75j, 1, 0.5 - 0.75j]
    )
    np.testing.assert_array_equal(
        designer.get_impulse_response("pair"), [0.5 + 0.75j, 0.5 - 0.75j]
    )


@pytest.mark.parametrize("use_minimax", [False, True])
@pytest.mark.parametrize("phase", ["unrestricted", "minimum"])
def test_asymmetric_magnitude_recovery(use_minimax: bool, phase: str) -> None:
    taps = np.array([1, 0.25 + 0.5j])
    grid = np.linspace(-1, 1, 16, endpoint=False)
    magnitude = abs(np.polynomial.polynomial.polyval(np.exp(-1j * np.pi * grid), taps))
    spec = (
        MagnitudeMinimaxObjective(grid, magnitude)
        if use_minimax
        else PowerLeastSquaresObjective(grid, magnitude**2)
    )
    designer = FIRDesigner(
        1,
        spec,
        coefficient_domain=CoefficientDomain.COMPLEX,
        symmetry="none",
        phase=phase,
        gain=2,
    )
    assert designer.coefficient_domain is CoefficientDomain.COMPLEX
    pyo.assert_optimal_termination(designer.solve(initial_coefficients=2 * taps))
    result = designer.get_impulse_response() / 2
    test_grid = np.exp(-1j * np.pi * np.linspace(-1, 1, 1001))
    np.testing.assert_allclose(
        abs(np.polynomial.polynomial.polyval(test_grid, result)),
        abs(np.polynomial.polynomial.polyval(test_grid, taps)),
        atol=3e-6,
    )
    if phase == "minimum":
        assert np.all(np.abs(np.roots(result)) < 1)


@pytest.mark.parametrize("phase", ["unrestricted", "minimum"])
def test_linked_complex_magnitude_grid(phase: str) -> None:
    taps = np.array([1 + 0.5j, 0.25 + 0.25j, -0.25j])
    grid = np.array([-0.5, 0.5])
    magnitude = abs(np.polynomial.polynomial.polyval(np.exp(-1j * np.pi * grid), taps))
    bounds = ComplexBound(
        real=Bound(lower=taps.real, upper=taps.real),
        imag=Bound(lower=taps.imag, upper=taps.imag),
    )
    designer = FIRDesigner(
        len(taps) - 1,
        PowerLeastSquaresObjective(grid, magnitude**2),
        MagnitudeBoundsConstraint(grid, lower=magnitude - 1e-5, upper=magnitude + 1e-5),
        coefficient_domain="complex",
        symmetry="none",
        phase=phase,
        fractional_bits=2,
        bounds=bounds,
    )
    pyo.assert_optimal_termination(designer.solve(initial_coefficients=taps))
    np.testing.assert_array_equal(designer.get_impulse_response(), taps)
    np.testing.assert_array_equal(
        designer.get_impulse_response(apytypes=True).to_numpy(), taps
    )
    assert designer.objective_value == pytest.approx(0, abs=1e-10)


def test_linked_grid_asymmetric_optimum_matches_enumeration() -> None:
    grid = np.array([-0.5, 0.5])
    z = np.exp(-1j * np.pi * grid)
    target_power = np.array([0.2, 1.8])
    bounds = ComplexBound(
        real=Bound(lower=[1, 0], upper=[1, 0]), imag=Bound(lower=[0, -1], upper=[0, 1])
    )
    designer = FIRDesigner(
        1,
        PowerLeastSquaresObjective(grid, target_power),
        symmetry="none",
        phase="unrestricted",
        coefficient_domain="complex",
        fractional_bits=2,
        bounds=bounds,
    )
    candidates = np.arange(-4, 5) / 4
    costs = np.sum(
        (abs(1 + 1j * candidates[:, None] * z) ** 2 - target_power) ** 2, axis=1
    )
    pyo.assert_optimal_termination(designer.solve())
    np.testing.assert_array_equal(
        designer.get_impulse_response(), [1, 1j * candidates[costs.argmin()]]
    )
    assert designer.objective_value == pytest.approx(costs.min())
