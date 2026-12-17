"""Physical tap energy, L2 radii, and conversions across designers."""

from itertools import product

import numpy as np
import pyomo.environ as pyo
import pytest

from fird import Norm
from fird.bound import Bound
from fird.constraint import (
    L2CoefficientsConstraint,
    LinearConstraint,
    MagnitudeBoundsConstraint,
)
from fird.designer import FIRDesigner
from fird.farrow import (
    FarrowCoefficientConstraint,
    FarrowCoefficientObjective,
    FarrowDesigner,
    FarrowLeastSquaresObjective,
)
from fird.joint import FIRCoefficients, FIRView, JointFIRDesigner
from fird.objective import (
    L2CoefficientsObjective,
    MinimaxObjective,
    PowerLeastSquaresObjective,
    ResponseLeastSquaresObjective,
)


@pytest.mark.parametrize("domain", ["real", "complex"])
@pytest.mark.parametrize("symmetry", ["none", "even", "odd", "conjugate"])
@pytest.mark.parametrize("order", [0, 3, 4])
@pytest.mark.parametrize("bits", [None, 2])
@pytest.mark.parametrize("whole_filter", [False, True])
def test_fir_physical_energy(
    domain: str, symmetry: str, order: int, bits: int | None, whole_filter: bool
) -> None:
    designer = FIRDesigner(
        order,
        L2CoefficientsObjective(whole_filter=whole_filter),
        coefficient_domain=domain,
        symmetry=symmetry,
        fractional_bits=bits,
        gain=3,
        period=2,
        cascade_filter=[2],
    )
    scale = 2 ** (bits or 0)
    independent = []
    for i, var in designer.problem.FilterTap.items():
        if not var.fixed:
            var.fix(i + 1)
        imag = 0
        if domain == "complex":
            imag = designer.problem.FilterTapImag[i]
            if not imag.fixed:
                imag.fix(2 - i)
        independent.append((pyo.value(var) + 1j * pyo.value(imag)) / scale)
    pyo.assert_optimal_termination(designer.solve())
    taps = designer.get_impulse_response() if whole_filter else independent
    assert designer.objective_value == pytest.approx(np.sum(np.abs(taps) ** 2))


@pytest.mark.parametrize("domain", ["real", "complex"])
def test_regularized_solution_matches_normal_equations(domain: str) -> None:
    frequencies = np.array([-0.8, -0.3, 0.1, 0.5, 0.9])
    basis = np.exp(-1j * np.pi * frequencies[:, None] * np.arange(3))
    desired = np.array([0.2j, 0.5, 1 + 0.3j, 0.6j, -0.3])
    weights = np.arange(1, 6)
    gain, penalty = 3, 0.4
    gram = basis.conj().T @ (weights[:, None] * basis) / gain**2
    rhs = basis.conj().T @ (weights * desired) / gain
    if domain == "real":
        gram, rhs = gram.real, rhs.real
    expected = np.linalg.solve(gram + penalty * np.eye(3), rhs)
    designer = FIRDesigner(
        2,
        ResponseLeastSquaresObjective(frequencies, desired, weights)
        + penalty * L2CoefficientsObjective(),
        coefficient_domain=domain,
        symmetry="none",
        gain=gain,
    )
    pyo.assert_optimal_termination(designer.solve())
    np.testing.assert_allclose(designer.get_impulse_response(), expected, atol=2e-6)
    assert designer.objective_value == pytest.approx(
        np.sum(weights * abs(basis @ expected / gain - desired) ** 2)
        + penalty * np.sum(abs(expected) ** 2)
    )


@pytest.mark.parametrize("bits", [None, 2])
@pytest.mark.parametrize("farrow", [False, True])
def test_complex_radius_and_integer_optimum(bits: int | None, farrow: bool) -> None:
    target, radius = 0.8 + 0.6j, 0.6
    if farrow:
        designer = FarrowDesigner(
            [1],
            FarrowLeastSquaresObjective([0], [0], target),
            FarrowCoefficientConstraint(radius, "l2"),
            coefficient_domain="complex",
            fractional_bits=bits,
        )
    else:
        designer = FIRDesigner(
            0,
            ResponseLeastSquaresObjective([0], target),
            L2CoefficientsConstraint(radius),
            coefficient_domain="complex",
            fractional_bits=bits,
        )
    solver = pyo.SolverFactory("scip_direct")
    solver.options["numerics/feastol"] = 1e-10
    pyo.assert_optimal_termination(designer.solve(solver))
    result = (
        designer.get_subfilters()[0][0]
        if farrow
        else designer.get_impulse_response()[0]
    )
    if bits is None:
        expected = radius * target / abs(target)
    else:
        candidates = np.array(
            [a + 1j * b for a, b in product(np.arange(-4, 5) / 4, repeat=2)]
        )
        feasible = candidates[abs(candidates) <= radius]
        expected = feasible[np.argmin(abs(feasible - target))]
    assert result == pytest.approx(expected, abs=3e-5)
    assert abs(result) <= radius + 1e-6


@pytest.mark.parametrize("domain", ["real", "complex"])
@pytest.mark.parametrize("symmetry", [None, "even", "odd", "conjugate"])
def test_farrow_selected_mixed_precision_energy(
    domain: str, symmetry: str | None
) -> None:
    objective = FarrowCoefficientObjective("l2", subfilters=[0, 2])
    designer = FarrowDesigner(
        [3, 2, 4],
        objective,
        coefficient_domain=domain,
        symmetry=[symmetry] * 3,
        fractional_bits=[2, None, 1],
        gain=3,
        tap_offsets=[1, 0, 2],
    )
    # Equalities already impose branch symmetry. A single physical constraint
    # forces nonzero selected energy, independently of response normalization.
    real, imag = designer.coefficient_components(0, 0)
    designer.problem.constraints.add(real == 0.5)
    if domain == "complex":
        designer.problem.constraints.add(imag == 0.25)
    # Give the unselected branch a feasible nonzero value. It must not enter
    # the energy and must remain readable even when the solver omits it.
    for n in range(2):
        designer.problem.coefficients[1, n].fix(
            -0.75 if symmetry == "odd" and n == 1 else 0.75
        )
        if domain == "complex":
            designer.problem.coefficients_imag[1, n].fix(
                -0.5 if symmetry in ("odd", "conjugate") and n == 1 else 0.5
            )
    pyo.assert_optimal_termination(designer.solve())
    branches = designer.get_subfilters()
    expected = sum(np.sum(abs(branches[p]) ** 2) for p in [0, 2])
    assert designer.objective_value == pytest.approx(expected, abs=1e-7)
    constraint = objective.to_constraint(np.sqrt(expected))
    assert constraint.norm is Norm.L2
    assert constraint.to_objective().subfilters == [0, 2]


@pytest.mark.parametrize("scope", ["bank", "view", "expression"])
@pytest.mark.parametrize("bits", [None, 2])
def test_joint_energy_and_radius(scope: str, bits: int | None) -> None:
    bank = FIRCoefficients(2, fractional_bits=bits, bounds=Bound(lower=-2, upper=2))
    view = FIRView(bank)
    target = bank if scope == "bank" else view if scope == "view" else view + view
    cost = L2CoefficientsObjective(whole_filter=True)
    budget = target.constraint(cost.to_constraint(1))
    designer = JointFIRDesigner(
        {"base": view, "target": target} if scope == "expression" else {"base": view},
        target.objective(cost),
        [budget],
    )
    # Force the base center tap, so energy is nonzero and scope matters.
    local = designer.problem._joint_contexts[bank]
    designer.problem.constraints.add(local._coefficients[0] == 0.25 * 2 ** (bits or 0))
    pyo.assert_optimal_termination(designer.solve())
    assert designer.objective_value == pytest.approx(
        0.25 if scope == "expression" else 0.0625
    )
    assert budget.to_objective() is not None


@pytest.mark.parametrize("whole_filter", [False, True])
def test_conversion_and_validation(whole_filter: bool) -> None:
    objective = L2CoefficientsObjective(whole_filter=whole_filter)
    constraint = objective.to_constraint(2)
    assert constraint._l2bound == 2
    assert constraint.whole_filter is whole_filter
    assert constraint.to_objective().whole_filter is whole_filter
    assert L2CoefficientsObjective().whole_filter is True
    assert L2CoefficientsConstraint(2).whole_filter is True
    for invalid in [-1, np.nan, np.inf, 1e200]:
        with pytest.raises(ValueError, match=r"finite|nonnegative"):
            objective.to_constraint(invalid)
        with pytest.raises(ValueError, match=r"finite|nonnegative"):
            FarrowCoefficientObjective("l2").to_constraint(invalid)
    for invalid in [None, 1, "full"]:
        with pytest.raises(TypeError, match="whole_filter"):
            L2CoefficientsObjective(whole_filter=invalid)
        with pytest.raises(TypeError, match="whole_filter"):
            L2CoefficientsConstraint(1, whole_filter=invalid)


def test_nested_minimax_uses_energy_units() -> None:
    designer = FIRDesigner(
        0,
        MinimaxObjective(
            [4 * L2CoefficientsObjective(), ResponseLeastSquaresObjective([0], 1)]
        ),
        symmetry="none",
    )
    pyo.assert_optimal_termination(designer.solve())
    assert designer.get_impulse_response()[0] == pytest.approx(1 / 3, abs=2e-5)
    assert designer.objective_value == pytest.approx(4 / 9, abs=2e-6)


def test_adaptive_gain_uses_physical_tap_energy() -> None:
    designer = FIRDesigner(
        2,
        L2CoefficientsObjective(),
        [LinearConstraint([0], [1], [0]), L2CoefficientsConstraint(1.5)],
        fractional_bits=0,
        gain=3,
        unity_gain=False,
    )
    pyo.assert_optimal_termination(designer.solve())
    np.testing.assert_array_equal(designer.get_impulse_response(), [1, 0, 1])
    assert designer.gain == pytest.approx(2)
    assert designer.objective_value == pytest.approx(2)


@pytest.mark.parametrize("formulation", ["autocorrelation", "taps"])
@pytest.mark.parametrize("phase", ["unrestricted", "minimum"])
def test_magnitude_design_energy(formulation: str, phase: str) -> None:
    objective = L2CoefficientsObjective()
    designer = FIRDesigner(
        1,
        objective,
        [
            MagnitudeBoundsConstraint([0], lower=0.5, upper=1),
            objective.to_constraint(2),
        ],
        phase=phase,
        symmetry="none",
        magnitude_formulation=formulation,
        gain=3,
        bounds=Bound(lower=-3, upper=3) if formulation == "taps" else None,
    )
    pyo.assert_optimal_termination(designer.solve())
    taps = designer.get_impulse_response()
    assert abs(np.sum(taps)) == pytest.approx(1.5, abs=3e-5)
    assert np.sum(taps**2) == pytest.approx(1.125, abs=1e-6)
    assert designer.objective_value == pytest.approx(np.sum(taps**2), abs=1e-7)


def test_magnitude_power_objective_with_energy_bound() -> None:
    designer = FIRDesigner(
        0,
        PowerLeastSquaresObjective([0], 1),
        L2CoefficientsConstraint(0.5),
        symmetry="none",
        phase="unrestricted",
        gain=2,
    )
    pyo.assert_optimal_termination(designer.solve())
    assert np.linalg.norm(designer.get_impulse_response()) == pytest.approx(
        0.5, abs=2e-6
    )
