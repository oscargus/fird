"""Independent checks of complex tap symmetry and reduced formulations."""

import numpy as np
import pyomo.environ as pyo
import pytest
from pyomo.core.expr.visitor import identify_variables
from scipy.integrate import quad

from fird.constraint import ResponseErrorConstraint
from fird.designer import FIRDesigner
from fird.farrow import FarrowDesigner, FarrowLeastSquaresObjective
from fird.objective import ChromaticDispersionObjective, ResponseLeastSquaresObjective


@pytest.mark.parametrize("length", [3, 4])
@pytest.mark.parametrize("symmetry", ["even", "odd"])
@pytest.mark.parametrize("bounds", [(-0.8, 0.8), (-0.6, 0.9)])
@pytest.mark.parametrize("fractional_bits", [None, 2])
def test_reduced_dispersion_quadratic_against_quadrature(
    length: int, symmetry: str, bounds: tuple, fractional_bits: int | None
) -> None:
    objective = ChromaticDispersionObjective(
        0.7, bounds, delay=1.3, regularization=0.01
    )
    designer = FIRDesigner(
        length - 1,
        objective,
        coefficient_domain="complex",
        symmetry=symmetry,
        fractional_bits=fractional_bits,
        gain=2,
        period=2,
    )
    for i, real in designer.problem.FilterTap.items():
        if not real.fixed:
            real.fix(i + 1)
            designer.problem.FilterTapImag[i].fix(2 - i)
    pyo.assert_optimal_termination(designer.solve("scip_direct"))
    taps = designer.get_impulse_response()

    def integrand(f: float) -> float:
        response = np.polynomial.polynomial.polyval(np.exp(-2j * np.pi * f), taps) / 2
        target = np.exp(0.7j * (np.pi * f) ** 2 - 1.3j * np.pi * f)
        return float(abs(response - target) ** 2 / 2)

    expected = quad(integrand, *bounds, epsabs=1e-11)[0] + 0.01 * np.sum(
        abs(taps / 2) ** 2
    )
    assert designer.objective_value == pytest.approx(expected, abs=2e-10)
    # Factor only the independent taps. A real Gram must not mix components.
    count = (length + 1) // 2
    assert len(designer.problem.dispersion_real) == count
    assert len(designer.problem.dispersion_imag) == count
    assert len(designer.problem.constraints) == 2 * count
    for constraint in designer.problem.constraints.values():
        names = [v.parent_component().name for v in identify_variables(constraint.body)]
        if "dispersion_real" in names:
            assert "FilterTapImag" not in names
        else:
            assert "dispersion_imag" in names
            assert "FilterTap" not in names


@pytest.mark.parametrize("length", [5, 6])
@pytest.mark.parametrize("period", [1, 2])
def test_centered_dispersion_symmetric_optimum_and_one_sided_magnitude_bounds(
    length: int, period: int
) -> None:
    positive = np.linspace(0.8, 1, 15)
    solutions = []
    costs = []
    for symmetry in ("none", "even"):
        frequencies = np.r_[-positive, positive] if symmetry == "none" else positive
        designer = FIRDesigner(
            length - 1,
            ChromaticDispersionObjective(0.7, (-0.8, 0.8), regularization=0.01),
            ResponseErrorConstraint(frequencies, 0, 0.9),
            coefficient_domain="complex",
            symmetry=symmetry,
            period=period,
            gain=2,
        )
        pyo.assert_optimal_termination(designer.solve())
        solutions.append(designer.get_impulse_response())
        costs.append(designer.objective_value)
        assert np.max(abs(designer.frequency_response(np.r_[-positive, positive]))) <= (
            0.9 + 2e-6
        )
    assert costs[0] == pytest.approx(costs[1], abs=2e-6)
    # Both components have ordinary even tap symmetry, not conjugate symmetry.
    np.testing.assert_allclose(solutions[1], solutions[1][::-1], atol=1e-12)
    assert np.max(abs(solutions[1].imag)) > 1e-3


@pytest.mark.parametrize("length", [3, 4])
@pytest.mark.parametrize("symmetry", ["even", "odd"])
def test_reduced_sampled_response_with_complex_cascade(
    length: int, symmetry: str
) -> None:
    frequencies = np.array([-0.7, -0.1, 0.4])
    desired = np.array([0.3 + 0.2j, -0.1j, 0.2 - 0.4j])
    weights = np.array([1, 2, 3])
    cascade = np.array([1, 0.25j])
    designer = FIRDesigner(
        length - 1,
        ResponseLeastSquaresObjective(frequencies, desired, weights),
        coefficient_domain="complex",
        symmetry=symmetry,
        fractional_bits=2,
        gain=3,
        period=2,
        cascade_filter=cascade,
    )
    for i, real in designer.problem.FilterTap.items():
        if not real.fixed:
            real.set_value(i + 1)
            designer.problem.FilterTapImag[i].set_value(2 - i)
    taps = designer.get_impulse_response()
    response = (
        np.polynomial.polynomial.polyval(np.exp(-2j * np.pi * frequencies), taps)
        * np.polynomial.polynomial.polyval(np.exp(-1j * np.pi * frequencies), cascade)
        / 3
    )
    assert pyo.value(designer.problem.objective) == pytest.approx(
        np.sum(weights * abs(response - desired) ** 2), abs=1e-12
    )


def test_frequency_reflection_alone_does_not_imply_symmetric_taps() -> None:
    frequencies = np.array([-0.7, 0, 0.7])
    target = np.exp(-1j * np.pi * frequencies)
    designer = FIRDesigner(
        1,
        ResponseLeastSquaresObjective(frequencies, target),
        coefficient_domain="complex",
    )
    pyo.assert_optimal_termination(designer.solve())
    np.testing.assert_allclose(designer.get_impulse_response(), [0, 1], atol=1e-6)


def test_reflection_invariant_integer_design_can_have_no_symmetric_optimum() -> None:
    frequencies = np.array([-0.2, 0, 0.2])
    target = np.exp(-0.5j * np.pi * frequencies)
    costs = []
    for symmetry in ("none", "even"):
        designer = FIRDesigner(
            1,
            ResponseLeastSquaresObjective(frequencies, target),
            coefficient_domain="complex",
            symmetry=symmetry,
            fractional_bits=0,
        )
        for tap in range(2):
            for component in designer.coefficient_components(tap):
                designer.problem.constraints.add(pyo.inequality(-1, component, 1))
        pyo.assert_optimal_termination(designer.solve())
        costs.append(designer.objective_value)
    assert costs[0] == pytest.approx(4 * (1 - np.cos(np.pi / 10)), abs=1e-6)
    assert costs[1] > costs[0] + 1


@pytest.mark.parametrize("length", [3, 4])
@pytest.mark.parametrize("fractional_bits", [None, 2])
def test_conjugate_fir_symmetry_recovery_and_export(
    length: int, fractional_bits: int | None
) -> None:
    independent = np.array([0.5 + (0.25j if length % 2 == 0 else 0), -0.25 + 0.5j])
    left = independent[::-1] if length % 2 == 0 else independent[:0:-1]
    taps = np.r_[left.conj(), independent]
    frequencies = np.linspace(-1, 1, 31)
    target = (
        np.polynomial.polynomial.polyval(np.exp(-2j * np.pi * frequencies), taps) / 2
    )
    designer = FIRDesigner(
        length - 1,
        ResponseLeastSquaresObjective(frequencies, target),
        coefficient_domain="complex",
        symmetry="conjugate",
        fractional_bits=fractional_bits,
        period=2,
        gain=2,
    )
    pyo.assert_optimal_termination(designer.solve())
    result = designer.get_impulse_response()
    np.testing.assert_allclose(result, taps, atol=2e-6)
    np.testing.assert_allclose(result, result[::-1].conj(), atol=1e-12)
    assert len(designer.problem.FilterTap) == (length + 1) // 2
    if length % 2:
        assert designer.problem.FilterTapImag[0].fixed
        assert result[length // 2].imag == 0
    for n, value in enumerate(result):
        real, imag = designer.coefficient_components(n)
        assert pyo.value(real) + 1j * pyo.value(imag) == pytest.approx(value)
    centered = designer.frequency_response(frequencies) * np.exp(
        1j * np.pi * frequencies * (length - 1)
    )
    np.testing.assert_allclose(centered.imag, 0, atol=1e-12)
    if fractional_bits is not None:
        np.testing.assert_allclose(
            designer.get_impulse_response(apytypes=True).to_numpy(), taps, atol=1e-12
        )


@pytest.mark.parametrize(("dispersion", "delay"), [(0.7, None), (-0.7, 1), (0, 0.3)])
@pytest.mark.parametrize("kind", ["objective", "nested", "constraint"])
def test_conjugate_symmetry_rejects_incompatible_dispersion_target(
    dispersion: float, delay: float | None, kind: str
) -> None:
    objective = ChromaticDispersionObjective(dispersion, delay=delay)
    sampled = ResponseLeastSquaresObjective([0], 1)
    with pytest.raises(
        ValueError, match="conjugate tap symmetry requires zero dispersion"
    ):
        FIRDesigner(
            2,
            sampled
            if kind == "constraint"
            else objective + sampled
            if kind == "nested"
            else objective,
            objective.to_constraint(10) if kind == "constraint" else None,
            coefficient_domain="complex",
            symmetry="conjugate",
        )


def test_conjugate_symmetry_allows_zero_dispersion_centered_target() -> None:
    designer = FIRDesigner(
        2,
        ChromaticDispersionObjective(0),
        coefficient_domain="complex",
        symmetry="conjugate",
    )
    pyo.assert_optimal_termination(designer.solve())
    np.testing.assert_allclose(designer.get_impulse_response(), [0, 1, 0], atol=1e-6)


@pytest.mark.parametrize("fractional_bits", [None, 2])
@pytest.mark.parametrize("symmetry", ["conjugate", ("conjugate", "conjugate")])
def test_conjugate_farrow_branch_recovery(
    fractional_bits: int | None, symmetry: str | tuple
) -> None:
    branches = [
        np.array([0.25 - 0.5j, 0.5, 0.25 + 0.5j]),
        np.array([0.5 + 0.25j, -0.25 - 0.5j, -0.25 + 0.5j, 0.5 - 0.25j]),
    ]
    frequencies = np.linspace(-1, 1, 21)
    delays = np.array([-0.5, 0, 0.5])
    phase = np.exp(-1j * np.pi * frequencies)
    target = sum(
        delays[None, :] ** p
        * (np.polynomial.polynomial.polyval(phase, taps) * phase ** (1 - p))[:, None]
        for p, taps in enumerate(branches)
    )
    designer = FarrowDesigner(
        [3, 4],
        FarrowLeastSquaresObjective(frequencies, delays, target),
        coefficient_domain="complex",
        symmetry=symmetry,
        tap_offsets=[1, 0],
        fractional_bits=fractional_bits,
    )
    pyo.assert_optimal_termination(designer.solve())
    for result, expected in zip(designer.get_subfilters(), branches, strict=True):
        np.testing.assert_allclose(result, expected, atol=2e-6)
        np.testing.assert_allclose(result, result[::-1].conj(), atol=1e-12)
