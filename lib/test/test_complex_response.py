from typing import Literal

import numpy as np
import pyomo.environ as pyo
import pytest
from scipy.integrate import quad

from fird._response import _chirp_integral
from fird.bound import Bound, FarrowBound
from fird.constraint import (
    DifferentiatorConstraint,
    FractionalDelayConstraint,
    ResponseErrorConstraint,
)
from fird.designer import FIRDesigner
from fird.farrow import (
    FarrowCoefficientObjective,
    FarrowDesigner,
    FarrowLeastSquaresObjective,
    FarrowMinimaxObjective,
)
from fird.objective import (
    ChromaticDispersionObjective,
    L1CoefficientsObjective,
    LinearObjective,
    MinimaxObjective,
    ResponseLeastSquaresObjective,
    ResponseMinimaxObjective,
)


def _solve(designer: FIRDesigner | FarrowDesigner) -> None:
    pyo.assert_optimal_termination(designer.solve())


def _set_taps(designer: FIRDesigner, taps: np.ndarray) -> None:
    for i, value in enumerate(taps):
        designer.problem.FilterTap[i].set_value(float(value.real))
        if hasattr(designer.problem, "FilterTapImag"):
            designer.problem.FilterTapImag[i].set_value(float(value.imag))


@pytest.mark.parametrize("domain", ["real", "complex"])
def test_full_tap_recovery_and_gain_period_cascade(domain: str) -> None:
    taps = np.array([0.3, -0.5, 0.1, 0.2], dtype=complex)
    if domain == "complex":
        taps += 1j * np.array([0.1, 0.4, -0.2, 0.3])
    else:
        taps = taps.real
    frequencies = np.linspace(-1, 1, 41)
    cascade = np.array([1, 0.25j])
    target = np.polynomial.polynomial.polyval(
        np.exp(-2j * np.pi * frequencies), taps
    ) * np.polynomial.polynomial.polyval(np.exp(-1j * np.pi * frequencies), cascade)
    designer = FIRDesigner(
        3,
        ResponseLeastSquaresObjective(frequencies, target),
        coefficient_domain=domain,
        symmetry="none",
        period=2,
        cascade_filter=cascade,
        gain=3,
    )
    _solve(designer)
    np.testing.assert_allclose(designer.get_impulse_response(), 3 * taps, atol=2e-6)
    np.testing.assert_allclose(
        designer.frequency_response(frequencies), target, atol=2e-6
    )
    assert np.iscomplexobj(designer.get_impulse_response()) == (domain == "complex")
    for n, value in enumerate(designer.get_impulse_response()):
        real, imag = designer.coefficient_components(n)
        assert pyo.value(real) + 1j * pyo.value(imag) == pytest.approx(value)


@pytest.mark.parametrize("length", [3, 4])
@pytest.mark.parametrize("symmetry", ["even", "odd"])
@pytest.mark.parametrize("domain", ["real", "complex"])
def test_symmetric_response_basis(length: int, symmetry: str, domain: str) -> None:
    taps = np.arange(1, length + 1, dtype=float)
    taps = (taps + (1 if symmetry == "even" else -1) * taps[::-1]) / 10
    if domain == "complex":
        taps = taps * (1 + 0.3j)
    frequencies = np.linspace(-1, 1, 31)
    target = np.polynomial.polynomial.polyval(np.exp(-1j * np.pi * frequencies), taps)
    designer = FIRDesigner(
        length - 1,
        ResponseLeastSquaresObjective(frequencies, target),
        coefficient_domain=domain,
        symmetry=symmetry,
    )
    _solve(designer)
    np.testing.assert_allclose(designer.get_impulse_response(), taps, atol=2e-6)


@pytest.mark.parametrize("method", ["quadratic", "linear"])
def test_complex_minimax_known_optimum(method: str) -> None:
    designer = FIRDesigner(
        0,
        ResponseMinimaxObjective([0, 0.5], [1 + 1j, 1j], method=method),
        coefficient_domain="complex",
    )
    _solve(designer)
    coefficient = designer.get_impulse_response()[0]
    assert coefficient.real == pytest.approx(0.5, abs=1e-4)
    if method == "quadratic":
        assert coefficient.imag == pytest.approx(1, abs=1e-4)
    else:
        # A polygon has a flat optimal face; the imaginary part is not unique.
        assert abs(coefficient.imag - 1) <= 0.5 * np.tan(np.pi / 16) + 1e-6
    expected = 0.5 if method == "quadratic" else 0.5 / np.cos(np.pi / 16)
    assert designer.objective_value == pytest.approx(expected, abs=2e-5)


def test_complex_magnitude_constraint_is_circular() -> None:
    designer = FIRDesigner(
        0,
        ResponseLeastSquaresObjective([0], 2 + 2j),
        ResponseErrorConstraint([0], 0, 1.1),
        coefficient_domain="complex",
    )
    _solve(designer)
    assert designer.get_impulse_response()[0] == pytest.approx(
        1.1 / np.sqrt(2) * (1 + 1j), abs=1e-4
    )
    assert designer.objective_value == pytest.approx(
        (2 * np.sqrt(2) - 1.1) ** 2, abs=2e-5
    )


def test_custom_constraints_on_physical_complex_components() -> None:
    designer = FIRDesigner(
        0, ResponseLeastSquaresObjective([0], 1 + 2j), coefficient_domain="complex"
    )
    real, imag = designer.coefficient_components(0)
    designer.problem.constraints.add(real <= 0.5)
    designer.problem.constraints.add(imag <= 0.75)
    _solve(designer)
    assert designer.get_impulse_response()[0] == pytest.approx(0.5 + 0.75j, abs=2e-6)


@pytest.mark.parametrize("kind", ["least_squares", "minimax"])
def test_response_conversion_round_trip(kind: str) -> None:
    objective = (
        ResponseLeastSquaresObjective([0, 0.5], [1j, 1 + 1j], [1, 3])
        if kind == "least_squares"
        else ResponseMinimaxObjective([0, 0.5], [1j, 1 + 1j], [1, 3])
    )
    constraint = objective.to_constraint(10)
    recovered = constraint.to_objective()
    assert type(recovered) is type(objective)
    np.testing.assert_array_equal(recovered.weights, objective.weights)
    recovered.weights[:] = 2
    np.testing.assert_array_equal(objective.weights, [1, 3])
    designer = FIRDesigner(0, objective, constraint, coefficient_domain="complex")
    _solve(designer)


@pytest.mark.parametrize("method", ["linear", "quadratic"])
@pytest.mark.parametrize(
    "cls",
    [ResponseErrorConstraint, FractionalDelayConstraint, DifferentiatorConstraint],
)
def test_response_conversion_respects_sample_tolerances(
    cls: type[ResponseErrorConstraint], method: Literal["linear", "quadratic"]
) -> None:
    options = {} if cls is ResponseErrorConstraint else {"points": 2}
    for bounds, expected in (([0.01, 1], [200, 3]), ([0, 0], [2, 3])):
        constraint = cls([0, 1], 0, bounds, weights=[2, 3], method=method, **options)
        objective = constraint.to_objective()
        np.testing.assert_allclose(objective.weights, expected)
        recovered = objective.to_constraint(max(bounds))
        np.testing.assert_allclose(
            recovered.error_bounds / recovered.weights,
            constraint.error_bounds / constraint.weights,
        )
    mixed = cls([0, 1], 0, [0, 1], method=method, **options)
    with pytest.raises(ValueError, match="keep zero-bound equalities"):
        mixed.to_objective()


def test_response_conversion_avoids_intermediate_overflow() -> None:
    constraint = ResponseErrorConstraint(
        [0, 1], 1j, [1e-250, 1e250], weights=[1e-250, 1]
    )
    np.testing.assert_allclose(constraint.to_objective().weights, [1e250, 1])


def test_response_conversion_prioritizes_tight_sample() -> None:
    constraint = ResponseErrorConstraint([0, 1], [0, 1], [0.01, 1], method="linear")
    designer = FIRDesigner(0, constraint.to_objective())
    _solve(designer)
    np.testing.assert_allclose(designer.get_impulse_response(), [1 / 101])


@pytest.mark.parametrize("name", ["frequencies", "weights", "error_bounds"])
def test_response_rejects_complex_grid_parameters(name: str) -> None:
    options = {"frequencies": [0.25], "weights": 1, "error_bounds": 0.1}
    options[name] = np.array([0.25 + 0.75j])
    with pytest.raises(ValueError, match=f"{name} must be real"):
        ResponseErrorConstraint(desired_values=1j, **options)
    if name != "error_bounds":
        del options["error_bounds"]
        with pytest.raises(ValueError, match=f"{name} must be real"):
            ResponseMinimaxObjective(desired_values=1j, **options)


def test_delay_rejects_complex_frequency_range() -> None:
    with pytest.raises(ValueError, match="frequency_range must be real"):
        FractionalDelayConstraint(np.array([0.25j, 1]), 1, 0.1)


def test_compound_and_nested_minimax_objectives() -> None:
    one = ResponseLeastSquaresObjective([0], 1j)
    two = ResponseLeastSquaresObjective([0], 2 + 1j)
    designer = FIRDesigner(0, one + 3 * two, coefficient_domain="complex")
    _solve(designer)
    assert designer.get_impulse_response()[0] == pytest.approx(1.5 + 1j, abs=2e-6)
    assert designer.objective_value == pytest.approx(3, abs=2e-6)
    designer = FIRDesigner(
        0, MinimaxObjective([one, two]), coefficient_domain="complex"
    )
    _solve(designer)
    assert designer.get_impulse_response()[0] == pytest.approx(1 + 1j, abs=1e-4)


def test_complex_farrow_recovery_offsets_gain_and_negative_frequencies() -> None:
    frequencies, delays = np.linspace(-1, 1, 17), np.array([-0.5, 0, 0.5])
    taps = (np.array([0.3 + 0.1j, -0.2 + 0.5j]), np.array([0.1 - 0.3j]))
    target = sum(
        delays[None, :] ** p
        * np.polynomial.polynomial.polyval(np.exp(-1j * np.pi * frequencies), branch)[
            :, None
        ]
        * np.exp(-1j * np.pi * frequencies[:, None] * p)
        for p, branch in enumerate(taps)
    )
    designer = FarrowDesigner(
        [2, 1],
        FarrowLeastSquaresObjective(frequencies, delays, target),
        coefficient_domain="complex",
        tap_offsets=[0, 1],
        gain=2,
    )
    _solve(designer)
    for actual, expected in zip(designer.get_subfilters(), taps, strict=True):
        np.testing.assert_allclose(actual, 2 * expected, atol=2e-6)
    np.testing.assert_allclose(
        designer.frequency_response(frequencies, delays), target, atol=2e-6
    )
    np.testing.assert_allclose(
        designer.get_impulse_response(0.25),
        2 * (taps[0] + np.array([0, 0.25 * taps[1][0]])),
        atol=2e-6,
    )
    with pytest.raises(ValueError, match="coefficient_components"):
        designer.coefficient(0, 0)


@pytest.mark.parametrize("method", ["quadratic", "linear"])
def test_complex_farrow_minimax_and_response_constraint(method: str) -> None:
    objective = FarrowMinimaxObjective([0], [0, 1], [1j, 1 + 1j], method=method)
    designer = FarrowDesigner(
        [1], objective, objective.to_constraint(1), coefficient_domain="complex"
    )
    _solve(designer)
    coefficient = designer.get_subfilters()[0][0]
    assert coefficient.real == pytest.approx(0.5, abs=1e-4)
    if method == "quadratic":
        assert coefficient.imag == pytest.approx(1, abs=1e-4)
    else:
        assert abs(coefficient.imag - 1) <= 0.5 * np.tan(np.pi / 16) + 1e-6


@pytest.mark.parametrize("dispersion", [0, 1e-14, -1e-14, 0.3, -0.3, 20, -20])
def test_closed_form_chirp_integral_against_quadrature(dispersion: float) -> None:
    rates = np.array([-7.5, 0, 2.5])
    lower, upper = -2.0, 2.5
    expected = np.array(
        [
            quad(
                lambda w, n=n: np.cos(dispersion * w**2 + n * w),
                lower,
                upper,
                epsabs=1e-12,
            )[0]
            + 1j
            * quad(
                lambda w, n=n: np.sin(dispersion * w**2 + n * w),
                lower,
                upper,
                epsabs=1e-12,
            )[0]
            for n in rates
        ]
    ) / (2 * np.pi)
    np.testing.assert_allclose(
        _chirp_integral(dispersion, rates, lower, upper),
        expected,
        atol=2e-12,
        rtol=2e-11,
    )


@pytest.mark.parametrize("bounds", [(-1, 1), (-0.8, 0.8), (-0.7, 0.9)])
def test_dispersion_objective_matches_independent_quadrature(bounds: tuple) -> None:
    objective = ChromaticDispersionObjective(
        -0.7, bounds, delay=1.2, regularization=0.01
    )
    designer = FIRDesigner(3, objective, coefficient_domain="complex", gain=2, period=2)
    taps = np.array([0.2 + 0.3j, -0.1j, 0.5, -0.3 + 0.1j])
    _set_taps(designer, taps)
    for variable in (
        *designer.problem.FilterTap.values(),
        *designer.problem.FilterTapImag.values(),
    ):
        variable.fix()
    _solve(designer)

    def integrand(frequency: float) -> float:
        response = (
            np.polynomial.polynomial.polyval(np.exp(-2j * np.pi * frequency), taps) / 2
        )
        target = np.exp(-0.7j * (np.pi * frequency) ** 2 - 1.2j * np.pi * frequency)
        return float(abs(response - target) ** 2 / 2)

    expected = quad(integrand, *bounds, epsabs=1e-12)[0] + 0.01 * np.sum(
        abs(taps / 2) ** 2
    )
    assert designer.objective_value == pytest.approx(expected, abs=2e-12)


@pytest.mark.parametrize(
    ("bounds", "regularization"), [((-1, 1), 0), ((-0.8, 0.8), 0.001)]
)
def test_dispersion_unconstrained_solution_matches_normal_equations(
    bounds: tuple, regularization: float
) -> None:
    objective = ChromaticDispersionObjective(0.7, bounds, regularization=regularization)
    designer = FIRDesigner(6, objective, coefficient_domain="complex")
    _solve(designer)
    gram, cross, _ = objective._quadratic_terms(np.arange(7))
    np.testing.assert_allclose(
        designer.get_impulse_response(), np.linalg.solve(gram, cross), atol=2e-5
    )


def test_dispersion_constrained_design_and_conversion() -> None:
    objective = ChromaticDispersionObjective(1.5, (-0.8, 0.8), regularization=1e-5)
    outside = np.r_[np.linspace(-1, -0.8, 61), np.linspace(0.8, 1, 61)]
    designer = FIRDesigner(
        16,
        objective,
        ResponseErrorConstraint(outside, 0, 1.1),
        coefficient_domain="complex",
        symmetry="even",
    )
    _solve(designer)
    assert np.max(abs(designer.frequency_response(outside))) <= 1.1 + 2e-6
    bound = designer.objective_value + 0.001
    converted = objective.to_constraint(bound)
    copied = converted.to_objective()
    assert isinstance(copied, ChromaticDispersionObjective)
    np.testing.assert_array_equal(copied.bounds, objective.bounds)
    assert copied.regularization == objective.regularization
    other = FIRDesigner(
        16,
        ResponseLeastSquaresObjective([0], 1),
        converted,
        coefficient_domain="complex",
        symmetry="even",
    )
    _solve(other)
    taps = other.get_impulse_response()
    gram, cross, constant = objective._quadratic_terms(np.arange(len(taps)))
    actual = np.vdot(taps, gram @ taps).real - 2 * np.vdot(taps, cross).real + constant
    assert actual <= bound + 2e-6


@pytest.mark.parametrize(
    "kwargs",
    [
        {"bounds": Bound(lower=-1, upper=1)},
        {"symmetry": "unknown"},
        {"coefficient_domain": "bad"},
        {"symmetry": "none", "even_symmetry": True},
        {"period": 0},
    ],
)
def test_unsupported_fir_options_rejected(kwargs: dict) -> None:
    arguments = {"coefficient_domain": "complex", **kwargs}
    with pytest.raises(ValueError, match=r"requires|supported|symmetry|domain|period"):
        FIRDesigner(4, ResponseLeastSquaresObjective([0], 1j), **arguments)


@pytest.mark.parametrize("farrow", [False, True])
def test_complex_l1_uses_physical_magnitudes(farrow: bool) -> None:
    if farrow:
        designer = FarrowDesigner(
            [2],
            FarrowCoefficientObjective(),
            coefficient_domain="complex",
            fractional_bits=1,
        )
        taps = [designer.coefficient_components(0, n) for n in range(2)]
    else:
        objective = L1CoefficientsObjective()
        designer = FIRDesigner(
            1,
            objective,
            objective.to_constraint(3),
            symmetry="none",
            coefficient_domain="complex",
            fractional_bits=1,
        )
        taps = [designer.coefficient_components(n) for n in range(2)]
    for real, imag in taps:
        designer.problem.constraints.add(real == 0.5)
        designer.problem.constraints.add(imag == 1)
    _solve(designer)
    assert pyo.value(designer.problem.objective) == pytest.approx(np.sqrt(5), abs=1e-5)


def test_unsupported_specifications_rejected_recursively() -> None:
    for objective in (
        LinearObjective([0], [1], [1]),
        LinearObjective([0], [1], [1]) + L1CoefficientsObjective(),
    ):
        with pytest.raises(ValueError, match="response objectives"):
            FIRDesigner(4, objective, coefficient_domain="complex")
    with pytest.raises(ValueError, match="finite coefficient bounds"):
        FarrowDesigner(
            [2], FarrowCoefficientObjective("nonzero"), coefficient_domain="complex"
        )
    with pytest.raises(ValueError, match="bounds"):
        FarrowDesigner(
            [2],
            FarrowLeastSquaresObjective([0], [0]),
            coefficient_domain="complex",
            bounds=FarrowBound(lower=-1),
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"frequencies": []},
        {"frequencies": [1.1]},
        {"frequencies": [np.nan]},
        {"desired_values": [1, 2, 3]},
        {"desired_values": np.inf},
        {"weights": 0},
        {"weights": np.inf},
        {"method": "bad"},
        {"projection_count": 3},
    ],
)
def test_invalid_response_data(kwargs: dict) -> None:
    with pytest.raises(ValueError, match="must"):
        ResponseMinimaxObjective(
            **{"frequencies": [0, 0.5], "desired_values": 1j, **kwargs}
        )


def test_callable_targets_and_zero_dispersion() -> None:
    designer = FIRDesigner(
        2,
        ResponseLeastSquaresObjective(
            np.linspace(-1, 1, 15), lambda f: 1j * np.exp(-1j * np.pi * f)
        ),
        coefficient_domain="complex",
    )
    _solve(designer)
    np.testing.assert_allclose(designer.get_impulse_response(), [0, 1j, 0], atol=2e-6)
    designer = FIRDesigner(
        2, ChromaticDispersionObjective(0), coefficient_domain="complex"
    )
    _solve(designer)
    np.testing.assert_allclose(designer.get_impulse_response(), [0, 1, 0], atol=2e-6)


def test_complex_farrow_branch_symmetry_and_least_squares_bound() -> None:
    frequencies = np.linspace(-1, 1, 13)
    delays = np.array([-0.5, 0, 0.5])
    branches = (
        np.array([0.1j, 0.5 + 0.2j, 0.1j]),
        np.array([0.2 + 0.1j, 0, -0.2 - 0.1j]),
    )
    target = sum(
        np.polynomial.polynomial.polyval(np.exp(-1j * np.pi * frequencies), taps)[
            :, None
        ]
        * delays[None, :] ** p
        for p, taps in enumerate(branches)
    )
    objective = FarrowLeastSquaresObjective(frequencies, delays, target)
    designer = FarrowDesigner(
        [3, 3],
        objective,
        objective.to_constraint(1e-4),
        coefficient_domain="complex",
        symmetry="alternating",
    )
    _solve(designer)
    for actual, expected in zip(designer.get_subfilters(), branches, strict=True):
        np.testing.assert_allclose(actual, expected, atol=2e-4)


def test_least_squares_conversion_retains_specialization_and_owns_samples() -> None:
    class OffsetTarget(ResponseLeastSquaresObjective):
        def target_response(self, frequencies: np.ndarray) -> np.ndarray:
            return super().target_response(frequencies) + 1j

    source = OffsetTarget([100, 200], [2, 3], [4, 5], fs=1000)
    constraint = source.to_constraint(7)
    source.desired_values[:] = 0
    source.weights[:] = 0
    restored = constraint.to_objective()
    assert isinstance(restored, OffsetTarget)
    assert restored.fs == constraint.fs == 1000
    np.testing.assert_array_equal(restored.weights, [4, 5])
    restored.desired_values[:] = 9
    np.testing.assert_array_equal(
        constraint.target_response([0.2, 0.4]), [2 + 1j, 3 + 1j]
    )
