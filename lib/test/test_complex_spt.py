"""Independent checks of component SPT counts and native bound reuse."""

from itertools import pairwise, product

import numpy as np
import pyomo.environ as pyo
import pytest

from fird.bound import (
    Bound,
    BoundSolver,
    ComplexBound,
    FarrowBound,
    FarrowBoundSolver,
    FarrowComplexBound,
)
from fird.constraint import ResponseErrorConstraint, SPTTermConstraint
from fird.designer import FIRDesigner
from fird.farrow import FarrowDesigner, FarrowSPTTermConstraint, FarrowSPTTermObjective
from fird.objective import ResponseLeastSquaresObjective, SPTTermObjective


@pytest.mark.parametrize(
    ("real", "imag", "count"),
    [(-7, 3, 4), (-3, -1, 3), (0, 0, 0), (7, -7, 4), (1, 2, 2)],
)
@pytest.mark.parametrize("bits", [0, 2])
def test_complex_spt_digits_reconstruct_both_integer_components(
    real: int, imag: int, count: int, bits: int
) -> None:
    designer = FIRDesigner(
        0,
        SPTTermObjective(),
        ResponseErrorConstraint(
            [0], (real + 1j * imag) / (3 * 2**bits), 0, method="linear"
        ),
        coefficient_domain="complex",
        fractional_bits=bits,
        gain=3,
        bounds=ComplexBound(
            real=Bound(lower=-8, upper=8), imag=Bound(lower=-8, upper=8)
        ),
    )
    pyo.assert_optimal_termination(designer.solve())
    assert designer.objective_value == count
    for component, expected in (("real", real), ("imag", imag)):
        model = designer.problem
        digits = []
        for bit in range(model._spt_widths[0, component]):
            positive = round(pyo.value(model.SPTPositive[0, component, bit]))
            negative = round(pyo.value(model.SPTNegative[0, component, bit]))
            assert positive + negative <= 1
            digits.append(positive - negative)
        assert all(not a or not b for a, b in pairwise(digits))
        assert designer.spt_term_counts[0, component] == sum(map(abs, digits))
        assert sum(digit * 2**bit for bit, digit in enumerate(digits)) == expected


def test_bounder_export_and_joint_complex_miqp_match_exhaustive_search() -> None:
    frequencies = np.array([-0.5, 0, 0.5])
    basis = np.exp(-1j * np.pi * frequencies[:, None] * np.arange(2))
    target = basis @ np.array([0.48 + 0.31j, 0.24 - 0.43j]) / 2
    response_bound = ResponseErrorConstraint(frequencies, 0, 0.65)
    bounder = BoundSolver(
        1,
        response_bound,
        coefficient_domain="complex",
        fractional_bits=2,
        gain=2,
        bounds=ComplexBound(
            real=Bound(lower=-1, upper=1), imag=Bound(lower=-1, upper=1)
        ),
    )
    bounder.solve()
    exported = bounder.to_bound()
    assert isinstance(exported, ComplexBound)
    designer = FIRDesigner(
        1,
        ResponseLeastSquaresObjective(frequencies, target) + 0.01 * SPTTermObjective(),
        [response_bound, SPTTermConstraint(3, per_coefficient_terms=1)],
        coefficient_domain="complex",
        fractional_bits=2,
        gain=2,
        bounds=exported,
    )
    pyo.assert_optimal_termination(designer.solve())
    candidates = np.array(list(product(range(-4, 5), repeat=4)))
    digit_counts = np.array([1, 2, 1, 1, 0, 1, 1, 2, 1])[candidates + 4]
    taps = (candidates[:, :2] + 1j * candidates[:, 2:]) / 4
    responses = basis @ taps.T / 2
    feasible = (np.max(digit_counts, axis=1) <= 1) & (np.sum(digit_counts, axis=1) <= 3)
    feasible &= np.max(abs(responses), axis=0) <= 0.65 + 1e-12
    costs = np.sum(abs(responses - target[:, None]) ** 2, axis=0) + 0.01 * np.sum(
        digit_counts, axis=1
    )
    assert designer.objective_value == pytest.approx(costs[feasible].min(), abs=2e-6)
    assert len(designer.problem.SPTTerms) == 4


def test_component_budgets_fix_distinct_values_and_share_digits() -> None:
    designer = FIRDesigner(
        0,
        SPTTermObjective(),
        [
            SPTTermConstraint(per_coefficient_terms=1, component="real"),
            SPTTermConstraint(per_coefficient_terms=1, component="imag"),
        ],
        coefficient_domain="complex",
        fractional_bits=0,
        bounds=ComplexBound(
            real=Bound(lower=5, upper=9), imag=Bound(lower=-9, upper=-5)
        ),
    )
    assert designer.problem.FilterTap[0].fixed
    assert designer.problem.FilterTapImag[0].fixed
    pyo.assert_optimal_termination(designer.solve())
    np.testing.assert_array_equal(designer.get_impulse_response(), [8 - 8j])
    assert designer.objective_value == 2
    assert len(designer.problem.SPTTerms) == 2
    assert all(v.fixed for v in designer.problem.SPTPositive.values())


@pytest.mark.parametrize("symmetry", ["none", "even", "odd", "conjugate"])
def test_fir_spt_symmetry_counts_independent_components(symmetry: str) -> None:
    designer = FIRDesigner(
        3,
        SPTTermObjective(),
        coefficient_domain="complex",
        fractional_bits=2,
        symmetry=symmetry,
        gain=3,
        period=2,
        bounds=ComplexBound(
            real=Bound(lower=1.75, upper=1.75), imag=Bound(lower=0.75, upper=0.75)
        ),
    )
    pyo.assert_optimal_termination(designer.solve())
    assert designer.objective_value == (16 if symmetry == "none" else 8)
    taps = designer.get_impulse_response()
    np.testing.assert_array_equal(
        designer.get_impulse_response(apytypes=True).to_numpy(), taps
    )
    if symmetry == "conjugate":
        np.testing.assert_array_equal(taps, taps[::-1].conj())


@pytest.mark.parametrize("component", ["real", "imag", "both"])
def test_spt_conversions_keep_component_and_branch_selection(component: str) -> None:
    fir = SPTTermObjective(component=component).to_constraint(4)
    assert fir.component == component
    assert fir.to_objective().component == component
    farrow = FarrowSPTTermObjective(component=component, subfilters=[1]).to_constraint(
        4
    )
    assert farrow.component == component
    assert farrow.to_objective().component == component
    assert farrow.to_objective().subfilters == (1,)


def test_farrow_spt_selected_mixed_precision_components() -> None:
    designer = FarrowDesigner(
        [2, 1, 1],
        FarrowSPTTermObjective(subfilters=[1, 0]),
        FarrowSPTTermConstraint(per_coefficient_terms=[1, [1, 1]], subfilters=[1, 0]),
        coefficient_domain="complex",
        fractional_bits=[2, 0, None],
        bounds=FarrowComplexBound(
            real=FarrowBound(lower=[5, -9], upper=[9, -5], subfilters=[1, 0]),
            imag=FarrowBound(lower=[-9, 5], upper=[-5, 9], subfilters=[1, 0]),
        ),
    )
    designer.problem.coefficients[2, 0].fix(0)
    designer.problem.coefficients_imag[2, 0].fix(0)
    pyo.assert_optimal_termination(designer.solve())
    assert designer.objective_value == 6
    assert len(designer.problem.SPTTerms) == 6
    np.testing.assert_array_equal(designer.get_subfilters()[0], [-8 + 8j, -8 + 8j])
    np.testing.assert_array_equal(designer.get_subfilters()[1], [8 - 8j])


def test_farrow_bound_export_spt_and_conjugate_copies() -> None:
    bounds = FarrowComplexBound(
        real=FarrowBound(lower=[[1.75, 0.5, 1.75]], upper=[[1.75, 0.5, 1.75]]),
        imag=FarrowBound(lower=[[-0.75, 0, 0.75]], upper=[[-0.75, 0, 0.75]]),
    )
    bounder = FarrowBoundSolver(
        [3],
        coefficient_domain="complex",
        fractional_bits=2,
        symmetry="conjugate",
        bounds=bounds,
    )
    bounder.solve()
    exported = bounder.to_bound()
    assert isinstance(exported, FarrowComplexBound)
    designer = FarrowDesigner(
        [3],
        FarrowSPTTermObjective(),
        FarrowSPTTermConstraint(9),
        coefficient_domain="complex",
        fractional_bits=2,
        symmetry="conjugate",
        bounds=exported,
    )
    pyo.assert_optimal_termination(designer.solve())
    assert designer.objective_value == 9  # Two copies of four digits, plus center.
    np.testing.assert_array_equal(
        designer.get_subfilters()[0], [1.75 - 0.75j, 0.5, 1.75 + 0.75j]
    )


@pytest.mark.parametrize("farrow", [False, True])
def test_missing_imaginary_bounds_and_continuous_components_rejected(
    farrow: bool,
) -> None:
    for bits, message in ((None, "fractional_bits"), (2, "finite coefficient bounds")):
        constructor = FarrowDesigner if farrow else FIRDesigner
        layout = [1] if farrow else 0
        objective = FarrowSPTTermObjective() if farrow else SPTTermObjective()
        bounds = (
            FarrowComplexBound(real=FarrowBound(lower=-1, upper=1))
            if farrow
            else ComplexBound(real=Bound(lower=-1, upper=1))
        )
        with pytest.raises(ValueError, match=message):
            constructor(
                layout,
                objective,
                coefficient_domain="complex",
                fractional_bits=bits,
                bounds=bounds,
            )


@pytest.mark.parametrize(
    "constructor",
    [
        SPTTermObjective,
        SPTTermConstraint,
        FarrowSPTTermObjective,
        FarrowSPTTermConstraint,
    ],
)
def test_invalid_component_rejected(constructor: object) -> None:
    with pytest.raises(ValueError, match="component must"):
        constructor(component="magnitude")


def test_imaginary_selection_and_complex_bounds_rejected_for_real_taps() -> None:
    with pytest.raises(ValueError, match="imaginary SPT"):
        FIRDesigner(
            0,
            SPTTermObjective(component="imag"),
            fractional_bits=2,
            bounds=Bound(lower=-1, upper=1),
        )
    with pytest.raises(ValueError, match="requires complex"):
        FIRDesigner(0, SPTTermObjective(), fractional_bits=2, bounds=ComplexBound())
    with pytest.raises(ValueError, match="requires complex"):
        FarrowDesigner(
            [1],
            FarrowSPTTermObjective(),
            fractional_bits=2,
            bounds=FarrowComplexBound(),
        )
