"""Verify complex sparsity costs and budgets against physical tap counts."""

from typing import Literal

import numpy as np
import pyomo.environ as pyo
import pytest

from fird.bound import Bound, ComplexBound, FarrowBound, FarrowComplexBound
from fird.designer import FIRDesigner
from fird.farrow import (
    FarrowCoefficientObjective,
    FarrowDesigner,
    FarrowMinimaxObjective,
)
from fird.objective import MaxNonzeroCoefficientsObjective, ResponseMinimaxObjective


@pytest.mark.parametrize("bits", [None, 2])
@pytest.mark.parametrize("symmetry", ["none", "even", "odd", "conjugate"])
@pytest.mark.parametrize("mode", ["combined", "separate"])
def test_fir_counts_independent_taps(
    bits: int | None, symmetry: str, mode: Literal["combined", "separate"]
) -> None:
    objective = MaxNonzeroCoefficientsObjective(count_mode=mode)
    budget = objective.to_constraint(12)
    designer = FIRDesigner(
        6,
        objective + budget.to_objective(),
        budget,
        coefficient_domain="complex",
        symmetry=symmetry,
        fractional_bits=bits,
    )
    # Keep both active components away from a symmetry-forced center zero.
    values = [0, 0.25, -0.5j, 0.25 - 0.5j]
    if symmetry == "none":
        values += [0, 0, 0]
    for i, value in enumerate(values):
        tap = complex(value) * 2 ** (bits or 0)
        designer.problem.FilterTap[i].fix(tap.real)
        designer.problem.FilterTapImag[i].fix(tap.imag)
    pyo.assert_optimal_termination(designer.solve())
    assert designer.objective_value == 2 * (3 if mode == "combined" else 4)
    assert len(designer.problem.ComplexTapNZ) == len(values) * (
        1 if mode == "combined" else 2
    )


@pytest.mark.parametrize("mode", ["combined", "separate"])
def test_farrow_counts_selected_local_taps(
    mode: Literal["combined", "separate"],
) -> None:
    objective = FarrowCoefficientObjective(
        "nonzero", subfilters=[0, 2], count_mode=mode
    )
    bounds = FarrowBound(lower=-1, upper=1, subfilters=[0, 2])
    budget = objective.to_constraint(10)
    designer = FarrowDesigner(
        [3, 1, 2],
        budget.to_objective(),
        [
            budget,
            FarrowCoefficientObjective(
                "nonzero", subfilters=[2], count_mode=mode
            ).to_constraint(2),
        ],
        coefficient_domain="complex",
        fractional_bits=[2, None, None],
        symmetry=["conjugate", None, "odd"],
        bounds=FarrowComplexBound(real=bounds, imag=bounds),
    )
    for p, n, value in [(0, 0, 0.5 + 0.25j), (0, 1, 0.75), (2, 0, -0.3j)]:
        real, imag = designer.coefficient_components(p, n)
        designer.problem.constraints.add(real == value.real)
        designer.problem.constraints.add(imag == value.imag)
    pyo.assert_optimal_termination(designer.solve())
    assert designer.objective_value == (5 if mode == "combined" else 7)
    assert budget.to_objective().subfilters == [0, 2]


@pytest.mark.parametrize("farrow", [False, True])
@pytest.mark.parametrize("separate", [False, True])
def test_unit_budget_changes_best_response(farrow: bool, separate: bool) -> None:
    # Omit the mode to exercise the default. One tap can match the target
    # exactly; a one-component budget can only approximate it.
    options = {"count_mode": "separate"} if separate else {}
    if farrow:
        bounds = FarrowBound(lower=-2, upper=2)
        designer = FarrowDesigner(
            [1],
            FarrowMinimaxObjective([0], [0], 1 + 2j),
            FarrowCoefficientObjective("nonzero", **options).to_constraint(1),
            coefficient_domain="complex",
            bounds=FarrowComplexBound(real=bounds, imag=bounds),
        )
    else:
        designer = FIRDesigner(
            0,
            ResponseMinimaxObjective([0], 1 + 2j),
            MaxNonzeroCoefficientsObjective(**options).to_constraint(1),
            coefficient_domain="complex",
            bounds=ComplexBound(
                real=Bound(lower=-2, upper=2), imag=Bound(lower=-2, upper=2)
            ),
        )
    pyo.assert_optimal_termination(designer.solve())
    taps = designer.get_subfilters()[0] if farrow else designer.get_impulse_response()
    np.testing.assert_allclose(taps, [2j if separate else 1 + 2j], atol=2e-4)


def test_mandatory_component_needs_no_bound_on_its_partner() -> None:
    bounds = FarrowComplexBound(imag=FarrowBound(lower=3))
    designer = FarrowDesigner(
        [1],
        FarrowCoefficientObjective("nonzero"),
        coefficient_domain="complex",
        bounds=bounds,
    )
    real, _ = designer.coefficient_components(0, 0)
    designer.problem.constraints.add(real >= 150)
    pyo.assert_optimal_termination(designer.solve())
    assert designer.objective_value == 1
    with pytest.raises(ValueError, match="finite coefficient bounds"):
        FarrowDesigner(
            [1],
            FarrowCoefficientObjective("nonzero", count_mode="separate"),
            coefficient_domain="complex",
            bounds=bounds,
        )
