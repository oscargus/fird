from itertools import pairwise, product
from unittest.mock import MagicMock

import numpy as np
import pyomo.environ as pyo
import pytest
from pyomo.opt import TerminationCondition

from fird._spt import _csd_digits, _digit_classes, _spt_limits
from fird.bound import Bound, FarrowBound
from fird.constraint import LinearConstraint, SPTTermConstraint
from fird.designer import FIRDesigner
from fird.farrow import (
    FarrowDesigner,
    FarrowLeastSquaresObjective,
    FarrowSPTTermConstraint,
    FarrowSPTTermObjective,
)
from fird.objective import LinearObjective, SPTTermObjective
from fird.util import coefficient_value_statistics, coefficient_values


@pytest.fixture(scope="module")
def reference_terms() -> dict[int, int]:
    # Exhaustive independent signed-digit enumeration, rather than recoding.
    result = {}
    for digits in product((-1, 0, 1), repeat=6):
        if any(a and b for a, b in pairwise(digits)):
            continue
        value = sum(digit * 2**bit for bit, digit in enumerate(digits))
        result[value] = sum(abs(digit) for digit in digits)
    return result


@pytest.mark.parametrize("limit", [None, 0, 1, 2, 3])
def test_statistics_match_exhaustive_values(
    reference_terms: dict, limit: int | None
) -> None:
    for low, high in [(-31, 31), (-17, -3), (-5, 0), (0, 0), (5, 9), (3, 3), (2, 1)]:
        expected = [
            n
            for n in range(low, high + 1)
            if limit is None or reference_terms[n] <= limit
        ]
        statistics = coefficient_value_statistics(
            low / 4, high / 4, 2, max_spt_terms=limit
        )
        np.testing.assert_array_equal(
            coefficient_values(low / 4, high / 4, 2, max_spt_terms=limit),
            np.asarray(expected) / 4,
        )
        assert statistics["value_count"] == len(expected)
        assert statistics["negative_count"] == sum(n < 0 for n in expected)
        assert statistics["positive_count"] == sum(n > 0 for n in expected)
        assert statistics["zero_possible"] == (0 in expected)
        assert statistics["minimum"] == (min(expected) / 4 if expected else None)
        assert statistics["maximum"] == (max(expected) / 4 if expected else None)
        assert statistics["fixed_value"] == (
            expected[0] / 4 if len(expected) == 1 else None
        )


def test_statistics_large_intervals_and_grid_rounding() -> None:
    statistics = coefficient_value_statistics(-(2**30), 2**30, 0, max_spt_terms=1)
    assert statistics["value_count"] == 63
    assert coefficient_value_statistics(0.26, 0.49, 2)["value_count"] == 0
    assert coefficient_value_statistics(0.26, 0.51, 2)["fixed_value"] == 0.5


@pytest.mark.parametrize("value", [-31, -15, -7, -3, 0, 3, 7, 15, 31])
def test_spt_objective_and_nonadjacent_digits(
    value: int, reference_terms: dict
) -> None:
    designer = FIRDesigner(
        0,
        SPTTermObjective(),
        LinearConstraint([0], [value / 12], [0]),
        bounds=Bound(lower=-8, upper=8),
        fractional_bits=2,
        gain=3,
    )
    assert pyo.check_optimal_termination(designer.solve())
    assert designer.objective_value == reference_terms[value]
    occupied = []
    signed = []
    model = designer._problem
    for bit in range(model._spt_widths[0]):
        positive = round(pyo.value(model.SPTPositive[0, bit]))
        negative = round(pyo.value(model.SPTNegative[0, bit]))
        occupied.append(positive + negative)
        signed.append(positive - negative)
    assert all(v <= 1 for v in occupied)
    assert all(a + b <= 1 for a, b in pairwise(occupied))
    assert sum(digit * 2**bit for bit, digit in enumerate(signed)) == value


def test_spt_carry_digit_and_global_budget() -> None:
    designer = FIRDesigner(
        0,
        SPTTermObjective(),
        LinearConstraint([0], [7], [0]),
        bounds=Bound(lower=-7, upper=7),
        fractional_bits=0,
    )
    assert pyo.check_optimal_termination(designer.solve())
    assert designer.objective_value == 2  # 7 = 8 - 1, including a carry bit.
    designer = FIRDesigner(
        0,
        LinearObjective([0], [3], [1]),
        SPTTermConstraint(1),
        bounds=Bound(lower=-7, upper=7),
        fractional_bits=0,
    )
    assert pyo.check_optimal_termination(designer.solve())
    assert designer.objective_value == pytest.approx(1)
    assert designer.get_impulse_response()[0] in (2, 4)


@pytest.mark.parametrize("farrow", [False, True])
def test_fixed_point_warm_start_seeds_spt_digits(
    monkeypatch: pytest.MonkeyPatch, farrow: bool
) -> None:
    if farrow:
        designer = FarrowDesigner(
            [2],
            FarrowSPTTermObjective(),
            bounds=FarrowBound(lower=-4, upper=4),
            fractional_bits=1,
        )
        model = designer.problem
        initial = [[3.5, -1.5]]
        module = "fird.farrow"
    else:
        designer = FIRDesigner(
            1,
            SPTTermObjective(),
            bounds=Bound(lower=-4, upper=4),
            fractional_bits=1,
            symmetry="none",
        )
        model = designer._problem
        initial = [3.5, -1.5]
        module = "fird.designer"
    submitted = set()

    def capture(solver: object, ids: set[int]) -> tuple[object, dict]:
        submitted.update(ids)
        return solver, {}

    monkeypatch.setattr(f"{module}._start_solver", capture)
    designer.solve(MagicMock(), initial_coefficients=initial)
    for index, coefficient in model._spt_variables.items():
        assert id(coefficient) in submitted
        signed = []
        for bit in range(model._spt_widths[index]):
            key = (*index, bit) if isinstance(index, tuple) else (index, bit)
            positive = model.SPTPositive[key]
            negative = model.SPTNegative[key]
            assert positive.fixed or id(positive) in submitted
            assert negative.fixed or id(negative) in submitted
            signed.append(pyo.value(positive) - pyo.value(negative))
        assert (
            sum(digit * 2**bit for bit, digit in enumerate(signed)) == coefficient.value
        )
        assert all(not a or not b for a, b in pairwise(signed))


@pytest.mark.parametrize("limits", [1, [1, 1]])
def test_per_coefficient_budget_fixes_unique_values(limits: object) -> None:
    designer = FIRDesigner(
        2,
        SPTTermObjective(),
        SPTTermConstraint(2, per_coefficient_terms=limits),
        bounds=Bound(lower=[5, -9], upper=[9, -5]),
        fractional_bits=0,
    )
    assert all(v.fixed for v in designer._coefficients.values())
    assert pyo.check_optimal_termination(designer.solve())
    np.testing.assert_allclose(designer.get_impulse_response(), [-8, 8, -8])
    assert designer.objective_value == 2
    assert all(v.fixed for v in designer._problem.SPTPositive.values())


def test_budget_is_global_and_digits_are_shared() -> None:
    designer = FIRDesigner(
        2,
        SPTTermObjective(),
        SPTTermConstraint(2, per_coefficient_terms=2),
        bounds=Bound(lower=3, upper=4),
        fractional_bits=0,
    )
    count = len(designer._problem.SPTPositive)
    SPTTermConstraint(per_coefficient_terms=[1, 1]).add_to_problem(
        designer._problem, designer._coefficients, fractional_bits=0
    )
    assert len(designer._problem.SPTPositive) == count
    assert pyo.check_optimal_termination(designer.solve())
    assert designer.objective_value == 2
    designer._problem.constraints.add(sum(designer._problem.SPTTerms.values()) <= 1)
    result = pyo.SolverFactory("highs").solve(designer._problem, load_solutions=False)
    assert result.solver.termination_condition == TerminationCondition.infeasible


@pytest.mark.parametrize("bits", [0, 2])
def test_singleton_bounds_fix_coefficients_in_fir_and_farrow(bits: int) -> None:
    low, high = (0.26, 0.51) if bits else (1.1, 2.1)
    expected = 0.5 if bits else 2
    fir = FIRDesigner(
        0, SPTTermObjective(), bounds=Bound(lower=low, upper=high), fractional_bits=bits
    )
    farrow = FarrowDesigner(
        [1],
        FarrowSPTTermObjective(),
        bounds=FarrowBound(lower=low, upper=high),
        fractional_bits=bits,
    )
    assert fir._coefficients[0].fixed
    assert farrow.problem.coefficients[0, 0].fixed
    for designer in (fir, farrow):
        assert pyo.check_optimal_termination(designer.solve())
        assert designer.objective_value == 1
    assert fir.get_impulse_response()[0] == expected


def test_farrow_mixed_precision_and_selected_branches() -> None:
    designer = FarrowDesigner(
        [2, 1, 1],
        FarrowSPTTermObjective(subfilters=[1, 0]),
        FarrowSPTTermConstraint(
            4, per_coefficient_terms=[1, [2, 1]], subfilters=[1, 0]
        ),
        bounds=FarrowBound(
            lower=[[-2, 0.1], -4], upper=[[2, 0.9], 4], subfilters=[0, 1]
        ),
        fractional_bits=[2, 0, None],
        gain=3,
    )
    for key, value in [((0, 0), 7), ((0, 1), 2), ((1, 0), -4)]:
        designer.problem.constraints.add(designer.problem.coefficients[key] == value)
    designer.problem.constraints.add(designer.problem.coefficients[2, 0] == 0)
    assert pyo.check_optimal_termination(designer.solve())
    assert designer.objective_value == 4
    assert (2, 0) not in designer.problem.SPTTerms


def test_farrow_per_tap_budget_fixes_values_and_counts_symmetry_copies() -> None:
    designer = FarrowDesigner(
        [3, 1],
        FarrowSPTTermObjective(),
        FarrowSPTTermConstraint(per_coefficient_terms=[[1, 0, 1], 1]),
        bounds=FarrowBound(lower=[[5, -1, 5], -9], upper=[[9, 1, 9], -5]),
        fractional_bits=0,
        symmetry=["even", None],
    )
    assert all(v.fixed for v in designer.problem.coefficients.values())
    assert pyo.check_optimal_termination(designer.solve())
    assert designer.objective_value == 3


def test_conversions_keep_farrow_selection() -> None:
    constraint = SPTTermObjective().to_constraint(3)
    assert isinstance(constraint, SPTTermConstraint)
    assert isinstance(constraint.to_objective(), SPTTermObjective)
    farrow = FarrowSPTTermObjective(subfilters=[1]).to_constraint(4)
    assert farrow.subfilters == (1,)
    assert farrow.to_objective().subfilters == (1,)


@pytest.mark.parametrize("limit", [-1, True, 1.5, np.inf])
def test_invalid_term_limits(limit: object) -> None:
    for constructor in (SPTTermConstraint, FarrowSPTTermConstraint):
        with pytest.raises(ValueError, match="nonnegative integers"):
            constructor(limit)
        with pytest.raises(ValueError, match="nonnegative integers"):
            constructor(per_coefficient_terms=limit)


def test_invalid_spt_models_and_impossible_limits() -> None:
    with pytest.raises(ValueError, match="fractional_bits"):
        FIRDesigner(0, SPTTermObjective(), bounds=Bound(lower=-1, upper=1))
    with pytest.raises(ValueError, match="finite coefficient bounds"):
        FIRDesigner(0, SPTTermObjective(), fractional_bits=2)
    with pytest.raises(ValueError, match="no possible value"):
        FIRDesigner(
            0,
            SPTTermObjective(),
            SPTTermConstraint(0),
            bounds=Bound(lower=1, upper=2),
            fractional_bits=0,
        )
    with pytest.raises(ValueError, match="match selected coefficients"):
        FIRDesigner(
            2,
            SPTTermObjective(),
            SPTTermConstraint(per_coefficient_terms=[1]),
            bounds=Bound(lower=-1, upper=1),
            fractional_bits=2,
        )
    with pytest.raises(ValueError, match="match selected branches"):
        FarrowDesigner(
            [1, 2],
            FarrowSPTTermObjective(),
            FarrowSPTTermConstraint(per_coefficient_terms=[1]),
            bounds=FarrowBound(lower=-1, upper=1),
            fractional_bits=2,
        )
    with pytest.raises(ValueError, match="match branch lengths"):
        FarrowDesigner(
            [2],
            FarrowSPTTermObjective(),
            FarrowSPTTermConstraint(per_coefficient_terms=[[1, 1, 1]]),
            bounds=FarrowBound(lower=-1, upper=1),
            fractional_bits=2,
        )


@pytest.mark.parametrize(
    ("lower", "upper", "bits", "limit"),
    [
        (np.inf, 1, 2, None),
        (0, np.nan, 2, None),
        (0, 1, -1, None),
        (0, 1, True, None),
        (0, 1, 2, -1),
    ],
)
def test_invalid_statistics_arguments(
    lower: float, upper: float, bits: int, limit: int | None
) -> None:
    with pytest.raises(ValueError, match=r"finite bounds|nonnegative integer"):
        coefficient_value_statistics(lower, upper, bits, max_spt_terms=limit)


def test_farrow_spt_constraint_with_response_objective() -> None:
    designer = FarrowDesigner(
        [1],
        FarrowLeastSquaresObjective([0], [0], desired_values=3),
        FarrowSPTTermConstraint(per_coefficient_terms=1),
        bounds=FarrowBound(lower=2, upper=4),
        fractional_bits=0,
    )
    assert pyo.check_optimal_termination(designer.solve())
    assert designer.get_subfilters()[0][0] in (2, 4)
    assert designer.objective_value == pytest.approx(1)


def test_custom_digit_model_requires_integer_taps_and_one_budget_per_tap() -> None:
    model = pyo.ConcreteModel()
    model.taps = pyo.Var(range(3), bounds=(-4, 3))
    with pytest.raises(ValueError, match="SPT terms require fixed-point coefficients"):
        SPTTermConstraint(max_terms=3).add_to_problem(
            model, model.taps, fractional_bits=2
        )
    model.grid = pyo.Var(range(3), domain=pyo.Integers, bounds=(-4, 3))
    entries = [(i, var, 2) for i, var in model.grid.items()]
    with pytest.raises(
        ValueError, match="per_coefficient_terms must match selected coefficients"
    ):
        _spt_limits(model, entries, total=None, limits=[1, 2])


@pytest.mark.parametrize("limit", [None, 0, 1, 2])
def test_digit_classes_match_exact_truth_tables(limit: int | None) -> None:
    for low in range(-10, 11):
        for high in range(low, 11):
            digits = [_csd_digits(n) for n in range(low, high + 1)]
            candidates = [d for d in digits if limit is None or len(d) <= limit]
            classes = _digit_classes(low, high, limit)
            if not candidates:
                assert classes is None
                continue
            assert classes is not None
            # Include false, true and both polarities of every sign indicator.
            truth_tables = {
                0: (False,) * len(candidates),
                -1: (True,) * len(candidates),
            }
            for bit, sign in product(range(5), [-1, 1]):
                code = classes.get((bit, sign), 0)
                table = tuple(d.get(bit) == sign for d in candidates)
                assert truth_tables.setdefault(code, table) == table
                opposite = tuple(not v for v in table)
                assert truth_tables.setdefault(~code, opposite) == opposite
            assert len(set(truth_tables.values())) == len(truth_tables)


@pytest.mark.parametrize("enabled", [False, True])
def test_local_relations_after_term_budget(enabled: bool) -> None:
    designer = FIRDesigner(
        0,
        SPTTermObjective(),
        SPTTermConstraint(per_coefficient_terms=1),
        fractional_bits=0,
        bounds=Bound(lower=2, upper=4),
        digit_correlations=enabled,
    )
    model = designer.problem
    # The one-term budget excludes 3, leaving either bit 1 or bit 2 positive.
    assert model.SPTNegative[0, 0].fixed == enabled
    assert (
        (0, (2, 1), (1, 1), True) in model._spt_relations
        if enabled
        else not model._spt_relations
    )
    for value in (2, 4):
        model.FilterTap[0].fix(value)
        pyo.assert_optimal_termination(designer.solve())
        assert designer.spt_term_counts[0] == 1
