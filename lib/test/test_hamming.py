"""Verify switching costs independently of the bit model."""

from itertools import pairwise, product

import pyomo.environ as pyo
import pytest

from fird.bound import Bound
from fird.constraint import HammingDistanceConstraint
from fird.designer import FIRDesigner
from fird.objective import HammingDistanceObjective


@pytest.mark.parametrize("symmetry", ["none", "even", "odd"])
@pytest.mark.parametrize("whole", [False, True])
def test_minimum_switches(symmetry: str, whole: bool) -> None:
    objective = HammingDistanceObjective(whole_filter=whole)
    budget = objective.to_constraint(20)
    designer = FIRDesigner(
        3 if symmetry != "none" else 1,
        budget.to_objective(),
        budget,
        symmetry=symmetry,
        fractional_bits=3,
        bounds=Bound(lower=[-3 / 8, 2 / 8], upper=[-2 / 8, 3 / 8]),
    )
    bits = designer.problem.Hamming.bits
    assert bits[0, 1, 3].fixed
    assert bits[0, 1, 3].value == 1
    assert not bits[1, 1, 0].fixed
    costs = []
    for a, b in product((-3, -2), (2, 3)):
        taps = [a, b]
        if whole and symmetry != "none":
            sign = -1 if symmetry == "odd" else 1
            taps = [sign * b, sign * a, a, b]
        costs.append(sum(((x ^ y) & 15).bit_count() for x, y in pairwise(taps)))
    pyo.assert_optimal_termination(designer.solve())
    assert designer.objective_value == min(costs)


def test_single_word_and_unsupported_domains() -> None:
    cost = HammingDistanceObjective()
    designer = FIRDesigner(0, cost, HammingDistanceConstraint(0), fractional_bits=0)
    pyo.assert_optimal_termination(designer.solve())
    assert designer.objective_value == 0
    with pytest.raises(ValueError, match="fractional_bits"):
        FIRDesigner(1, cost)
    with pytest.raises(ValueError, match="real FIR"):
        FIRDesigner(1, cost, fractional_bits=3, coefficient_domain="complex")


def test_slack_budget_reports_exact_cost_without_minimization() -> None:
    designer = FIRDesigner(
        2,
        HammingDistanceObjective(whole_filter=False),
        HammingDistanceConstraint(10),
        symmetry="odd",
        fractional_bits=2,
        bounds=Bound(lower=[0, 0.25], upper=[0, 0.25]),
    )
    pyo.assert_optimal_termination(designer.solve())
    assert designer.objective_value == 0
    # Full traversal loads 111, 000, 001; the folded MAC only loads 001.
    assert (
        sum(pyo.value(value) for value in designer.problem.Hamming._edges.values()) == 4
    )


def test_hamming_word_must_represent_the_bounded_taps() -> None:
    with pytest.raises(ValueError, match="exclude all representable Hamming words"):
        FIRDesigner(
            2,
            HammingDistanceObjective(),
            fractional_bits=3,
            bounds=Bound(lower=1, upper=1.5),
        )
    with pytest.raises(TypeError, match="whole_filter must be a bool"):
        HammingDistanceObjective(whole_filter="false")
