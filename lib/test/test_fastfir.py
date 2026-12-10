from dataclasses import replace
from itertools import product
from typing import Literal

import pyomo.environ as pyo
import pytest

from fird.bound import Bound, BoundSolver
from fird.designer import FIRDesigner
from fird.fastfir import FastFIR, FastFIRBoundSolver, FastFIRObjective, ffa2, phases


def test_difference_preset() -> None:
    algorithm = ffa2("-")
    algorithm.verify()
    assert algorithm.branch_symmetries(6) == ("none", "none", "odd")
    assert algorithm.branch_coefficients([1, 2, 3, 3, 2, 1])[2] == (-1, 0, 1)


def test_verify_unused_branch_sources() -> None:
    algorithm = ffa2()
    valid, _, invalid = phases(3)
    for branch in ((invalid, valid), (valid, invalid)):
        with pytest.raises(ValueError, match="source 2 outside range"):
            replace(algorithm, branches=(*algorithm.branches, branch)).verify()
    replace(algorithm, branches=(*algorithm.branches, (valid, valid))).verify()


def test_recombination() -> None:
    algorithm = ffa2()
    a, b, total = phases(3)
    algorithm.verify()
    with pytest.raises(ValueError, match="output phase 0"):
        replace(algorithm, outputs=(a + b, total - a - b)).verify()
    for p in (3, 4):
        # Direct polyphase convolution: p squared branches, shared phase inputs.
        x = phases(p)
        branches = tuple((x[s], x[(r - s) % p]) for r, s in product(range(p), repeat=2))
        outputs = []
        sites = phases(p * p)
        for r in range(p):
            y = sites[r * p]
            for s in range(1, p):
                term = sites[r * p + s]
                y += term.delay() if s > r else term
            outputs.append(y)
        direct = FastFIR(p, branches, tuple(outputs))
        direct.verify()
        assert len(direct.multiplier_groups(2 * p, "none", form="transposed")) == p
        assert len(direct.multiplier_groups(2 * p, "none", form="direct")) == 2 * p


def test_cost_and_structure() -> None:
    algorithm = ffa2()
    assert algorithm.branch_symmetries(6) == ("none", "none", "even")
    assert algorithm.branch_coefficients([1, 2, 3, 3, 2, 1]) == (
        (1, 3, 2),
        (2, 3, 1),
        (3, 6, 3),
    )
    assert algorithm.processing_counts() == {
        "pre": {"adders": 1, "subtracters": 0, "registers": 0},
        "post": {"adders": 1, "subtracters": 2, "registers": 1},
    }


@pytest.mark.parametrize(("metric", "expected"), [("spt", 6), ("nonzeros", 3)])
def test_bounded_objective(metric: Literal["spt", "nonzeros"], expected: int) -> None:
    # Each prototype tap is 3; sum branch is 6. All three are two-digit CSD.
    algorithm = ffa2()
    box = Bound(lower=3, upper=3)
    prototype = BoundSolver(1, bounds=box, fractional_bits=0)
    prototype.solve()
    bounder = FastFIRBoundSolver(algorithm, prototype)
    bounder.solve()
    assert bounder.get_bounds() == {(0, 0): (3, 3), (1, 0): (3, 3), (2, 0): (6, 6)}
    designer = FIRDesigner(
        1,
        FastFIRObjective(algorithm, metric, branch_bounds=bounder),
        bounds=box,
        fractional_bits=0,
    )
    pyo.assert_optimal_termination(designer.solve())
    assert designer.objective_value == expected


def test_shared_and_pruned_processing() -> None:
    x, y = phases(2)
    a, b = phases(2)
    graph = FastFIR(2, ((x + y, x), (y + x, y)), (a + b.delay(), a - b.delay()))
    assert graph.processing_counts()["pre"]["adders"] == 1
    assert graph.processing_counts()["post"]["registers"] == 1
    assert graph.processing_counts(share=False)["pre"]["adders"] == 2
    assert graph.processing_counts(share=False)["post"]["registers"] == 2
    counts = graph.processing_counts(taps=[1, 0])
    assert counts["post"] == {"adders": 0, "subtracters": 0, "registers": 0}


def test_identity_restricted_to_symmetric_prototype() -> None:
    x, y = phases(2)
    a, b, c = phases(3)
    algorithm = FastFIR(2, ((x, x), (y, x), (x + y, x + x)), (a + b.delay(), c - a - b))
    algorithm.verify(2, "even")
    with pytest.raises(ValueError, match="transfer residual"):
        algorithm.verify(2, "none")
