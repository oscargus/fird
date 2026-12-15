from dataclasses import replace
from itertools import product
from typing import Literal

import pyomo.environ as pyo
import pytest

from fird.bound import Bound, BoundSolver
from fird.designer import FIRDesigner
from fird.fastfir import (
    FastFIR,
    FastFIRBoundSolver,
    FastFIRObjective,
    ffa2,
    ffa3,
    phases,
)


def test_difference_preset() -> None:
    algorithm = ffa2("-")
    algorithm.verify()
    assert algorithm.branch_symmetries(6) == ("none", "none", "odd")
    assert algorithm.branch_coefficients([1, 2, 3, 3, 2, 1])[2] == (-1, 0, 1)


@pytest.mark.parametrize(
    "algorithm", [ffa2(), ffa2("-"), ffa3(), ffa3().compose(ffa2("-").transpose())]
)
def test_transpose(algorithm: FastFIR) -> None:
    transposed = algorithm.transpose()
    transposed.verify()
    transposed.transpose().verify()
    assert [h for _, h in transposed.branches] == [h for _, h in algorithm.branches]
    original = algorithm.processing_counts()
    counts = transposed.processing_counts()
    assert counts["pre"]["registers"] == original["post"]["registers"]
    assert counts["post"]["registers"] == original["pre"]["registers"]


def test_transpose_shared_three_phase_network() -> None:
    # Reverse shared nodes, not independently expanded phase polynomials.
    transposed = ffa3().transpose()
    assert transposed.processing_counts() == {
        "pre": {"adders": 1, "subtracters": 3, "registers": 2},
        "post": {"adders": 4, "subtracters": 2, "registers": 0},
    }
    transposed.compose(ffa2()).verify()


def test_transpose_unused_and_negative_paths() -> None:
    (x,) = phases(1)
    a, b, _ = phases(3)
    # Two branches share -x, with a repeated operand and an unused third branch.
    minus_x = x - (x + x)
    algorithm = FastFIR(1, ((minus_x, x), (minus_x, x + x), (x, x)), (a - b,))
    algorithm.verify()
    transposed = algorithm.transpose()
    transposed.verify()
    transposed.transpose().verify()
    assert transposed.processing_counts()["pre"]["adders"] == 0


@pytest.mark.parametrize(
    ("algorithm", "parallelism", "branches", "pre", "post"),
    [
        (ffa2().transpose(), 2, 3, (0, 2, 1), (2, 0, 0)),
        (ffa2("-").transpose(), 2, 3, (2, 0, 1), (1, 1, 0)),
        (ffa3(), 3, 6, (3, 0, 0), (1, 6, 2)),
        (ffa2().compose(ffa2()), 4, 9, (5, 0, 0), (5, 10, 4)),
        (ffa2().compose(ffa3()), 6, 18, (12, 0, 0), (6, 24, 7)),
        (ffa3().compose(ffa2()), 6, 18, (12, 0, 0), (8, 24, 8)),
        (ffa2().transpose().compose(ffa2("-")), 4, 9, (0, 7, 1), (10, 3, 3)),
        (ffa2().compose(ffa2()).compose(ffa2()), 8, 27, (19, 0, 0), (19, 38, 13)),
    ],
)
def test_parallel_realizations(
    algorithm: FastFIR,
    parallelism: int,
    branches: int,
    pre: tuple[int, int, int],
    post: tuple[int, int, int],
) -> None:
    algorithm.verify()  # Exact identity for arbitrary polyphase polynomials.
    assert algorithm.parallelism == parallelism
    assert len(algorithm.branches) == branches
    keys = ("adders", "subtracters", "registers")
    assert algorithm.processing_counts() == {
        "pre": dict(zip(keys, pre, strict=True)),
        "post": dict(zip(keys, post, strict=True)),
    }


def test_composed_cost_without_sharing_and_with_pruning() -> None:
    algorithm = ffa2().compose(ffa2())
    assert algorithm.processing_counts(share=False) == {
        "pre": {"adders": 7, "subtracters": 0, "registers": 0},
        "post": {"adders": 7, "subtracters": 14, "registers": 6},
    }
    # Only the four branches whose tap expressions include phase zero survive.
    assert algorithm.processing_counts(taps=[1]) == {
        "pre": {"adders": 4, "subtracters": 0, "registers": 0},
        "post": {"adders": 0, "subtracters": 4, "registers": 0},
    }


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
    algorithm.transpose().verify(2, "even")
    with pytest.raises(ValueError, match="transfer residual"):
        algorithm.verify(2, "none")


def test_verify_missing_output_phase() -> None:
    algorithm = ffa2()
    with pytest.raises(ValueError, match="one output per phase"):
        replace(algorithm, outputs=algorithm.outputs[:-1]).verify()


def test_fastfir_invalid_prototype_dimensions() -> None:
    algorithm = ffa2()
    with pytest.raises(ValueError, match="requires a prototype length"):
        algorithm.verify(symmetry="even")
    with pytest.raises(ValueError, match="length must be positive"):
        algorithm.verify(length=0)
    with pytest.raises(ValueError, match="invalid prototype length"):
        algorithm.branch_symmetries(0)
    with pytest.raises(ValueError, match="count must be positive"):
        phases(0)


def test_fastfir_unrecognized_options() -> None:
    with pytest.raises(ValueError, match="variant must be"):
        ffa2("sum")
    with pytest.raises(ValueError, match="unknown branch cost"):
        FastFIRObjective(ffa2(), metric="adders")
    with pytest.raises(ValueError, match="unknown subfilter form"):
        ffa2().multiplier_groups(6, form="symmetric")


def test_fastfir_spt_requires_quantization() -> None:
    with pytest.raises(ValueError, match="fixed-point real FIR"):
        FastFIRBoundSolver(ffa2(), BoundSolver(4))
    with pytest.raises(ValueError, match="fixed-point branch coefficients"):
        FIRDesigner(4, FastFIRObjective(ffa2()))


def test_fastfir_rejects_missing_or_stale_prototype_bounds() -> None:
    algorithm = ffa2()
    with pytest.raises(
        ValueError, match="finite prototype coefficient bounds required"
    ):
        FIRDesigner(3, FastFIRObjective(algorithm), fractional_bits=2)
    box = Bound(lower=1, upper=1)
    prototype = BoundSolver(1, bounds=box, fractional_bits=0)
    prototype.solve()
    branches = FastFIRBoundSolver(algorithm, prototype)
    branches.solve()
    objective = FastFIRObjective(algorithm, branch_bounds=branches)
    with pytest.raises(ValueError, match="branch bounds do not match prototype"):
        FIRDesigner(3, objective, bounds=box, fractional_bits=0)
    with pytest.raises(ValueError, match="inconsistent prototype and branch bounds"):
        FIRDesigner(1, objective, bounds=Bound(lower=-1, upper=-1), fractional_bits=0)


def test_fastfir_objective_requires_real_filter_model() -> None:
    model = pyo.ConcreteModel()
    model.taps = pyo.Var(range(2))
    with pytest.raises(ValueError, match="requires a real FIR designer"):
        FastFIRObjective(ffa2()).expression(model, model.taps)
