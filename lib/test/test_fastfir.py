from dataclasses import replace
from itertools import product
from typing import Literal

import numpy as np
import pyomo.environ as pyo
import pytest

from fird import Symmetry
from fird.bound import Bound, BoundSolver
from fird.constraint import LinearConstraint, ResponseErrorConstraint
from fird.designer import FIRDesigner
from fird.fastfir import (
    FastFIR,
    FastFIRAnalysis,
    FastFIRBoundSolver,
    FastFIRObjective,
    _Node,
    _NodeOp,
    cook_toom3,
    ffa2,
    ffa3,
    phases,
)
from fird.joint import FIRCoefficients
from fird.objective import LinearObjective, MinimaxObjective


def test_phase_classifications_store_enum_members() -> None:
    analysis = FastFIRAnalysis(((0,), (1,)), ("zero", Symmetry.EVEN))
    assert analysis.symmetries == (Symmetry.ZERO, Symmetry.EVEN)
    with pytest.raises(ValueError, match="phase symmetry"):
        FastFIRAnalysis(((0,),), (Symmetry.ALTERNATING,))


def test_difference_preset() -> None:
    algorithm = ffa2("-")
    algorithm.verify()
    assert algorithm.branch_symmetries(6) == (
        Symmetry.NONE,
        Symmetry.NONE,
        Symmetry.ODD,
    )
    assert algorithm.branch_coefficients([1, 2, 3, 3, 2, 1])[2] == (-1, 0, 1)


def test_five_branch_cook_toom() -> None:
    algorithm = cook_toom3()
    assert algorithm.parallelism == 3
    assert len(algorithm.branches) == 5
    algorithm.verify()
    algorithm.transpose().verify()
    algorithm.compose(ffa2()).verify()
    assert algorithm.branch_coefficients([1, 2, 4, 3, 2, 1]) == (
        (1, 3),
        (7 / 3, 2),
        (3, 2),
        (13 / 3, 1),
        (4, 1),
    )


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


@pytest.mark.parametrize(
    ("up", "down", "input_phase", "output_phase"),
    [
        (3, 2, 0, 0),
        (3, 2, 2, 1),
        (2, 3, 1, 0),
        (3, 1, 0, 0),
        (1, 2, 0, 1),
        (2, 2, 0, 1),
    ],
)
def test_resample_convolution(
    up: int, down: int, input_phase: int, output_phase: int
) -> None:
    six = ffa2().compose(ffa3())
    converter = six.resample(
        up, down, input_phase=input_phase, output_phase=output_phase
    )
    converter.verify()
    converter.transpose().verify()
    converter.compose(ffa2()).verify()
    assert tuple(converter.input_phases) == tuple(range(input_phase, 6, up))
    assert tuple(converter.output_phases) == tuple(range(output_phase, 6, down))

    # Evaluate the actual compact graph over several blocks and compare to
    # serial zero insertion, causal convolution, and sample selection.
    nblocks = 9
    inputs = np.arange(nblocks * (6 // up)).reshape(nblocks, -1) % 7 - 3
    taps = (1, -3, 2, 0, 5, 1, 4, -2, 1)

    def evaluate(node: _Node, sources: np.ndarray) -> np.ndarray:
        if node.op == _NodeOp.SOURCE:
            return sources[node.args[0]]
        if node.op == _NodeOp.ZERO:
            return np.zeros(nblocks, dtype=int)
        left = evaluate(node.args[0], sources)
        if node.op == _NodeOp.DELAY:
            return np.r_[0, left[:-1]]
        right = evaluate(node.args[1], sources)
        return left + right if node.op == _NodeOp.ADD else left - right

    sites = np.array(
        [
            np.convolve(evaluate(signal, inputs.T), coefficients)[:nblocks]
            for (signal, _), coefficients in zip(
                converter.branches, converter.branch_coefficients(taps), strict=True
            )
        ]
    )
    actual = np.column_stack([evaluate(y, sites) for y in converter.outputs]).ravel()
    high_rate = np.zeros(6 * nblocks, dtype=int)
    high_rate[input_phase::up] = inputs.ravel()
    expected = np.convolve(high_rate, taps)[: len(high_rate)][output_phase::down]
    np.testing.assert_array_equal(actual, expected)


def test_resample_prunes_six_phase_structure() -> None:
    six = ffa2().compose(ffa3())
    converter = six.resample(3, 2)
    assert len(six.branches) == 18
    assert len(converter.branches) == 7
    assert converter.processing_counts() == {
        "pre": {"adders": 0, "subtracters": 0, "registers": 0},
        "post": {"adders": 3, "subtracters": 6, "registers": 2},
    }
    assert six.resample(up=3).resample(down=2) == converter
    with pytest.raises(ValueError, match="port counts"):
        converter.resample(up=3)
    with pytest.raises(ValueError, match="smaller than the factor"):
        six.resample(down=2, output_phase=2)
    with pytest.raises(ValueError, match="single-rate subfilter"):
        six.compose(converter)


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
    assert algorithm.branch_symmetries(6) == (
        Symmetry.NONE,
        Symmetry.NONE,
        Symmetry.EVEN,
    )
    assert algorithm.branch_coefficients([1, 2, 3, 3, 2, 1]) == (
        (1, 3, 2),
        (2, 3, 1),
        (3, 6, 3),
    )
    assert algorithm.processing_counts() == {
        "pre": {"adders": 1, "subtracters": 0, "registers": 0},
        "post": {"adders": 1, "subtracters": 2, "registers": 1},
    }


def test_scaled_coefficient_expression() -> None:
    x, y = phases(2)
    e0, e1 = phases(2)
    a, b, mix = phases(3)
    algorithm = FastFIR(
        2,
        ((x, e0), (y, e1), (x + 2 * y, (e0 + 2 * e1) / 4)),
        (a + b.delay(), 2 * mix - a / 2 - b * 2),
    )
    algorithm.verify()
    algorithm.transpose().verify()
    algorithm.compose(algorithm).verify()
    algorithm.resample(up=2).verify()
    assert algorithm.branch_coefficients([1, 3, 5, 7])[2] == (1.75, 4.75)
    assert algorithm.processing_counts()["pre"]["scalers"] == 1
    with pytest.raises(ZeroDivisionError):
        _ = e0 / 0
    with pytest.raises(TypeError):
        _ = e0 / 2.5


def _average_algorithm(divisor: int = 3) -> FastFIR:
    three = ffa3()
    signal, taps = three.branches[-1]
    _, b, _, ab, bc, total = phases(6)
    return replace(
        three,
        branches=(*three.branches[:-1], (signal, taps / divisor)),
        outputs=(*three.outputs[:-1], divisor * total - (ab - b) - (bc - b)),
    )


def test_joint_fixed_point_quotient() -> None:
    # The exact average is 1/3. Only 5/16 satisfies the last phase's mask.
    prototype = FIRCoefficients(
        2, fractional_bits=4, bounds=Bound(lower=[0.5, 0.25], upper=[0.5, 0.25])
    )
    phasespec = _average_algorithm().phase_design(prototype)
    assert phasespec.delay == 0
    grid = np.linspace(0, 1, 21)
    target = np.polynomial.polynomial.polyval(
        np.exp(-1j * np.pi * grid), [0.25, 0.5, 0.25]
    )
    mask = ResponseErrorConstraint(grid, target, 0.2, method="linear")
    design = phasespec.designer(mask)
    pyo.assert_optimal_termination(design.solve())
    np.testing.assert_allclose(design.get_impulse_response("branch_5"), [5 / 16])
    analysis = phasespec.analyze(design)
    assert analysis.symmetries == (Symmetry.EVEN,) * 3
    assert analysis.phase_groups == ((0, 1), (2,))
    assert not analysis.is_time_invariant
    for r in range(3):
        response = design.frequency_response(f"phase_{r}", grid)
        assert np.max(np.abs(response - target)) <= 0.2
        expected = np.array([0.25, 0.5, 0.25]) - (1 / 16 if r == 2 else 0)
        np.testing.assert_allclose(design.get_impulse_response(f"phase_{r}"), expected)
    # Requiring exact equality cannot hide an off-grid average.
    invariant = phasespec.designer(mask, time_invariant=True)
    results = pyo.SolverFactory("highs").solve(invariant.problem, load_solutions=False)
    assert results.solver.termination_condition == pyo.TerminationCondition.infeasible


def test_asymmetric_permission_can_yield_symmetric_lti_design() -> None:
    # No tap symmetry or phase equality imposed. The delayed symmetric
    # target and its divided branch are both exactly on the binary grid.
    prototype = FIRCoefficients(2, fractional_bits=4, symmetry="none")
    layout = _average_algorithm(4).phase_design(prototype)
    assert all(view.symmetry is Symmetry.NONE for view in layout.responses)
    f = np.linspace(0, 1, 7)
    target = np.polynomial.polynomial.polyval(
        np.exp(-1j * np.pi * f), [0.25, 0.5, 0.25]
    )
    model = layout.designer(ResponseErrorConstraint(f, target, 1e-5, method="linear"))
    pyo.assert_optimal_termination(model.solve())
    analysis = layout.analyze(model)
    assert analysis.is_time_invariant
    assert analysis.symmetries == (Symmetry.EVEN,) * 3
    np.testing.assert_allclose(model.get_impulse_response("branch_5"), [0.25])


@pytest.mark.parametrize("bits", [None, 3])
@pytest.mark.parametrize("symmetry", ["even", "odd"])
def test_quotient_signed_linear_design(
    bits: int | None, symmetry: Literal["even", "odd"]
) -> None:
    prototype = FIRCoefficients(2, fractional_bits=bits, symmetry="none")
    layout = _average_algorithm().phase_design(prototype, response_symmetry=symmetry)
    grid = np.linspace(0, 1, 13)
    desired = (
        2 * np.cos(np.pi * grid) - 0.5
        if symmetry == "even"
        else -2 * np.sin(np.pi * grid)
    )
    mask = LinearConstraint(grid, desired, np.full_like(grid, 0.01))
    error = LinearObjective(grid, desired, np.ones_like(grid))
    worst = MinimaxObjective([phase.objective(error) for phase in layout.responses])
    model = layout.designer(mask, objective=worst)
    assert all(
        c.body.polynomial_degree() <= 1
        for c in model.problem.component_data_objects(pyo.Constraint)
    )
    assert model.problem.objective.expr.polynomial_degree() == 1
    assert any(
        v.is_integer() and not v.fixed
        for v in model.problem.component_data_objects(pyo.Var)
    ) == (bits is not None)
    pyo.assert_optimal_termination(model.solve("highs"))
    assert model.objective_value == pytest.approx(0, abs=1e-8)
    for r in range(3):
        response = model.frequency_response(f"phase_{r}", grid) * np.exp(
            1j * np.pi * grid
        )
        np.testing.assert_allclose(
            response, desired if symmetry == "even" else -1j * desired, atol=1e-8
        )


def test_exact_and_independent_quotient_precision() -> None:
    prototype = FIRCoefficients(
        2, fractional_bits=2, bounds=Bound(lower=0.25, upper=0.25)
    )
    algorithm = _average_algorithm()
    # Exact rational paths cancel before support or binary precision is inferred.
    exact = algorithm.transpose().phase_design(prototype, independent_quotients=False)
    assert exact.delay == 0
    model = exact.designer([], time_invariant=True)
    pyo.assert_optimal_termination(model.solve())
    assert exact.analyze(model).is_time_invariant
    for r in range(3):
        np.testing.assert_allclose(model.get_impulse_response(f"phase_{r}"), [0.25] * 3)

    independent = FIRCoefficients(
        0, fractional_bits=3, bounds=Bound(lower=0.125, upper=0.125)
    )
    transposed = algorithm.transpose().phase_design(
        prototype, branch_banks={5: independent}
    )
    assert transposed.delay == 0
    model = transposed.designer([])
    pyo.assert_optimal_termination(model.solve())
    # Port reversal puts the quotient error on input port zero. An impulse
    # there perturbs all three output samples in that block.
    impulse = np.zeros(18)
    impulse[6] = 1
    expected = np.convolve(impulse, [0.25] * 3)[:18]
    expected[6:9] += 3 * (0.125 - 0.25)
    for r in range(3):
        taps = model.get_impulse_response(f"phase_{r}")
        actual = np.convolve(impulse, taps)[transposed.delay :][:18]
        np.testing.assert_allclose(actual[r::3], expected[r::3])


def test_phase_design_keeps_lookahead_and_delay() -> None:
    two = ffa2()
    x, y = phases(2)
    _, _, _, c, d = phases(5)
    graph = replace(
        two,
        branches=(*two.branches, (y, x), (y, x)),
        outputs=(two.outputs[0] + c - d, two.outputs[1]),
    )
    prototype = FIRCoefficients(0, bounds=Bound(lower=1, upper=1))
    other = FIRCoefficients(0, bounds=Bound(lower=0, upper=0))
    phase = graph.phase_design(prototype, branch_banks={3: other})
    assert phase.delay == 1
    model = phase.designer([])
    pyo.assert_optimal_termination(model.solve())
    np.testing.assert_allclose(model.get_impulse_response("phase_0"), [-1, 1])
    np.testing.assert_allclose(model.get_impulse_response("phase_1"), [0, 1])


@pytest.mark.parametrize(
    ("divisor", "metric", "digits"),
    [(4, "spt", 2), (3, "spt", 1), (5, "nonzeros", 1)],
)
def test_divided_branch_grid(
    divisor: int, metric: Literal["spt", "nonzeros"], digits: int
) -> None:
    (x,) = phases(1)
    algorithm = FastFIR(1, ((x, x / divisor),), (divisor * x,))
    algorithm.verify()
    box = Bound(lower=0.75, upper=0.75)
    prototype = BoundSolver(1, bounds=box, fractional_bits=2)
    prototype.solve()
    bounder = FastFIRBoundSolver(algorithm, prototype)
    bounder.solve()
    for endpoints in bounder.get_bounds().values():
        assert endpoints == pytest.approx((0.75 / divisor, 0.75 / divisor))
    designer = FIRDesigner(
        1,
        FastFIRObjective(algorithm, metric, branch_bounds=bounder),
        bounds=box,
        fractional_bits=2,
    )
    pyo.assert_optimal_termination(designer.solve())
    assert designer.objective_value == digits
    if divisor == 5:
        with pytest.raises(ValueError, match="binary SPT"):
            FIRDesigner(1, FastFIRObjective(algorithm), bounds=box, fractional_bits=2)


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
