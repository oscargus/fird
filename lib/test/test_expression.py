"""Filter interconnections, alignment and solver coefficient starts."""

import io
from unittest.mock import Mock, patch

import numpy as np
import pyomo.environ as pyo
import pytest

from fird._solver_start import _initialize_epigraphs, _ScipStart
from fird.bound import Bound
from fird.constraint import LinearConstraint
from fird.expression import FIRDelay, FIRExpression, _GraphDisplay, _nodes
from fird.joint import FIRCoefficients, FIRView, JointFIRDesigner
from fird.objective import (
    CompoundObjective,
    L1CoefficientsObjective,
    LinearObjective,
    MaxNonzeroCoefficientsObjective,
    MinimaxObjective,
    PiecewiseQuadraticObjective,
)


@pytest.mark.parametrize("dtype", [complex, object])
def test_joint_view_rejects_nonreal_cascade(dtype: type) -> None:
    bank = FIRCoefficients(0)
    with pytest.raises(ValueError, match="cascade_filter must be real"):
        FIRView(bank, cascade_filter=np.array([np.complex128(1 + 2j)], dtype=dtype))
    view = FIRView(bank, cascade_filter=np.array([1 + 0j], dtype=dtype))
    np.testing.assert_array_equal(view.cascade_filter, [1.0])


def test_joint_complex_start_rejection_is_atomic() -> None:
    a, b = FIRCoefficients(2), FIRCoefficients(0)
    designer = JointFIRDesigner(
        {"a": FIRView(a), "b": FIRView(b)}, CompoundObjective([])
    )
    designer._initialize({a: [1 + 0j, 2 + 0j], b: [3]})
    with pytest.raises(ValueError, match="initial coefficients must be real"):
        designer.solve(initial_coefficients={a: [4, 5], b: np.array([3 + 4j])})
    np.testing.assert_array_equal(designer.get_coefficients(a), [1, 2])
    np.testing.assert_array_equal(designer.get_coefficients(b), [3])


def test_deep_expression_with_shared_branches() -> None:
    bank = FIRCoefficients(0)
    leaf = FIRView(bank)
    chain = leaf
    for _ in range(1200):
        chain = chain * 1.0
    left, right = chain * 2, chain * 2
    total = left + right
    ordered = _nodes((total, right))
    assert len(ordered) == 1204
    assert ordered[0] is leaf
    assert ordered[-4:] == (chain, left, right, total)
    designer = JointFIRDesigner({"total": total}, CompoundObjective([]))
    designer._initialize({bank: [3]})
    np.testing.assert_array_equal(designer.get_impulse_response("total"), [12])


def test_shared_layout_does_not_revisit_completed_subexpressions() -> None:
    leaf = FIRDelay(1)
    with patch.object(
        FIRDelay, "_layout", autospec=True, return_value=leaf._layout()
    ) as layout:
        shared = leaf * leaf
        layout.reset_mock()
        for _ in range(10):
            shared = shared * shared
        assert shared.group_delay == 2048
        layout.assert_not_called()


def test_joint_start_only_updates_unfixed_error_envelopes() -> None:
    view = FIRView(FIRCoefficients(0))
    objective = LinearObjective([0], [3], [1])
    designer = JointFIRDesigner({"total": view}, view.objective(objective))
    model = designer.problem
    delta = next(
        v for v in model.component_data_objects(pyo.Var) if v.local_name == "delta"
    )
    model.maximum_budget = pyo.Var(initialize=7)
    model.delta_extra = pyo.Var(initialize=6)
    model.maximum_budget.fix()
    delta.fix(4)
    _initialize_epigraphs(model)
    assert delta.value == 4
    delta.unfix()
    _initialize_epigraphs(model)
    assert model.maximum_budget.value == 7
    assert model.delta_extra.value == 6


def test_joint_cascade_optimizes_stages_with_continuous_start() -> None:
    a = FIRCoefficients(0, bounds=Bound(lower=0.5, upper=3))
    b = FIRCoefficients(0, bounds=Bound(lower=0.5, upper=3))
    first, second = FIRView(a), FIRView(b)
    total = first * second
    designer = JointFIRDesigner(
        {"total": total},
        total.objective(LinearObjective([0], [6], [1])),
        first.constraint(LinearConstraint([0], [2], [0])),
    )
    log = io.StringIO()
    result = designer.solve(initial_coefficients={a: [2], b: [2]}, log=log)
    assert pyo.check_optimal_termination(result)
    np.testing.assert_allclose(designer.get_coefficients(a), [2], atol=1e-6)
    np.testing.assert_allclose(designer.get_coefficients(b), [3], atol=1e-6)
    assert designer.objective_value == pytest.approx(0, abs=1e-6)
    assert "Warm start" in log.getvalue()
    assert pyo.check_optimal_termination(designer.solve(warm_start=True))


def test_frm_expressions_match_convolution_and_complex_response() -> None:
    a = FIRCoefficients(
        4, bounds=Bound(lower=[0.5, 0.125, 0.125], upper=[0.5, 0.125, 0.125])
    )
    b = FIRCoefficients(2, bounds=Bound(lower=[0.5, 0.25], upper=[0.5, 0.25]))
    c = FIRCoefficients(2, bounds=Bound(lower=[0.25, 0.125], upper=[0.25, 0.125]))
    p = FIRView(a).upsample(3)
    ma, mc = FIRView(b), FIRView(c)
    total = p * ma + (FIRDelay(6) - p) * mc
    designer = JointFIRDesigner({"total": total}, CompoundObjective([]))
    designer.solve(initial_coefficients={})
    prototype = np.zeros(13)
    prototype[::3] = [0.125, 0.125, 0.5, 0.125, 0.125]
    complement = -prototype.copy()
    complement[6] += 1
    expected = np.convolve(prototype, [0.25, 0.5, 0.25]) + np.convolve(
        complement, [0.125, 0.25, 0.125]
    )
    np.testing.assert_allclose(designer.get_impulse_response("total"), expected)
    frequencies = np.linspace(0, 1, 21)
    response = (
        np.exp(-1j * np.pi * np.outer(frequencies, np.arange(len(expected)))) @ expected
    )
    np.testing.assert_allclose(
        designer.frequency_response("total", frequencies), response, atol=1e-12
    )
    assert total.group_delay == 7


@pytest.mark.parametrize("operator", ["add", "subtract"])
def test_parallel_branches_reject_misalignment(operator: str) -> None:
    a = FIRView(FIRCoefficients(2))
    combine = a.__add__ if operator == "add" else a.__sub__
    with pytest.raises(ValueError, match="group delays"):
        combine(a.delay(1))
    with pytest.raises(ValueError, match="normalization gains"):
        combine(2 * a)
    with pytest.raises(ValueError, match="matching symmetry"):
        combine(FIRView(FIRCoefficients(2, even_symmetry=False)))
    with pytest.raises(ValueError, match="group delays"):
        combine(FIRView(FIRCoefficients(3)))


def test_physical_scaling_gain_and_explicit_delay() -> None:
    a = FIRCoefficients(2, bounds=Bound(lower=[0.5, 0.25], upper=[0.5, 0.25]))
    view = FIRView(a)
    total = (2 * view).delay(2) - FIRDelay(3, gain=2)
    designer = JointFIRDesigner({"total": total}, CompoundObjective([]))
    designer.solve(initial_coefficients={})
    np.testing.assert_allclose(
        designer.get_impulse_response("total"), [0, 0, 0.5, -1, 0.5]
    )
    assert total.group_delay == 3
    np.testing.assert_allclose(
        designer.frequency_response("total", [0], normalized=True), [0]
    )


@pytest.mark.parametrize("bits", [None, 2])
@pytest.mark.parametrize("start", [[np.nan], [1, 2], [-1], [4]])
def test_invalid_initial_coefficients_rejected(bits: int | None, start: list) -> None:
    bank = FIRCoefficients(0, fractional_bits=bits, bounds=Bound(lower=0, upper=3))
    view = FIRView(bank)
    designer = JointFIRDesigner(
        {"a": view}, view.objective(PiecewiseQuadraticObjective([0, 1], [1]))
    )
    with pytest.raises(ValueError, match="initial coefficient"):
        designer.solve(initial_coefficients={bank: start})


def test_fixed_point_start_must_be_on_grid() -> None:
    bank = FIRCoefficients(0, fractional_bits=2)
    view = FIRView(bank)
    designer = JointFIRDesigner({"a": view}, CompoundObjective([]))
    with pytest.raises(ValueError, match="off its grid"):
        designer.solve(initial_coefficients={bank: [0.1]})


@pytest.mark.parametrize("bits", [None, 2])
def test_joint_warm_start_preserves_fixed_taps_and_clamps_roundoff(
    bits: int | None,
) -> None:
    bank = FIRCoefficients(
        4, fractional_bits=bits, bounds=Bound(lower=[1, -2, -3], upper=[1, 2, 3])
    )
    designer = JointFIRDesigner({"h": FIRView(bank)})
    epsilon = 5e-10 / 2 ** (bits or 0)
    start = {bank: [1 + epsilon, -2 - epsilon, 3 + epsilon]}

    # Inspect the values passed to the solver, before it can move the free taps.
    designer._initialize(start)
    np.testing.assert_array_equal(designer.get_coefficients(bank), [1, -2, 3])
    np.testing.assert_array_equal(designer.get_impulse_response("h"), [3, -2, 1, -2, 3])
    pyo.assert_optimal_termination(designer.solve(initial_coefficients=start))
    assert designer.get_coefficients(bank)[0] == 1


def test_joint_warm_start_leaves_fixed_cost_variables_alone() -> None:
    bank = FIRCoefficients(0, bounds=Bound(lower=-2, upper=2))
    view = FIRView(bank)
    cost = view.objective(L1CoefficientsObjective() + MaxNonzeroCoefficientsObjective())
    designer = JointFIRDesigner({"h": view}, cost)
    local = designer.problem._joint_contexts[view]
    local._L1_coefficients[0].fix(2)
    local._Linf_coefficients[0].fix(1)
    pyo.assert_optimal_termination(designer.solve(initial_coefficients={bank: [0]}))
    assert designer.objective_value == 3


def test_scip_receives_continuous_values_before_optimization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bank = FIRCoefficients(0, bounds=Bound(lower=0, upper=3))
    view = FIRView(bank)
    designer = JointFIRDesigner(
        {"a": view}, view.objective(LinearObjective([0], [1], [1]))
    )
    observed = []
    submit = _ScipStart._mipstart

    def record(self: _ScipStart) -> None:
        observed.extend(
            var.value
            for var in self._pyomo_var_to_solver_var_map
            if not var.is_integer()
        )
        submit(self)

    monkeypatch.setattr(_ScipStart, "_mipstart", record)
    solver = pyo.SolverFactory("scip_direct")
    solver.options["limits/nodes"] = 0
    result = designer.solve(solver, initial_coefficients={bank: [1]})
    assert 1 in observed
    assert designer.objective_value == pytest.approx(0)
    assert result.solver.termination_condition in (
        pyo.TerminationCondition.optimal,
        pyo.TerminationCondition.maxEvaluations,
    )
    assert not solver.config.warmstart_discrete_vars


def test_fixed_point_cascade_preserves_both_bank_grids() -> None:
    a = FIRCoefficients(0, fractional_bits=1, bounds=Bound(lower=0.5, upper=1))
    b = FIRCoefficients(0, fractional_bits=2, bounds=Bound(lower=0.25, upper=1))
    total = FIRView(a) * FIRView(b)
    designer = JointFIRDesigner(
        {"total": total}, total.objective(LinearObjective([0], [0.375], [1]))
    )
    result = designer.solve(initial_coefficients={a: [0.5], b: [0.5]})
    assert pyo.check_optimal_termination(result)
    assert designer.objective_value == pytest.approx(0, abs=1e-6)
    assert (2 * designer.get_coefficients(a)[0]).is_integer()
    assert (4 * designer.get_coefficients(b)[0]).is_integer()


def test_cascade_least_squares_matches_equivalent_impulse_energy() -> None:
    a = FIRCoefficients(
        2, even_symmetry=False, bounds=Bound(lower=[0, 0.5], upper=[0, 0.5])
    )
    b = FIRCoefficients(1, even_symmetry=False, bounds=Bound(lower=0.25, upper=0.25))
    total = FIRView(a) * FIRView(b)
    designer = JointFIRDesigner(
        {"total": total}, total.objective(PiecewiseQuadraticObjective([0, 1], [0]))
    )
    result = designer.solve(initial_coefficients={})
    assert pyo.check_optimal_termination(result)
    taps = np.convolve([-0.5, 0, 0.5], [-0.25, 0.25])
    np.testing.assert_allclose(designer.get_impulse_response("total"), taps)
    assert designer.objective_value == pytest.approx(np.sum(taps**2), abs=1e-7)


@pytest.mark.parametrize(
    ("method", "argument"),
    [("delay", -1), ("delay", 0.5), ("upsample", 0), ("upsample", 1.5)],
)
def test_invalid_integer_operations_rejected(method: str, argument: float) -> None:
    view = FIRView(FIRCoefficients(0))
    with pytest.raises(ValueError, match="integer"):
        getattr(view, method)(argument)


def test_unknown_bank_and_fixed_value_initializations_rejected() -> None:
    bank = FIRCoefficients(0, bounds=Bound(lower=1, upper=1))
    view = FIRView(bank)
    designer = JointFIRDesigner({"a": view}, CompoundObjective([]))
    with pytest.raises(ValueError, match="unknown bank"):
        designer.solve(initial_coefficients={FIRCoefficients(0): [1]})
    with pytest.raises(ValueError, match="fixed value"):
        designer.solve(initial_coefficients={bank: [0]})


def test_shared_subexpression_has_one_model_block() -> None:
    bank = FIRCoefficients(2, bounds=Bound(lower=0, upper=1))
    leaf = FIRView(bank)
    shared = leaf * leaf
    total = shared + shared
    designer = JointFIRDesigner(
        {"total": total, "shared": shared}, CompoundObjective([])
    )
    assert designer._nodes == (leaf, shared, total)
    assert designer.banks == (bank,)


def test_quadratic_minimax_start_initializes_error_envelope() -> None:
    bank = FIRCoefficients(0, bounds=Bound(lower=0, upper=3))
    leaf = FIRView(bank)
    designer = JointFIRDesigner(
        {"a": leaf},
        MinimaxObjective(
            [
                leaf.objective(PiecewiseQuadraticObjective([0, 1], [1])),
                leaf.objective(PiecewiseQuadraticObjective([0, 1], [2])),
            ]
        ),
    )
    solver = pyo.SolverFactory("scip_direct")
    solver.options["limits/nodes"] = 0
    designer.solve(solver, initial_coefficients={bank: [1.5]})
    assert designer.objective_value == pytest.approx(0.25)


def test_expression_gain_must_remain_representable() -> None:
    with pytest.raises(ValueError, match="gain must be finite and positive"):
        FIRDelay(1, gain=0)
    stage = FIRDelay(1, gain=1e200)
    with pytest.raises(ValueError, match="combined normalization gain"):
        _ = stage * stage
    with pytest.raises(ValueError, match="combined normalization gain"):
        _ = stage * 1e200
    with pytest.raises(ValueError, match="filter scale must be finite"):
        _ = stage * np.nan


def test_unimplemented_expression_extension_points() -> None:
    with pytest.raises(NotImplementedError):
        _GraphDisplay().to_graphviz()
    with pytest.raises(NotImplementedError):
        _ = FIRExpression().group_delay


def test_graph_display_propagates_missing_transitive_dependency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    missing = ModuleNotFoundError("missing graphviz dependency", name="dependency")
    monkeypatch.setattr(FIRDelay, "to_graphviz", Mock(side_effect=missing))
    with pytest.raises(ModuleNotFoundError) as caught:
        FIRDelay(1)._repr_svg_()
    assert caught.value is missing
