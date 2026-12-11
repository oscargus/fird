"""Joint feasibility, response costs, coefficient identity and hardware scope."""

import io

import numpy as np
import pyomo.environ as pyo
import pytest

from fird.bound import Bound
from fird.constraint import (
    L1CoefficientsConstraint,
    LinearConstraint,
    NyquistConstraint,
    NyquistRippleConstraint,
    SPTTermConstraint,
)
from fird.joint import (
    FIRCoefficients,
    FIRTapMap,
    FIRView,
    JointFIRBoundSolver,
    JointFIRDesigner,
    UnusedCoefficientWarning,
)
from fird.objective import (
    ComplexityObjective,
    CompoundObjective,
    L1CoefficientsObjective,
    L2CoefficientsObjective,
    LinearObjective,
    MaxNonzeroCoefficientsObjective,
    MinimaxObjective,
    Objective,
    PiecewiseQuadraticObjective,
    SharingObjective,
    SPTTermObjective,
)
from fird.sharing import SharingConfig


def _solve(designer: JointFIRDesigner) -> None:
    assert pyo.check_optimal_termination(designer.solve())


@pytest.mark.parametrize(("bits", "expected"), [(None, 0.5), (0, 1), (2, 0.5)])
def test_common_minimax_optimizes_all_configurations(
    bits: int | None, expected: float
) -> None:
    bank = FIRCoefficients(0, fractional_bits=bits, bounds=Bound(lower=0, upper=3))
    a, b = FIRView(bank), FIRView(bank)
    designer = JointFIRDesigner(
        {"a": a, "b": b},
        MinimaxObjective(
            [
                a.objective(LinearObjective([0], [1], [1])),
                b.objective(LinearObjective([0], [2], [1])),
            ]
        ),
    )
    _solve(designer)
    assert designer.objective_value == pytest.approx(expected)
    np.testing.assert_array_equal(
        designer.get_impulse_response("a"), designer.get_impulse_response("b")
    )
    assert len(designer.banks) == 1
    assert len(designer.get_coefficients(bank)) == 1


@pytest.mark.parametrize("bits", [None, 2])
def test_joint_quadratic_cost_matches_integrated_error(bits: int | None) -> None:
    bank = FIRCoefficients(0, fractional_bits=bits, bounds=Bound(lower=0, upper=3))
    a, b = FIRView(bank), FIRView(bank.scaled(2), gain=2)
    designer = JointFIRDesigner(
        {"a": a, "b": b},
        a.objective(PiecewiseQuadraticObjective([0, 1], [1]))
        + b.objective(PiecewiseQuadraticObjective([0, 1], [2])),
    )
    _solve(designer)
    assert designer.get_coefficients(bank)[0] == pytest.approx(1.5, abs=1e-5)
    assert designer.objective_value == pytest.approx(0.5, abs=1e-8)


def test_quadratic_minimax_and_budget_select_scip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bank = FIRCoefficients(0, bounds=Bound(lower=0, upper=3))
    a, b = FIRView(bank), FIRView(bank)
    calls = []
    factory = pyo.SolverFactory

    def record(name: str) -> object:
        calls.append(name)
        return factory(name)

    monkeypatch.setattr(pyo, "SolverFactory", record)
    designer = JointFIRDesigner(
        {"a": a, "b": b},
        MinimaxObjective(
            [
                a.objective(PiecewiseQuadraticObjective([0, 1], [1])),
                b.objective(PiecewiseQuadraticObjective([0, 1], [2])),
            ]
        ),
        a.constraint(PiecewiseQuadraticObjective([0, 1], [1]).to_constraint(0.5)),
    )
    _solve(designer)
    assert calls == ["scip_direct"]
    assert designer.objective_value == pytest.approx(0.25, abs=1e-6)


@pytest.mark.parametrize("factor", [1, 2, 3, 4])
def test_decimation_returns_exact_shared_taps_and_gain(factor: int) -> None:
    values = np.arange(1, 8) / 16
    bank = FIRCoefficients(
        12, fractional_bits=4, bounds=Bound(lower=values, upper=values)
    )
    base = FIRView(bank)
    wide = FIRView(bank.decimate(factor), gain=1 / factor)
    designer = JointFIRDesigner({"base": base, "wide": wide}, CompoundObjective([]))
    _solve(designer)
    original = designer.get_impulse_response("base")
    np.testing.assert_array_equal(
        designer.get_impulse_response("wide"), original[::factor]
    )
    response = designer.frequency_response("wide", [0], normalized=True)[0]
    assert response == pytest.approx(factor * sum(original[::factor]))


def test_partial_sharing_across_separate_banks() -> None:
    shared = FIRCoefficients(2, bounds=Bound(lower=[0, 0.25], upper=2))
    private = FIRCoefficients(0, bounds=Bound(lower=0, upper=2))
    a = FIRView(shared)
    b = FIRView.from_taps([shared[0], private[0], shared[0]])
    designer = JointFIRDesigner(
        {"a": a, "b": b},
        shared.objective(L1CoefficientsObjective())
        + private.objective(L1CoefficientsObjective()),
        [
            a.constraint(LinearConstraint([0], [1], [0])),
            b.constraint(LinearConstraint([0], [2], [0])),
        ],
    )
    _solve(designer)
    np.testing.assert_allclose(designer.get_impulse_response("a"), [0.5, 0, 0.5])
    np.testing.assert_allclose(designer.get_impulse_response("b"), [0.5, 1, 0.5])
    assert len(designer.banks) == 2


@pytest.mark.parametrize("order", [0, 1, 2, 3, 4])
@pytest.mark.parametrize("symmetric", [False, True])
def test_all_linear_phase_parities(order: int, symmetric: bool) -> None:
    values = np.arange(order // 2 + 1, dtype=float) / 4
    bank = FIRCoefficients(
        order,
        even_symmetry=symmetric,
        fractional_bits=2,
        bounds=Bound(lower=values, upper=values),
    )
    view = FIRView(bank)
    designer = JointFIRDesigner({"h": view}, CompoundObjective([]))
    _solve(designer)
    taps = designer.get_impulse_response("h")
    assert len(taps) == order + 1
    np.testing.assert_allclose(taps, (1 if symmetric else -1) * taps[::-1])


def test_tap_combinations_masks_scaling_and_mixed_precision() -> None:
    a = FIRCoefficients(
        4, fractional_bits=1, bounds=Bound(lower=[0.5, 1, 1.5], upper=[0.5, 1, 1.5])
    )
    b = FIRCoefficients(0, fractional_bits=3, bounds=Bound(lower=0.125, upper=0.125))
    combined = FIRView.from_taps([a[0] * -0.5, a[2] + b[0], -0.5 * a[0]])
    masked = FIRView(a.mask_every(2))
    designer = JointFIRDesigner(
        {"a": FIRView(a), "c": combined, "m": masked}, CompoundObjective([])
    )
    _solve(designer)
    np.testing.assert_array_equal(
        designer.get_impulse_response("c"), [-0.75, 0.625, -0.75]
    )
    np.testing.assert_array_equal(
        designer.get_impulse_response("m"), [1.5, 0, 0.5, 0, 1.5]
    )
    np.testing.assert_array_equal(designer.get_coefficients(b), [0.125])


def test_physical_response_includes_period_cascade_and_gain() -> None:
    bank = FIRCoefficients(2, bounds=Bound(lower=[0.5, 0.25], upper=[0.5, 0.25]))
    view = FIRView(bank, period=2, cascade_filter=[0.5, 0.5], gain=0.5)
    designer = JointFIRDesigner({"h": view}, CompoundObjective([]))
    _solve(designer)
    frequencies = np.linspace(0, 1, 19)
    z = np.exp(-1j * np.pi * frequencies)
    expected = (0.25 + 0.5 * z**2 + 0.25 * z**4) * (0.5 + 0.5 * z)
    np.testing.assert_allclose(
        designer.frequency_response("h", frequencies), expected, atol=1e-15
    )
    np.testing.assert_allclose(
        designer.frequency_response("h", frequencies, normalized=True),
        2 * expected,
        atol=1e-15,
    )


def test_view_bounds_and_nyquist_constraint_propagate_to_shared_bank() -> None:
    bank = FIRCoefficients(4, fractional_bits=3, bounds=Bound(lower=-1, upper=1))
    view = FIRView(bank, bounds=Bound(lower=[0.5, 0, 0], upper=[0.5, 0, 0]))
    other = FIRView(bank.decimate(2))
    designer = JointFIRDesigner(
        {"h": view, "d": other},
        bank.objective(L1CoefficientsObjective()),
        view.constraint(NyquistConstraint(2)),
    )
    _solve(designer)
    np.testing.assert_array_equal(designer.get_coefficients(bank), [0.5, 0, 0])
    np.testing.assert_array_equal(designer.get_impulse_response("d"), [0, 0.5, 0])


@pytest.mark.parametrize("bits", [None, 2])
@pytest.mark.parametrize("source", ["bank", "joint", "view"])
def test_explicit_bounds_take_precedence_over_joint_big_m(
    bits: int | None, source: str
) -> None:
    # Include fixed, sign-definite, and switchable taps beyond the fallback.
    lower, upper = [150, -180, -200], [150, -140, 250]
    limits = Bound(lower=lower, upper=upper)
    bank = FIRCoefficients(
        4, fractional_bits=bits, bounds=limits if source == "bank" else None
    )
    alias = FIRView(bank)
    view = FIRView(bank, bounds=limits if source == "view" else None)
    filters = {"alias": alias, "h": view}
    bounds = {bank: limits} if source == "joint" else None
    constraints = [
        target.constraint(MaxNonzeroCoefficientsObjective().to_constraint(3))
        for target in (bank, alias, view)
    ]
    designer = JointFIRDesigner(
        filters,
        bank.objective(MaxNonzeroCoefficientsObjective()),
        constraints,
        bounds=bounds,
        bigM=1,
    )
    result = designer.solve(initial_coefficients={bank: [150, -140, 0]})
    pyo.assert_optimal_termination(result)
    assert designer.objective_value == 2
    endpoint_solver = JointFIRBoundSolver(filters, constraints, bounds=bounds, bigM=1)
    endpoint_solver.solve()
    np.testing.assert_allclose(endpoint_solver.get_bounds()[bank], [lower, upper])


@pytest.mark.parametrize(
    ("cost", "expected", "limit"),
    [
        (L1CoefficientsObjective(), 5, 5),
        (L1CoefficientsObjective(whole_filter=False), 3, 3),
        (L2CoefficientsObjective(), 9, 3),
        (L2CoefficientsObjective(whole_filter=False), 5, np.sqrt(5)),
        (MaxNonzeroCoefficientsObjective(), 2, 2),
        (SPTTermObjective(), 2, 2),
    ],
)
def test_bank_cost_counts_symmetry_copies_only_for_full_norms(
    cost: Objective, expected: int, limit: float
) -> None:
    # Physical taps [2, 1, 2] come from two stored one-digit coefficients.
    bank = FIRCoefficients(
        2, fractional_bits=0, bounds=Bound(lower=[1, 2], upper=[1, 2])
    )
    view = FIRView(bank)
    designer = JointFIRDesigner(
        {"base": view, "alias": FIRView(bank)},
        bank.objective(cost),
        bank.constraint(cost.to_constraint(limit)),
    )
    _solve(designer)
    assert designer.objective_value == pytest.approx(expected)


def test_late_fix_replaces_fallback_in_aliased_views_only_while_fixed() -> None:
    bank = FIRCoefficients(0)
    view = FIRView(bank)
    designer = JointFIRDesigner(
        {"h": view}, view.objective(MaxNonzeroCoefficientsObjective()), bigM=1
    )
    var = designer.problem._joint_contexts[bank]._coefficients[0]
    for fixed in (150, -180):
        var.fix(fixed)
        pyo.assert_optimal_termination(designer.solve(warm_start=True))
        assert designer.objective_value == 1
        assert designer.get_impulse_response("h")[0] == fixed
    var.unfix()
    _solve(designer)
    assert designer.objective_value == 0
    assert var.bounds == (None, None)


def test_bank_and_view_spt_counts_have_explicit_scope() -> None:
    bank = FIRCoefficients(
        2, fractional_bits=0, bounds=Bound(lower=[3, 3], upper=[3, 3])
    )
    a, b = FIRView(bank), FIRView(bank.decimate(2))
    designer = JointFIRDesigner(
        {"a": a, "b": b},
        bank.objective(SPTTermObjective())
        + a.objective(SPTTermObjective())
        + b.objective(SPTTermObjective()),
    )
    _solve(designer)
    assert designer.objective_value == 10


@pytest.mark.parametrize("approach", ["csd", "ordered", "hypergraph"])
def test_bank_sharing_excludes_structural_adders_and_reuses_graph(
    approach: str,
) -> None:
    bank = FIRCoefficients(
        2, fractional_bits=0, bounds=Bound(lower=[13, 15], upper=[13, 15])
    )
    view = FIRView(bank)
    cost = bank.objective(
        SharingObjective(config=SharingConfig(approach=approach, max_adders=3))
    )
    budget = cost.to_constraint(3)
    assert budget.to_objective().target is bank
    designer = JointFIRDesigner(
        {"h": view},
        cost
        + view.objective(
            SharingObjective(config=SharingConfig(approach=approach, max_adders=3))
        ),
        budget,
    )
    _solve(designer)
    assert designer.objective_value == (8 if approach == "csd" else 6)
    model = designer.problem._joint_contexts[bank]._problem
    cache = model._sharing_costs if approach == "csd" else model._graph_costs
    assert len(cache) == 1


def test_bank_nonzero_l1_and_spt_budgets_and_conversions() -> None:
    bank = FIRCoefficients(2, fractional_bits=2, bounds=Bound(lower=0, upper=1))
    view = FIRView(bank)
    budget = bank.objective(MaxNonzeroCoefficientsObjective()).to_constraint(1)
    designer = JointFIRDesigner(
        {"h": view},
        budget.to_objective(),
        [
            budget,
            bank.constraint(SPTTermConstraint(per_coefficient_terms=1)),
            bank.constraint(L1CoefficientsConstraint(1)),
            view.constraint(LinearConstraint([0], [1], [0])),
        ],
    )
    _solve(designer)
    assert designer.objective_value == 1
    assert np.count_nonzero(designer.get_coefficients(bank)) == 1


def test_joint_bound_solver_intersects_all_views_and_exports_reusable_bounds() -> None:
    bank = FIRCoefficients(0, fractional_bits=4, bounds=Bound(lower=0, upper=2))
    a, b = FIRView(bank), FIRView(bank, gain=0.5)
    filters = {"a": a, "b": b}
    constraints = [
        a.constraint(LinearConstraint([0], [1], [0.4])),
        b.constraint(LinearConstraint([0], [1], [0.5])),
    ]
    solver = JointFIRBoundSolver(filters, constraints)
    with pytest.raises(RuntimeError, match="Call solve"):
        solver.to_bound()
    stream = io.StringIO()
    results = solver.solve(log=stream)
    assert len(results) == 2
    assert "minimum bank_0.FilterTap[0]" in stream.getvalue()
    lower, upper = solver.get_bounds()[bank]
    np.testing.assert_array_equal(lower, [0.625])
    np.testing.assert_array_equal(upper, [0.75])
    designer = JointFIRDesigner(
        filters,
        bank.objective(L1CoefficientsObjective()),
        constraints,
        bounds=solver.to_bound(),
    )
    _solve(designer)
    np.testing.assert_array_equal(designer.get_coefficients(bank), [0.625])


def test_joint_bounds_count_each_bank_variable_once_and_preserve_sources() -> None:
    bank = FIRCoefficients(2, bounds=Bound(lower=0, upper=1))
    a, b = FIRView(bank), FIRView(bank)
    solver = JointFIRBoundSolver(
        {"a": a, "b": b}, a.constraint(LinearConstraint([0], [1], [0]))
    )
    assert len(solver.solve()) == 4
    lower, upper = solver.get_bounds()[bank]
    np.testing.assert_allclose(lower, [0, 0])
    np.testing.assert_allclose(upper, [1, 0.5])


def test_joint_logging_and_native_option_restoration() -> None:
    bank = FIRCoefficients(0, bounds=Bound(lower=1, upper=1))
    view = FIRView(bank)
    designer = JointFIRDesigner({"h": view}, CompoundObjective([]))
    stream = io.StringIO()
    solver = pyo.SolverFactory("highs")
    solver.options["output_flag"] = False
    _ = designer.solve(solver, log=stream, verbose=True)
    assert solver.options["output_flag"] is False
    assert "Solving 1 FIR views" in stream.getvalue()
    assert "Fixed bank_0.FilterTap[0]" in stream.getvalue()
    assert "Coefficient bounds:" in stream.getvalue()
    assert "Bounds for bank_0.FilterTap[0]" in stream.getvalue()
    assert not stream.closed


@pytest.mark.parametrize(
    "kwargs",
    [
        {"filter_order": -1},
        {"filter_order": True},
        {"filter_order": 0, "fractional_bits": -1},
    ],
)
def test_invalid_bank_settings(kwargs: dict) -> None:
    with pytest.raises(ValueError, match="integer"):
        FIRCoefficients(**kwargs)


def test_invalid_views_bindings_and_maps() -> None:
    bank = FIRCoefficients(4)
    a, b = FIRView(bank), FIRView(bank)
    with pytest.raises(ValueError, match="structurally"):
        FIRView(bank.decimate(3))
    with pytest.raises(ValueError, match="factor"):
        bank.decimate(0)
    with pytest.raises(ValueError, match="offset"):
        bank.mask_every(2, offset=2)
    with pytest.raises(ValueError, match="nonempty"):
        FIRTapMap([])
    with pytest.raises(TypeError, match="references"):
        FIRView.from_taps([1])
    with pytest.raises(ValueError, match="finite"):
        bank.scaled(np.nan)
    with pytest.raises(ValueError, match="gain"):
        FIRView(bank, gain=0)
    with pytest.raises(TypeError, match="bank objectives"):
        bank.objective(PiecewiseQuadraticObjective([0, 1], [0]))
    with pytest.raises(TypeError, match="bank objectives"):
        bank.objective(ComplexityObjective())
    with pytest.raises(TypeError, match="bank constraints"):
        bank.constraint(NyquistConstraint(2))
    with pytest.raises(ValueError, match="not present"):
        JointFIRDesigner({"a": a}, b.objective(L1CoefficientsObjective()))
    with pytest.raises(TypeError, match="bound to a view"):
        JointFIRDesigner({"a": a}, L1CoefficientsObjective())
    with pytest.raises(TypeError, match="bound to a view"):
        JointFIRDesigner(
            {"a": a}, a.objective(L1CoefficientsObjective()), NyquistConstraint(2)
        )


def test_bank_compound_minimax_objective() -> None:
    bank = FIRCoefficients(0, bounds=Bound(lower=0, upper=1))
    view = FIRView(bank)
    cost = bank.objective(
        MinimaxObjective([L1CoefficientsObjective(), 2 * L1CoefficientsObjective()])
    )
    designer = JointFIRDesigner(
        {"h": view}, cost, view.constraint(LinearConstraint([0], [0.5], [0]))
    )
    _solve(designer)
    assert designer.objective_value == pytest.approx(1)


def test_statistics_count_independents_once_and_use_physical_grid() -> None:
    bank = FIRCoefficients(
        4, fractional_bits=2, bounds=Bound(lower=[0, 0.25, 0.5], upper=[0, 0.5, 0.5])
    )
    a, b = FIRView(bank), FIRView(bank.decimate(2))
    designer = JointFIRDesigner({"a": a, "b": b}, CompoundObjective([]))
    statistics = designer.get_coefficient_statistics(bank)
    assert len(statistics) == 3
    assert [entry["value_count"] for entry in statistics] == [1, 2, 1]
    assert statistics[2]["fixed_value"] == 0.5


def test_identically_configured_banks_remain_independent() -> None:
    a = FIRCoefficients(0, bounds=Bound(lower=0, upper=2))
    b = FIRCoefficients(0, bounds=Bound(lower=0, upper=2))
    left, right = FIRView(a), FIRView(b)
    designer = JointFIRDesigner(
        {"a": left, "b": right},
        CompoundObjective([]),
        [
            left.constraint(LinearConstraint([0], [1], [0])),
            right.constraint(LinearConstraint([0], [2], [0])),
        ],
    )
    _solve(designer)
    np.testing.assert_array_equal(designer.get_coefficients(a), [1])
    np.testing.assert_array_equal(designer.get_coefficients(b), [2])


def test_configuration_is_immutable_and_filter_names_are_snapshotted() -> None:
    bank = FIRCoefficients(0)
    view = FIRView(bank)
    filters = {"a": view}
    designer = JointFIRDesigner(filters, CompoundObjective([]))
    filters.clear()
    assert designer.filters["a"] is view
    with pytest.raises(AttributeError, match="immutable"):
        bank.fractional_bits = 2
    with pytest.raises(AttributeError, match="immutable"):
        view.gain = 2


def test_view_hardware_cost_matches_independent_designer() -> None:
    bank = FIRCoefficients(
        4, fractional_bits=0, bounds=Bound(lower=[3, 0, 1], upper=[3, 0, 1])
    )
    view = FIRView(bank)
    designer = JointFIRDesigner({"h": view}, view.objective(ComplexityObjective()))
    _solve(designer)
    # One multiplier adder, one pre-adder, one accumulator, four registers.
    assert designer.objective_value == 7


def test_antisymmetric_quadratic_cost_matches_direct_response_integral() -> None:
    bank = FIRCoefficients(
        3, even_symmetry=False, bounds=Bound(lower=[0.25, 0.5], upper=[0.25, 0.5])
    )
    view = FIRView(bank)
    designer = JointFIRDesigner(
        {"h": view}, view.objective(PiecewiseQuadraticObjective([0, 1], [0]))
    )
    _solve(designer)
    # Parseval: the full-band energy equals the sum of squared real taps.
    assert designer.objective_value == pytest.approx(0.625)


def test_bank_sharing_budget_does_not_include_structural_adders() -> None:
    bank = FIRCoefficients(
        2, fractional_bits=0, bounds=Bound(lower=[13, 15], upper=[13, 15])
    )
    view = FIRView(bank)
    cost = bank.objective(SharingObjective(config=SharingConfig(max_adders=2)))
    designer = JointFIRDesigner(
        {"h": view}, CompoundObjective([]), cost.to_constraint(2)
    )
    _solve(designer)


def test_spt_budgets_can_fix_shared_coefficients_before_solve() -> None:
    bank = FIRCoefficients(0, fractional_bits=0, bounds=Bound(lower=3, upper=4))
    view = FIRView(bank)
    designer = JointFIRDesigner(
        {"h": view},
        bank.objective(L1CoefficientsObjective()),
        bank.constraint(SPTTermConstraint(per_coefficient_terms=1)),
    )
    _solve(designer)
    np.testing.assert_array_equal(designer.get_coefficients(bank), [4])


def test_failed_joint_bounds_cannot_be_exported() -> None:
    bank = FIRCoefficients(0, bounds=Bound(lower=0, upper=2))
    a, b = FIRView(bank), FIRView(bank)
    solver = JointFIRBoundSolver(
        {"a": a, "b": b},
        [
            a.constraint(LinearConstraint([0], [1], [0])),
            b.constraint(LinearConstraint([0], [2], [0])),
        ],
    )
    with pytest.raises(RuntimeError, match="Could not solve"):
        solver.solve()
    with pytest.raises(RuntimeError, match="Call solve"):
        solver.to_bound()


def test_decimated_only_family_can_read_unused_prototype_coefficients() -> None:
    bank = FIRCoefficients(4, fractional_bits=2, bounds=Bound(lower=-1, upper=1))
    view = FIRView(bank.decimate(2))
    with pytest.warns(UnusedCoefficientWarning, match=r"bank_0.FilterTap\[1\]"):
        designer = JointFIRDesigner(
            {"d": view},
            CompoundObjective([]),
            view.constraint(LinearConstraint([0], [1], [0])),
        )
    _solve(designer)
    coefficients = designer.get_coefficients(bank)
    assert coefficients[1] == 0
    assert designer.problem._joint_contexts[bank]._coefficients[1].fixed
    assert np.all(np.isfinite(coefficients))
    np.testing.assert_array_equal(
        designer.get_impulse_response("d"),
        [coefficients[2], coefficients[0], coefficients[2]],
    )


@pytest.mark.parametrize("bits", [None, 2])
@pytest.mark.parametrize("override", [False, True])
@pytest.mark.parametrize("interval", [(0.25, 1), (-1, -0.25), (0.5, 0.5)])
def test_unused_coefficients_reject_bounds_excluding_zero(
    bits: int | None, override: bool, interval: tuple[float, float]
) -> None:
    low, high = interval
    bound = Bound(lower=[-1, low, -1], upper=[1, high, 1])
    bank = FIRCoefficients(4, fractional_bits=bits, bounds=None if override else bound)
    view = FIRView(bank.decimate(2))
    with pytest.raises(ValueError, match=r"Unused coefficient bank_0.FilterTap\[1\]"):
        JointFIRDesigner(
            {"d": view},
            CompoundObjective([]),
            bounds={bank: bound} if override else None,
        )


@pytest.mark.parametrize(
    "cost",
    [L1CoefficientsObjective(), MaxNonzeroCoefficientsObjective(), SPTTermObjective()],
)
def test_bank_costs_and_statistics_use_zero_for_unused_coefficients(
    cost: Objective,
) -> None:
    bank = FIRCoefficients(4, fractional_bits=2, bounds=Bound(lower=-1, upper=1))
    view = FIRView(bank.decimate(2))
    with pytest.warns(UnusedCoefficientWarning):
        designer = JointFIRDesigner(
            {"d": view},
            bank.objective(cost),
            view.constraint(LinearConstraint([0], [1], [0])),
        )
    _solve(designer)
    assert designer.get_coefficients(bank)[1] == 0
    statistics = designer.get_coefficient_statistics(bank)
    assert statistics[1]["value_count"] == 1
    assert statistics[1]["fixed_value"] == 0
    local = designer.problem._joint_contexts[bank]
    if local._Linf_coefficients is not None:
        assert local._Linf_coefficients[1].fixed
        assert pyo.value(local._Linf_coefficients[1]) == 0


def test_unused_coefficients_have_zero_joint_bound_endpoints() -> None:
    bank = FIRCoefficients(4)
    view = FIRView(bank.decimate(2))
    with pytest.warns(UnusedCoefficientWarning):
        solver = JointFIRBoundSolver(
            {"d": view}, view.constraint(L1CoefficientsConstraint(1))
        )
    solver.solve()
    lower, upper = solver.get_bounds()[bank]
    assert lower[1] == upper[1] == 0


def test_coefficients_used_by_another_view_are_not_fixed() -> None:
    bank = FIRCoefficients(4, bounds=Bound(lower=[0, 0.5, 0], upper=1))
    designer = JointFIRDesigner(
        {"d": FIRView(bank.decimate(2)), "base": FIRView(bank)},
        bank.objective(L1CoefficientsObjective()),
    )
    _solve(designer)
    assert designer.get_coefficients(bank)[1] == pytest.approx(0.5)


def test_cancelled_references_do_not_make_a_coefficient_used() -> None:
    bank = FIRCoefficients(4)
    view = FIRView.from_taps([bank[0], bank[1] - bank[1], bank[2], 0, bank[0]])
    with pytest.warns(UnusedCoefficientWarning, match=r"FilterTap\[1\]"):
        designer = JointFIRDesigner({"d": view}, CompoundObjective([]))
    assert designer.problem._joint_contexts[bank]._coefficients[1].fixed


def test_nyquist_specifications_on_stage_and_cascade() -> None:
    bank = FIRCoefficients(4)
    stage = FIRView(bank)
    # A two-sample interpolation changes the zero-ISI spacing from 2 to 4.
    # The normalized center stays 1/2, so the scaled copy must halve it.
    # Instead use a unit-gain FIR cascade with fixed physical tap 1/2.
    half = FIRView(FIRCoefficients(0, bounds=Bound(lower=0.5, upper=0.5)))
    overall = stage.upsample(2) * half
    design = JointFIRDesigner(
        {"overall": overall},
        stage.objective(LinearObjective([0], [1], [1])),
        [
            stage.constraint(NyquistConstraint(2)),
            overall.constraint(NyquistConstraint(4)),
            overall.constraint(NyquistRippleConstraint(4, [0, 0.3, 1], 0)),
        ],
    )
    _solve(design)
    np.testing.assert_allclose(
        design.get_impulse_response("overall")[::4], [0, 0.25, 0], atol=1e-8
    )


def test_composite_bound_on_shared_bank_and_view() -> None:
    bank = FIRCoefficients(0)
    stage = FIRView(bank)
    ripple = MinimaxObjective(
        [
            stage.objective(LinearObjective([0], [1], [1])),
            bank.objective(L1CoefficientsObjective()) * 0.25,
        ]
    )
    design = JointFIRDesigner(
        {"stage": stage},
        bank.objective(L1CoefficientsObjective()),
        ripple.to_constraint(0.25),
    )
    _solve(design)
    np.testing.assert_allclose(design.get_coefficients(bank), [0.75])


def test_joint_rejects_conflicting_bank_symmetry_and_bounds() -> None:
    with pytest.raises(ValueError, match="specify symmetry or even_symmetry, not both"):
        FIRCoefficients(4, symmetry="even", even_symmetry=True)
    with pytest.raises(ValueError, match="invalid joint bank symmetry"):
        FIRCoefficients(4, symmetry="conjugate")
    with pytest.raises(TypeError, match="bounds must be a ComplexBound"):
        FIRCoefficients(4, coefficient_domain="complex", bounds=Bound(lower=-1))
    bank = FIRCoefficients(4, coefficient_domain="complex")
    with pytest.raises(TypeError, match="bounds must be a ComplexBound"):
        FIRView(bank, bounds=Bound(lower=-1))


def test_joint_view_rejects_missing_cascade_sample_and_bad_decimation_phase() -> None:
    bank = FIRCoefficients(4)
    with pytest.raises(ValueError, match="cascade_filter must be a finite nonempty"):
        FIRView(bank, cascade_filter=[0.25, np.nan, 0.25])
    with pytest.raises(ValueError, match="offset must be smaller than factor"):
        bank.decimate(2, offset=2)


def test_joint_model_requires_named_views_and_participating_bounds() -> None:
    bank = FIRCoefficients(2)
    views = {"fir": FIRView(bank)}
    with pytest.raises(ValueError, match="filters must be a nonempty mapping"):
        JointFIRDesigner({})
    with pytest.raises(TypeError, match="filters must map nonempty strings"):
        JointFIRDesigner({"fir": bank})
    with pytest.raises(ValueError, match="bigM must be finite and positive"):
        JointFIRDesigner(views, bigM=0)
    with pytest.raises(ValueError, match="bounds must map participating banks"):
        JointFIRDesigner(views, bounds={FIRCoefficients(2): Bound(lower=-1)})


def test_joint_bound_solver_requires_variables() -> None:
    with pytest.raises(ValueError, match="at least one coefficient bank"):
        JointFIRBoundSolver({"stage": FIRView.from_taps([0, 0, 0])})


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({}, "require fixed-point coefficients"),
        ({"fractional_bits": 4}, "require finite bank bounds"),
        ({"coefficient_domain": "complex"}, "require a real coefficient bank"),
    ],
)
def test_joint_candidate_statistics_require_finite_real_grid(
    options: dict, message: str
) -> None:
    bank = FIRCoefficients(2, **options)
    designer = JointFIRDesigner({"fir": FIRView(bank)})
    with pytest.raises(ValueError, match=message):
        designer.get_coefficient_statistics(bank)


def test_composed_views_require_linear_phase() -> None:
    complex_view = FIRView(FIRCoefficients(4, coefficient_domain="complex"))
    with pytest.raises(
        ValueError, match="linear-phase interconnections require real FIR views"
    ):
        complex_view.delay(1)
    view = FIRView(FIRCoefficients(4), cascade_filter=[0.25, 0.5])
    with pytest.raises(ValueError, match="require a linear-phase known cascade"):
        view.delay(1)


def test_joint_tap_weights_cannot_overflow_in_combinations() -> None:
    tap = FIRCoefficients(2)[0] * 1e308
    with pytest.raises(ValueError, match="tap weights must be finite"):
        _ = 2 * tap
    with pytest.raises(ValueError, match="tap weights must be finite"):
        _ = tap + tap


def test_joint_rejects_swapped_specification_roles() -> None:
    view = FIRView(FIRCoefficients(2))
    objective = LinearObjective([0], [1], [1])
    limit = objective.to_constraint(0.1)
    for target in (view, view.delay(1)):
        with pytest.raises(TypeError, match="objective must be an Objective"):
            target.objective(limit)
        with pytest.raises(TypeError, match="constraint must be a Constraint"):
            target.constraint(objective)
    with pytest.raises(TypeError, match="objective must be an Objective"):
        JointFIRDesigner({"fir": view}, limit)
    total = view * view
    with pytest.raises(TypeError, match="bind coefficient and hardware costs to banks"):
        JointFIRDesigner({"total": total}, total.objective(ComplexityObjective()))


def test_joint_bounds_cannot_export_magnitude_as_a_component() -> None:
    bank = FIRCoefficients(2, bounds=Bound(lower=-1, upper=1))
    solver = JointFIRBoundSolver({"fir": FIRView(bank)})
    solver.solve()
    with pytest.raises(ValueError, match="component must be 'real' or 'imag'"):
        solver.get_bounds(component="magnitude")


def test_joint_bank_rejects_precision_as_domain_and_symmetry_as_flag() -> None:
    with pytest.raises(ValueError, match="coefficient_domain must be"):
        FIRCoefficients(4, coefficient_domain="fixed")
    with pytest.raises(TypeError, match="even_symmetry must be a bool"):
        FIRCoefficients(4, even_symmetry="even")
