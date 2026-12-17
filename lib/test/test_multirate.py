import numpy as np
import pyomo.environ as pyo
import pytest

from fird.constraint import LinearConstraint
from fird.expression import FIRDelay
from fird.joint import FIRCoefficients, FIRView, JointFIRDesigner
from fird.multirate import (
    MultirateComponentMinimaxDesigner,
    MultirateComponentQuadraticDesigner,
    MultirateSignal,
)
from fird.objective import L1CoefficientsObjective


def test_multirate_frequency_grid_is_real_but_not_nyquist_limited() -> None:
    path = MultirateSignal().fir([0, 1])
    for evaluate in (
        path.alias_responses,
        path.image_responses,
        path.polyphase_response,
    ):
        with pytest.raises(ValueError, match="frequencies must be real"):
            evaluate(np.array([0.5 + 1j]))
        np.testing.assert_allclose(
            evaluate(iter([2.5 + 0j])), evaluate([0.5]), atol=1e-14
        )
    with pytest.raises(ValueError, match="frequencies must be real"):
        path.alias_components(np.complex128(0.5 + 1j))
    with pytest.raises(ValueError, match="frequencies must be real"):
        MultirateComponentQuadraticDesigner().add_response(path, [0.5 + 1j], [1])


@pytest.mark.parametrize("bits", [None, 2])
def test_unused_coefficients_readable_after_solver_fit(bits: int | None) -> None:
    designer = MultirateComponentQuadraticDesigner(fractional_bits=bits)
    fitted = designer.coefficient(-2, 2)
    unused = designer.coefficient(2, 3)
    seeded = designer.coefficient(-3, -1, initial=-2)
    designer.add_response(MultirateSignal().fir([fitted]), [0], [1])
    designer.solve()
    np.testing.assert_allclose(
        designer.tap_values([fitted, unused, seeded]), [1, 2, -2], atol=1e-6
    )


@pytest.mark.parametrize("limit", [-3, 0, np.nan, np.inf])
def test_constant_fit_validates_time_limit(limit: float) -> None:
    designer = MultirateComponentQuadraticDesigner()
    designer.add_response(MultirateSignal(), [0], [1])
    with pytest.raises(ValueError, match="max_time"):
        designer.solve(max_time=limit)
    assert designer.solve(max_time=0.1) == 0


def test_synthesis_design() -> None:
    x = MultirateSignal()
    m = pyo.ConcreteModel()
    m.h = pyo.Var(range(4))
    low = x.fir([1, 1]).downsample(2).upsample(2).fir([m.h[0], m.h[1]])
    high = x.fir([1, -1]).downsample(2).upsample(2).fir([m.h[2], m.h[3]])
    bank = low + high
    m.pr = bank.perfect_reconstruction(1)
    m.obj = pyo.Objective(expr=0)
    pyo.assert_optimal_termination(pyo.SolverFactory("highs").solve(m))
    np.testing.assert_allclose(
        [pyo.value(v) for v in m.h.values()], [0.5, 0.5, -0.5, 0.5]
    )
    f = np.linspace(-1, 1, 25)
    desired, alias = bank.alias_responses(f)
    np.testing.assert_allclose(desired, np.exp(-1j * np.pi * f))
    np.testing.assert_allclose(alias, 0, atol=1e-14)


def test_internal_rate_branch_against_direct_simulation() -> None:
    x = MultirateSignal()
    branch = x.downsample(3, 1).fir([2, -1]).upsample(3, 2)
    path = branch + x.delay(2)
    rows = path.phase_responses()
    for phase in range(3):
        impulse = np.zeros(18)
        impulse[phase] = 1
        output = np.pad(impulse, (2, 0))[:18]
        output[2::3] += np.convolve(impulse[1::3], [2, -1])[:6]
        expected = np.array([rows[phase].get(n - phase, 0) for n in range(18)])
        np.testing.assert_array_equal(output, expected)
    frequency = 0.31
    for alias, response in enumerate(path.alias_responses([frequency])):
        shifted = frequency + 2 * alias / 3
        # Independently evaluate the fast-clock bypass and the low-rate filter.
        expected = np.exp(-2j * np.pi * frequency) if alias == 0 else 0
        expected += (
            np.exp(1j * np.pi * (shifted - 2 * frequency))
            * (2 - np.exp(-3j * np.pi * frequency))
            / 3
        )
        np.testing.assert_allclose(response[0], expected)
        np.testing.assert_allclose(
            complex(*path.alias_components(frequency, alias)), expected
        )


def test_nonaffine_and_mismatched_clocks() -> None:
    m = pyo.ConcreteModel()
    m.h = pyo.Var()
    x = MultirateSignal()
    with pytest.raises(ValueError, match="affine"):
        x.fir([m.h]).fir([m.h])
    with pytest.raises(ValueError, match="equal sample rates"):
        _ = x + x.upsample(2)


def test_alias_only_and_fixed_infeasible_rows() -> None:
    x = MultirateSignal()
    even = x.downsample(2).upsample(2)
    odd = x.downsample(2, 1).upsample(2, 1)
    path = (even + odd).fir([2])
    assert all(pyo.value(c.body) == 0 for c in path.alias_cancellation().values())
    assert any(pyo.value(c.body) != 0 for c in path.perfect_reconstruction(0).values())


def test_internal_rate_response_design() -> None:
    model = pyo.ConcreteModel()
    model.tap = pyo.Var()
    x = MultirateSignal()
    path = x + x.upsample(2).fir([0, model.tap]).downsample(2, 1)
    real, imag = path.alias_components(0.37)
    model.target = pyo.Constraint(expr=real == 3)
    model.cost = pyo.Objective(expr=imag)
    pyo.assert_optimal_termination(pyo.SolverFactory("highs").solve(model))
    assert pyo.value(model.tap) == pytest.approx(2)
    np.testing.assert_allclose(path.alias_responses([-0.8, 0.37]), [[3, 3]])


@pytest.mark.parametrize("mu", [-0.4, 0.0, 0.35])
@pytest.mark.parametrize("offsets", [None, (2, 0, 1)])
def test_farrow_on_fast_clock(mu: float, offsets: tuple[int, ...] | None) -> None:
    branches = ([1, 2, 3, 4], [5], [-2, 1])
    path = (
        MultirateSignal()
        .upsample(3, phase=1)
        .farrow(branches, mu, tap_offsets=offsets)
        .downsample(3, phase=2)
    )
    starts = (0, 1, 1) if offsets is None else offsets
    fast = np.zeros(12)
    for p, (branch, start) in enumerate(zip(branches, starts, strict=True)):
        fast[1 + start : 1 + start + len(branch)] += mu**p * np.asarray(branch)
    f = np.linspace(-1, 1, 17)
    expected = np.polynomial.polynomial.polyval(np.exp(-1j * np.pi * f), fast[2::3])
    np.testing.assert_allclose(path.alias_responses(f)[0], expected, atol=1e-12)


def test_farrow_shared_design_variables() -> None:
    model = pyo.ConcreteModel()
    model.a = pyo.Var(range(2))
    model.targets = pyo.ConstraintList()
    branches = [[model.a[0]], [model.a[1]]]
    slow = MultirateSignal().downsample(2)
    for mu in [-0.5, 0.5]:
        path = slow.farrow(branches, mu).upsample(2)
        real, _ = path.alias_components(0)
        model.targets.add(real == (1 + 3 * mu) / 2)
    model.obj = pyo.Objective(expr=0)
    pyo.assert_optimal_termination(pyo.SolverFactory("highs").solve(model))
    np.testing.assert_allclose([pyo.value(v) for v in model.a.values()], [1, 3])
    np.testing.assert_allclose(
        slow.farrow(branches, 0.2).upsample(2).alias_responses([0]), 0.8
    )


def test_farrow_rejects_invalid_stages() -> None:
    x = MultirateSignal()
    with pytest.raises(ValueError, match="nonempty"):
        x.farrow([[]], 0)
    with pytest.raises(ValueError, match="entry per subfilter"):
        x.farrow([[1]], 0, tap_offsets=[])
    with pytest.raises(ValueError, match="finite real"):
        x.farrow([[1]], np.nan)
    with pytest.raises(ValueError, match="real tap"):
        x.farrow([[1], [1j]], 0)


def test_joint_halfband_farrow_response() -> None:
    model = pyo.ConcreteModel()
    model.a = pyo.Var(initialize=0.25)
    model.b = pyo.Var(initialize=0.75)
    x = MultirateSignal(allow_bilinear=True)
    fast = x.upsample(2).fir([model.a, 1, model.a])
    path = fast.farrow([[1], [model.b]], -0.5).downsample(2)
    combined = (path + x.delay(1)).fir([2])
    (row,) = combined.phase_responses()
    assert pyo.polynomial_degree(row[0]) == 2
    for a, b in [(0.25, 0.75), (0.4, -0.2)]:
        model.a.set_value(a)
        model.b.set_value(b)
        coefficient = 2 * a * (1 - 0.5 * b)
        np.testing.assert_allclose(
            [pyo.value(row[k]) for k in (0, 1)], [coefficient, coefficient + 2]
        )
    with pytest.raises(ValueError, match="degree two"):
        combined.fir([model.b])
    with pytest.raises(ValueError, match="allow_bilinear"):
        _ = combined + MultirateSignal()


def test_fixed_stage_local_clock_and_coefficient_interpolation() -> None:
    stage = (FIRDelay(1, gain=2) * FIRDelay(2)).upsample(2)
    slow = MultirateSignal().downsample(2).fir(stage)
    path = slow.upsample(2)
    even, odd = path.phase_responses()
    assert even[12] == 2
    assert not any(v for k, v in even.items() if k != 12)
    assert not any(odd.values())


def test_joint_view_on_local_clock_uses_owners_grid_and_variables() -> None:
    bank = FIRCoefficients(0, fractional_bits=2)
    view = FIRView(bank, period=2, cascade_filter=[1, 2, 1])
    joint = JointFIRDesigner({"stage": view}, bank.objective(L1CoefficientsObjective()))
    x = MultirateSignal(designer=joint)
    # Delay the composite, not just its nonzero core. The center-aligned
    # subtraction must place the reference impulse in the middle.
    stage = (view - FIRDelay(1)).delay(1)
    left = x.fir(stage)
    path = left + x.fir(stage)
    (row,) = path.phase_responses()
    joint.problem.constraints.add(row[1] == 1.5)
    pyo.assert_optimal_termination(joint.solve())
    np.testing.assert_allclose([pyo.value(row[k]) for k in (1, 2, 3)], [1.5, 1, 1.5])
    np.testing.assert_allclose(joint.get_coefficients(bank), [0.75])
    with pytest.raises(ValueError, match="supplied designer"):
        MultirateSignal().fir(stage)


def test_multirate_graph_preserves_shared_flow_and_stage_operations() -> None:
    pytest.importorskip("graphviz")
    x = MultirateSignal().downsample(2, 1)
    stage = FIRDelay(2).upsample(3)
    y = (x.fir(stage) + x.farrow([[1], [2]], 0.25)).upsample(2)
    source = y.to_graphviz().source
    assert source.count("Downsample 2 (phase 1)") == 1
    assert source.count("Upsample 2 (phase 0)") == 1
    assert "Farrow (order 1, mu=0.25)" in source
    assert "1/2" in source
    assert "6</SUP>" in source


def test_component_minimax_combines_alias_and_desired_samples() -> None:
    design = MultirateComponentMinimaxDesigner()
    tap = design.coefficient(-10, 10)
    path = MultirateSignal().downsample(2).upsample(2).fir([tap])
    design.add_response(path, [0], [8])
    assert design.solve() == pytest.approx(3)
    design.add_response(path, [0], [0], alias=1)
    with pytest.raises(ValueError, match="Solve"):
        design.tap_values([tap])
    assert design.solve() == pytest.approx(4)
    np.testing.assert_allclose(design.tap_values([tap]), [8])


def test_component_minimax_rejects_foreign_taps_and_empty_grid() -> None:
    design = MultirateComponentMinimaxDesigner()
    foreign = MultirateComponentMinimaxDesigner().coefficient(0, 1)
    with pytest.raises(ValueError, match="another model"):
        design.add_response(MultirateSignal().fir([foreign]), [0], [1])
    with pytest.raises(ValueError, match="nonempty grid"):
        design.add_response(MultirateSignal(), [], [])
    with pytest.raises(ValueError, match="At least one"):
        design.solve()


def test_bilinear_component_minimax_box_not_magnitude() -> None:
    design = MultirateComponentMinimaxDesigner()
    a, b = (design.coefficient(0, 1) for _ in range(2))
    path = MultirateSignal(allow_bilinear=True).fir([a]).fir([b])
    design.add_response(path, [0], [2 + 1j])
    assert design.solve() == pytest.approx(1, abs=1e-6)
    np.testing.assert_allclose(design.tap_values([a, b]), 1, atol=1e-6)


def test_weighted_quadratic_normal_equations_and_alias() -> None:
    design = MultirateComponentQuadraticDesigner()
    taps = [design.coefficient() for _ in range(2)]
    path = MultirateSignal().downsample(2).upsample(2).fir(taps)
    grid = np.array([-0.65, 0, 0.35])
    basis = np.exp(-1j * np.pi * grid[:, None] * np.arange(2)) / 2
    target = np.array([1 + 0.1j, 0.7, 0.2 - 0.8j])
    weights = np.array([1.0, 0.0, 4.0])
    design.add_response(path, grid, target, weights=weights)
    design.add_response(path, grid, np.zeros(3), alias=1, weights=0.25)
    expected = np.linalg.solve(
        (basis.conj().T @ ((weights + 0.25)[:, None] * basis)).real,
        (basis.conj().T @ (weights * target)).real,
    )
    response = basis @ expected
    cost = sum(weights * abs(response - target) ** 2 + 0.25 * abs(response) ** 2)
    assert design.solve() == pytest.approx(cost, abs=1e-8)
    np.testing.assert_allclose(design.tap_values(taps), expected, atol=1e-6)


def test_quadratic_joint_fit_and_rejected_weights() -> None:
    design = MultirateComponentQuadraticDesigner()
    a, b = (design.coefficient(0, 1) for _ in range(2))
    path = MultirateSignal(allow_bilinear=True).fir([a]).fir([b])
    design.add_response(path, [0], [2 + 1j])
    for weights in ([-1], [1, 2], np.nan):
        with pytest.raises(ValueError, match="weights"):
            design.add_response(path, [0], [8], weights=weights)
    assert design.solve() == pytest.approx(2, abs=1e-5)
    np.testing.assert_allclose(design.tap_values([a, b]), [1, 1], atol=1e-5)


def test_fixed_quadratic_response_no_solver_columns() -> None:
    design = MultirateComponentQuadraticDesigner()
    design.add_response(MultirateSignal(), [0], [3j])
    assert design.solve() == 10


@pytest.mark.parametrize(
    "designer_type",
    [MultirateComponentQuadraticDesigner, MultirateComponentMinimaxDesigner],
)
def test_exact_bank_feasibility(designer_type: type) -> None:
    design = designer_type()
    h = [[design.coefficient() for _ in range(2)] for _ in range(2)]
    bank = MultirateSignal().filter_bank([[1, 1], [1, -1]], h, factor=2)
    design.add_perfect_reconstruction(bank, 1)
    assert design.solve() == pytest.approx(0)
    np.testing.assert_allclose(
        [design.tap_values(part) for part in h], [[0.5, 0.5], [-0.5, 0.5]]
    )


def test_exact_alias_cancellation_with_sampled_fit() -> None:
    design = MultirateComponentQuadraticDesigner()
    x = MultirateSignal()
    even, odd = (design.coefficient() for _ in range(2))
    bank = x.downsample(2).fir([even]).upsample(2) + x.downsample(2, 1).fir(
        [odd]
    ).upsample(2, 1)
    design.add_alias_cancellation(bank)
    design.add_response(bank, [0], [3])
    design.solve()
    np.testing.assert_allclose(design.tap_values([even, odd]), 3, atol=1e-5)


def test_exact_bilinear_and_fixed_requirements() -> None:
    design = MultirateComponentQuadraticDesigner()
    a, b = (design.coefficient(0.25, 2) for _ in range(2))
    path = MultirateSignal(allow_bilinear=True).fir([a]).fir([b])
    design.add_perfect_reconstruction(path, delay=0, gain=2)
    assert design.solve(assert_optimal=True) == pytest.approx(0)
    assert np.prod(design.tap_values([a, b])) == pytest.approx(2, abs=1e-5)
    fixed = MultirateComponentQuadraticDesigner()
    fixed.add_perfect_reconstruction(MultirateSignal(), delay=0)
    assert fixed.solve() == pytest.approx(0)
    fixed.add_perfect_reconstruction(MultirateSignal(), delay=1)
    with pytest.raises(RuntimeError):
        fixed.solve()
    with pytest.raises(RuntimeError, match="infeasible"):
        fixed.solve(assert_optimal=True)


def test_oversampled_bank_alias_responses() -> None:
    f = np.linspace(-1, 1, 19)
    analysis = ([1, 1], [1, -0.25], [-0.5, 1])
    synthesis = ([0.5, -0.2], [1, 0.6], [0, -0.3])
    path = MultirateSignal().filter_bank(analysis, synthesis, 2)
    for r, actual in enumerate(path.alias_responses(f)):
        expected = sum(
            (a[0] + a[1] * np.exp(-1j * np.pi * (f + r)))
            * (s[0] + s[1] * np.exp(-1j * np.pi * f))
            / 2
            for a, s in zip(analysis, synthesis, strict=True)
        )
        np.testing.assert_allclose(actual, expected, atol=1e-14)
    with pytest.raises(ValueError, match="at least one"):
        MultirateSignal().filter_bank([], [], 2)
    with pytest.raises(ValueError, match="shorter"):
        MultirateSignal().filter_bank(analysis, synthesis[:2], 2)


def test_decimation_folds_two_tones_with_retained_phase() -> None:
    path = MultirateSignal().downsample(2, 1)
    f = np.array([-0.74, 0.36])
    folded = path.alias_responses(f)
    for r in range(2):
        u = f / 2 + r
        expected = np.exp(1j * np.pi * u)
        np.testing.assert_allclose(folded[r], expected / 2)
        np.testing.assert_allclose(path.image_responses(u)[0], expected)
        for frequency, gain in zip(f, expected, strict=True):
            np.testing.assert_allclose(
                complex(*path.alias_components(frequency, r)), gain / 2
            )
    with pytest.raises(ValueError, match="equal input and output"):
        path.perfect_reconstruction(0)
    with pytest.raises(ValueError, match="equal input and output"):
        path.alias_cancellation()


def test_interpolator_images_match_measured_tones() -> None:
    path = MultirateSignal().upsample(3, phase=1).fir([1, -0.4])
    u = -0.32
    tones = np.exp(1j * np.pi * u * np.arange(61))
    expanded = np.zeros(3 * len(tones), dtype=complex)
    expanded[1::3] = tones
    output = np.convolve(expanded, [1, -0.4])
    indices = np.arange(6, 180)
    for s, (image,) in enumerate(path.image_responses([u])):
        f = (u + 2 * s) / 3
        measured = np.mean(output[indices] * np.exp(-1j * np.pi * f * indices))
        np.testing.assert_allclose(image, measured, atol=1e-13)
        np.testing.assert_allclose(path.alias_responses([f])[0, 0], 3 * image)


def test_rational_polyphase_matrix_against_block_impulses() -> None:
    h = [2, -3, 5, 1, -2, 4]
    path = MultirateSignal().upsample(3, 2).fir(h).downsample(2, 1)
    f = np.array([-0.8, 0, 0.35])
    matrix = path.polyphase_response(f)
    assert matrix.shape == (3, 2, 3)
    for p in range(2):
        x = np.zeros(15)
        x[3 * p + 2] = 1
        output = np.convolve(x, h)[1::2]
        for q in range(3):
            expected = np.polynomial.polynomial.polyval(
                np.exp(-1j * np.pi * f), output[q::3]
            )
            np.testing.assert_allclose(matrix[q, p], expected)


@pytest.mark.parametrize(
    "designer_type",
    [MultirateComponentQuadraticDesigner, MultirateComponentMinimaxDesigner],
)
def test_fit_internal_rate_transfer(designer_type: type) -> None:
    design = designer_type()
    tap = design.coefficient()
    path = MultirateSignal().downsample(2, 1).fir([tap])
    f = np.array([-0.7, 0, 0.2])
    design.add_response(path, f, 1.25 * np.exp(1j * np.pi * (f / 2 + 1)), alias=1)
    design.solve()
    np.testing.assert_allclose(design.tap_values([tap]), [2.5], atol=1e-5)


@pytest.mark.parametrize(
    "designer_type",
    [MultirateComponentQuadraticDesigner, MultirateComponentMinimaxDesigner],
)
@pytest.mark.parametrize(
    ("method", "maximum"),
    [("quadratic", 1.0), ("linear", np.cos(np.pi / 8)), ("box", np.sqrt(2.0))],
)
def test_sampled_bound_geometry(
    designer_type: type, method: str, maximum: float
) -> None:
    design = designer_type()
    tap = design.coefficient(0, 3)
    path = MultirateSignal().delay(1).fir([tap])
    design.add_response(path, [0], [2])
    design.add_response_bound(path, [0.25], [0], [1], method=method, projection_count=8)
    design.solve()
    assert design.tap_values([tap])[0] == pytest.approx(maximum, abs=1e-5)


def test_sampled_bound_only_checks_fixed_alias_and_validation() -> None:
    path = MultirateSignal().downsample(2, 1)
    design = MultirateComponentQuadraticDesigner()
    for limit in ([-1], [1, 2], np.inf):
        with pytest.raises(ValueError, match="limits"):
            design.add_response_bound(path, [0], [0], limit)
    design.add_response_bound(path, [0], [-0.5], 0, alias=1, method="box")
    assert design.solve() == 0
    design.add_response_bound(path, [0], [0], 0.4, alias=1)
    with pytest.raises(RuntimeError):
        design.solve()


@pytest.mark.parametrize(
    "kind", [MultirateComponentMinimaxDesigner, MultirateComponentQuadraticDesigner]
)
def test_one_bank_two_clocks_with_stage_constraint(kind: type) -> None:
    bank = FIRCoefficients(0)
    stage, other = FIRView(bank, gain=2), FIRView(bank)
    design = kind(
        stages={"local": stage, "other": other},
        stage_constraints=stage.constraint(LinearConstraint([0], [1], [0])),
    )
    x = design.input_signal()
    free = design.coefficient()
    path = x.fir(stage) + x.upsample(2).fir(other).downsample(2).fir([2])
    design.add_response(path + x.fir([free]), [0], [9])
    design.add_response_bound(stage, [0], [2], 0, method="box")
    assert design.solve() == pytest.approx(0, abs=1e-6)
    np.testing.assert_allclose(design.tap_values(other), [2], atol=1e-6)
    np.testing.assert_allclose(design.tap_values([free]), [3], atol=1e-5)


def test_registered_grid_stage_objective_and_bare_response() -> None:
    bank = FIRCoefficients(0, fractional_bits=1)
    stage = FIRView(bank)
    design = MultirateComponentQuadraticDesigner(
        stages={"t": stage},
        stage_objective=0.1 * bank.objective(L1CoefficientsObjective()),
    )
    design.add_response(stage, [0], [0.82])
    assert design.solve() == pytest.approx(0.1324, abs=1e-6)
    np.testing.assert_allclose(design.tap_values(stage.delay(1)), [0, 1])


@pytest.mark.parametrize(
    "kind", [MultirateComponentQuadraticDesigner, MultirateComponentMinimaxDesigner]
)
def test_multirate_native_grid_bounds_and_override(kind: type) -> None:
    design = kind(fractional_bits=2)
    a = design.coefficient(-0.49, -0.01, initial=-0.25)
    b = design.coefficient(0, 2, fractional_bits=0)
    x = MultirateSignal()
    design.add_response(x.upsample(2).fir([a]).downsample(2), [0], [-0.4])
    design.add_response(x.fir([b]), [0], [0.8])
    cost = design.solve()
    expected = 0.15**2 + 0.2**2 if kind is MultirateComponentQuadraticDesigner else 0.2
    assert cost == pytest.approx(expected, abs=1e-6)
    np.testing.assert_allclose(design.tap_values([a, b]), [-0.25, 1])


def test_multirate_grid_validation_and_mixed_reconstruction() -> None:
    design = MultirateComponentQuadraticDesigner()
    for precision in [-1, True, 1.5]:
        with pytest.raises(ValueError, match="integer"):
            design.coefficient(fractional_bits=precision)
    with pytest.raises(ValueError, match="no point"):
        design.coefficient(0.02, 0.2, fractional_bits=2)
    with pytest.raises(ValueError, match="Initial coefficient"):
        design.coefficient(initial=0.1, fractional_bits=2)
    grid = design.coefficient(fractional_bits=2)
    continuous = design.coefficient()
    x = MultirateSignal()
    design.add_perfect_reconstruction(x.fir([grid + continuous]), 0, gain=0.8)
    design.add_response(x.fir([grid]), [0], [0.56])
    design.solve()
    np.testing.assert_allclose(
        design.tap_values([grid, continuous]), [0.5, 0.3], atol=1e-6
    )


def test_materialized_taps_reused_in_matched_path() -> None:
    design = MultirateComponentMinimaxDesigner()
    a = design.coefficient(0.5, 1, initial=0.75)
    b = design.coefficient(0.5, 1, initial=0.75)
    source = design.input_signal(allow_bilinear=True)
    (row,) = source.fir([a, 1]).fir([b]).phase_responses()
    tx = design.materialize_taps(row.values())
    assert tx[1] is row[1]
    assert pyo.value(tx[0]) == pytest.approx(0.75**2)
    with pytest.raises(ValueError, match="degree two"):
        source.fir([a]).fir([b]).fir([a])
    matched = source.fir(tx).fir(tx[::-1])
    design.add_response(matched, [0], [4])
    assert design.solve() == pytest.approx(0, abs=1e-6)
    np.testing.assert_allclose(design.tap_values(tx), 1, atol=1e-6)
    np.testing.assert_allclose(design.tap_values([a, b]), 1, atol=1e-6)


def test_materialized_taps_validate_before_attaching() -> None:
    design = MultirateComponentQuadraticDesigner()
    a = design.coefficient()
    other_design = MultirateComponentQuadraticDesigner()
    other = other_design.coefficient()
    with pytest.raises(ValueError, match="another model"):
        design.materialize_taps([a * a, other])
    with pytest.raises(ValueError, match="degree two"):
        design.materialize_taps([a**3])
    numeric, affine = design.materialize_taps([3, a])
    assert numeric == 3
    assert affine is a


def test_multirate_rejects_incomplete_path_and_invalid_phase() -> None:
    path = MultirateSignal()
    with pytest.raises(ValueError, match="at least one tap"):
        path.fir([])
    with pytest.raises(ValueError, match="phase must be smaller than the factor"):
        path.downsample(2, phase=2)
    with pytest.raises(ValueError, match="finite frequency vector"):
        path.polyphase_response([0, np.nan])
    with pytest.raises(ValueError, match="valid alias index"):
        path.alias_components(0.25, alias=1)
    with pytest.raises(ValueError, match="gain must be finite and nonzero"):
        path.perfect_reconstruction(delay=0, gain=0)


def test_multirate_coefficient_bounds_and_initial_value() -> None:
    designer = MultirateComponentQuadraticDesigner()
    with pytest.raises(ValueError, match="bounds must be finite and ordered"):
        designer.coefficient(0.5, -0.5)
    with pytest.raises(
        ValueError, match="Initial coefficient must lie within its bounds"
    ):
        designer.coefficient(-0.25, 0.25, initial=0.5)


def test_multirate_stage_spec_without_stages() -> None:
    with pytest.raises(ValueError, match="Register stages"):
        MultirateComponentQuadraticDesigner(stage_objective=L1CoefficientsObjective())


def test_parallel_paths_and_reconstruction_cannot_mix_models() -> None:
    first = MultirateComponentQuadraticDesigner(
        stages={"fir": FIRView(FIRCoefficients(2))}
    )
    second = MultirateComponentQuadraticDesigner(
        stages={"fir": FIRView(FIRCoefficients(2))}
    )
    with pytest.raises(ValueError, match="Parallel paths must use the same designer"):
        _ = first.input_signal() + second.input_signal()
    path = first.input_signal().fir([first.coefficient(-1, 1)])
    with pytest.raises(ValueError, match="coefficient from another model"):
        second.add_perfect_reconstruction(path, delay=0)


def test_multirate_cannot_materialize_complex_bank() -> None:
    stage = FIRView(FIRCoefficients(2, coefficient_domain="complex"))
    designer = JointFIRDesigner({"stage": stage})
    with pytest.raises(
        ValueError, match="multirate and composite expressions require real FIR views"
    ):
        MultirateSignal(designer=designer).fir(stage)


def test_filter_bank_missing_synthesis_channel() -> None:
    analysis = [[0.5, 0.5], [0.5, -0.5]]
    synthesis = [[1, 1]]
    with pytest.raises(ValueError, match="shorter"):
        MultirateSignal().filter_bank(analysis, synthesis, factor=2)
