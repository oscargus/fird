"""Regression tests for named FIR interconnections."""

import numpy as np
import pyomo.environ as pyo
import pytest

from fird.bound import Bound
from fird.joint import FIRCoefficients, FIRView, JointFIRDesigner
from fird.objective import CompoundObjective, LinearObjective
from fird.structures import (
    FIRStructure,
    frm,
    interpolated_fir,
    sharpened_fir,
    tapped_cascade,
)


def _response(network: FIRStructure) -> np.ndarray:
    design = JointFIRDesigner(network.filters, CompoundObjective([]))
    return design.get_impulse_response("total")


def test_structure_requires_total() -> None:
    with pytest.raises(ValueError, match="total"):
        FIRStructure({"stage": FIRView(FIRCoefficients(0))}, {})


def test_final_rate_spacings() -> None:
    network = interpolated_fir([[1, 2, 1], [1, -1], [2, 2]], spacings=[5, 2, 1])
    first = np.zeros(11)
    first[::5] = [1, 2, 1]
    expected = np.convolve(np.convolve(first, [1, 0, -1]), [2, 2])
    np.testing.assert_array_equal(_response(network), expected)


def test_nested_frm_complement_gain_and_alignment() -> None:
    bank = FIRCoefficients(0, bounds=Bound(lower=1, upper=1))
    inner = frm(FIRView(bank, gain=2), [1, 2, 1], [3], factor=1)
    # Inner direct branch [1, 2, 1] plus delayed complement (2-1)*3.
    outer = frm(inner.total, [2], [1], factor=2)
    design = JointFIRDesigner(outer.filters, CompoundObjective([]))
    pyo.assert_optimal_termination(design.solve(initial_coefficients={bank: [1]}))
    np.testing.assert_allclose(design.get_impulse_response("total"), [1, 0, 7, 0, 1])
    assert inner.banks["model"] is bank


def test_tapped_fixed_and_shared() -> None:
    fixed = tapped_cascade(stage=[1, 2, 1], repeats=2)
    design = JointFIRDesigner(
        fixed.filters, fixed.total.objective(LinearObjective([0], [1], [1]))
    )
    assert design.is_convex()
    assert all(
        c.body.polynomial_degree() <= 1
        for c in design.problem.component_data_objects(pyo.Constraint, active=True)
    )
    assert set(fixed.banks) == {"weight_0", "weight_1", "weight_2"}
    direct = tapped_cascade(stage=[1, 2, 1], repeats=2, weights=[[3], [2], [1]])
    np.testing.assert_array_equal(_response(direct), [1, 6, 13, 6, 1])
    shared = tapped_cascade(stage=4, repeats=2)
    separate = tapped_cascade(stages=[4, 4])
    assert len(shared.banks) == 4
    assert separate.banks["stage_0"] is not separate.banks["stage_1"]


def test_incompatible_inputs() -> None:
    with pytest.raises(ValueError, match="integer model"):
        frm(3, 0, 0, factor=1)
    with pytest.raises(ValueError, match="whole number"):
        tapped_cascade(stage=1)
    with pytest.raises(ValueError, match="real tap vector"):
        interpolated_fir([[1j]], spacings=[1])
    with pytest.raises(ValueError, match="one weight"):
        tapped_cascade(stage=2, weights=[0])


@pytest.mark.parametrize(
    ("m", "n", "coefficients"),
    [(1, 1, [0, 0, 3, -2]), (2, 1, [0, 0, 6, -8, 3]), (0, 0, [0, 1])],
)
def test_sharpening_polynomial(m: int, n: int, coefficients: list[int]) -> None:
    taps = [0.2, 0.6, 0.2]
    network = sharpened_fir(taps, passband_order=m, stopband_order=n)
    omega = np.linspace(0, np.pi, 151)
    amplitude = 0.6 + 0.4 * np.cos(omega)
    delay = m + n + 1
    expected = np.polynomial.polynomial.polyval(amplitude, coefficients)
    response = _response(network)
    actual = np.exp(-1j * np.outer(omega, np.arange(len(response)) - delay)) @ response
    np.testing.assert_allclose(actual, expected, atol=1e-14)
    assert network.total.group_delay == delay


def test_sharpening_shared_gain() -> None:
    bank = FIRCoefficients(0, bounds=Bound(lower=1, upper=1))
    network = sharpened_fir(FIRView(bank, gain=2))
    assert network.banks == {"prototype": bank}
    assert network.total.normalization_gain == 8
    design = JointFIRDesigner(network.filters, CompoundObjective([]))
    pyo.assert_optimal_termination(design.solve(initial_coefficients={bank: [1]}))
    np.testing.assert_allclose(design.get_impulse_response("total"), [4])


def test_sharpening_restrictions() -> None:
    with pytest.raises(ValueError, match="symmetric prototype"):
        sharpened_fir([1, 0, -1])
    with pytest.raises(ValueError, match="integer group delay"):
        sharpened_fir([1, 1])
    with pytest.raises(ValueError, match="passband_order"):
        sharpened_fir(2, passband_order=-1)
    np.testing.assert_array_equal(
        _response(sharpened_fir([1, 1], passband_order=0)), [1, 2, 1]
    )


def test_interpolated_fir_missing_spacing() -> None:
    with pytest.raises(ValueError, match="one spacing per stage"):
        interpolated_fir([[1, 2, 1], [1, 1]], spacings=[2])


def test_structure_rejects_incomplete_fixed_stage() -> None:
    with pytest.raises(
        ValueError, match="fixed taps must be symmetric or antisymmetric"
    ):
        interpolated_fir([[0.25, 0.5]], spacings=[1])
    with pytest.raises(ValueError, match="fixed taps must be finite"):
        interpolated_fir([[0.25, np.nan, 0.25]], spacings=[1])


def test_tapped_cascade_rejects_ambiguous_stages_or_delayed_weight() -> None:
    with pytest.raises(ValueError, match="provide stage with repeats or"):
        tapped_cascade(stage=[1, 2, 1], stages=[[1, 1]])
    with pytest.raises(ValueError, match="weights must be order-zero stages"):
        tapped_cascade(stage=[1, 2, 1], weights=[1, [1, 1]])


def test_frm_masks_cannot_align_half_sample_delay() -> None:
    with pytest.raises(ValueError, match="branch alignment requires a whole number"):
        frm([1, 2, 1], [1, 1], [1], factor=2)
