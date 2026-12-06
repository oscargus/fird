import numpy as np
import pyomo.environ as pyo
import pytest

from fird.bound import Bound, FarrowBound
from fird.constraint import LinearConstraint
from fird.designer import FarrowDesigner, FIRDesigner
from fird.farrow import FarrowFilterOrderObjective
from fird.objective import FilterOrderObjective


@pytest.mark.parametrize("upper_order", [8, 9])
@pytest.mark.parametrize("fractional_bits", [None, 3])
@pytest.mark.parametrize("even_symmetry", [True, False])
def test_fir_order_uses_support_not_amplitude(
    upper_order: int, fractional_bits: int | None, even_symmetry: bool
) -> None:
    designer = FIRDesigner(
        upper_order,
        FilterOrderObjective(),
        bounds=Bound(lower=[0, 0, 0.125, 0, 0], upper=1),
        fractional_bits=fractional_bits,
        even_symmetry=even_symmetry,
    )
    assert pyo.check_optimal_termination(designer.solve())
    expected_order = 4 + upper_order % 2
    assert designer.objective_value == expected_order
    response = designer.get_impulse_response()
    assert len(response) == upper_order + 1
    active = np.flatnonzero(np.abs(response) > 1e-7)
    assert active[-1] - active[0] == expected_order
    assert designer._problem.FilterOrder.ub == upper_order
    assert designer._problem.objective.expr.polynomial_degree() == 1


@pytest.mark.parametrize(("upper_order", "expected"), [(8, 2), (9, 3)])
def test_fir_response_specification_minimum(upper_order: int, expected: int) -> None:
    # A center tap/pair alone cannot meet both samples. One more pair suffices.
    designer = FIRDesigner(
        upper_order,
        FilterOrderObjective(),
        LinearConstraint([0, 0.5], [1, 0], [0.01, 0.01]),
        bounds=Bound(lower=-1, upper=1),
    )
    assert pyo.check_optimal_termination(designer.solve())
    assert designer.objective_value == expected
    model = designer._problem
    center, outer = model.FilterTap[0].value, model.FilterTap[1].value
    dc = 2 * (center + outer) if upper_order % 2 else center + 2 * outer
    half_nyquist = (
        2 * (center * np.cos(np.pi / 4) + outer * np.cos(3 * np.pi / 4))
        if upper_order % 2
        else center
    )
    assert abs(dc - 1) <= 0.010001
    assert abs(half_nyquist) <= 0.010001


@pytest.mark.parametrize("upper_order", [0, 1, 8, 9])
def test_fir_zero_filter_order(upper_order: int) -> None:
    designer = FIRDesigner(
        upper_order, FilterOrderObjective(), bounds=Bound(lower=0, upper=0)
    )
    assert pyo.check_optimal_termination(designer.solve())
    assert designer.objective_value == 0


def test_fir_requires_indicators() -> None:
    with pytest.raises(ValueError, match="Linf_coefficients"):
        FilterOrderObjective().add_to_problem(pyo.ConcreteModel(), None)


@pytest.mark.parametrize(("aggregation", "expected"), [("total", 4), ("maximum", 3)])
@pytest.mark.parametrize("fractional_bits", [None, 0, [0, None]])
def test_farrow_total_and_maximum_tradeoff(
    aggregation: str, expected: int, fractional_bits: object
) -> None:
    # Alternatives have branch orders (4, 0) and (3, 3). The objectives differ.
    designer = FarrowDesigner(
        [5, 5],
        FarrowFilterOrderObjective(aggregation),
        bounds=FarrowBound(lower=0, upper=1),
        fractional_bits=fractional_bits,
        tap_offsets=[2, 7],
    )
    model = designer.problem
    model.constraints.add(designer.coefficient(0, 4) + designer.coefficient(0, 3) == 1)
    model.constraints.add(designer.coefficient(1, 3) == designer.coefficient(0, 3))
    assert pyo.check_optimal_termination(designer.solve())
    assert designer.objective_value == expected
    assert designer.coefficient(0, 4)() == (1 if aggregation == "total" else 0)
    assert [len(branch) for branch in designer.get_subfilters()] == [5, 5]
    assert all(c.body.polynomial_degree() <= 1 for c in model.constraints.values())


@pytest.mark.parametrize("symmetry", ["even", "odd"])
@pytest.mark.parametrize(("length", "tap", "expected"), [(9, 3, 2), (8, 3, 1)])
def test_farrow_symmetric_order(
    symmetry: str, length: int, tap: int, expected: int
) -> None:
    designer = FarrowDesigner(
        [length],
        FarrowFilterOrderObjective(),
        bounds=FarrowBound(lower=-1, upper=1),
        symmetry=[symmetry],
    )
    designer.problem.coefficients[0, tap].fix(0.125)
    assert designer.symmetry == (symmetry,)
    assert pyo.check_optimal_termination(designer.solve())
    assert designer.objective_value == expected
    active = np.flatnonzero(np.abs(designer.get_subfilters()[0]) > 1e-7)
    assert active[-1] - active[0] == expected


@pytest.mark.parametrize("aggregation", ["total", "maximum"])
def test_farrow_selection_and_zero_order(aggregation: str) -> None:
    designer = FarrowDesigner(
        [5, 1],
        FarrowFilterOrderObjective(aggregation, subfilters=[1]),
        bounds=FarrowBound(lower=0, upper=0, subfilters=[1]),
    )
    assert pyo.check_optimal_termination(designer.solve())
    assert designer.objective_value == 0
    assert list(designer.problem.nonzero_coefficients) == [(1, 0)]


def test_farrow_order_validation() -> None:
    with pytest.raises(ValueError, match="aggregation"):
        FarrowFilterOrderObjective("median")
    with pytest.raises(ValueError, match="finite coefficient bounds"):
        FarrowDesigner([3], FarrowFilterOrderObjective())
    with pytest.raises(ValueError, match="nonempty"):
        FarrowDesigner([3], FarrowFilterOrderObjective(subfilters=[]))
