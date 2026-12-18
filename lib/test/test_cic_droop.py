import numpy as np
import pyomo.environ as pyo
import pytest
from scipy.integrate import quad

from fird.constraint import CICDroopLinearConstraint, CICDroopQuadraticConstraint
from fird.designer import FIRDesigner
from fird.objective import CICDroopLinearObjective, CICDroopQuadraticObjective


def cic(f: float) -> float:
    # Independent reference: centered mean of a length-16 boxcar on the
    # high-rate grid (decimation eight and differential delay two).
    return np.mean(np.cos(np.pi * f * (np.arange(16) - 7.5) / 8)) ** 3


@pytest.mark.parametrize("response", ["compensator", "cascade"])
def test_quadratic_normal_equation(response: str) -> None:
    objective = CICDroopQuadraticObjective(
        8,
        3,
        differential_delay=2,
        passband=(0, 0.3),
        stopband=(0.7, 1),
        stopband_response=response,
        stopband_weight=2,
    )
    designer = FIRDesigner(0, objective)
    pyo.assert_optimal_termination(designer.solve())
    cross = quad(cic, 0, 0.3)[0]
    gram = quad(lambda f: cic(f) ** 2, 0, 0.3)[0]
    gram += 2 * (
        0.3 if response == "compensator" else quad(lambda f: cic(f) ** 2, 0.7, 1)[0]
    )
    assert designer.get_impulse_response()[0] == pytest.approx(cross / gram, abs=1e-6)
    assert designer.objective_value == pytest.approx(0.3 - cross**2 / gram, abs=1e-10)


def test_default_peak_bound_and_zero_stopband_weight() -> None:
    objective = CICDroopLinearObjective(
        8, 3, differential_delay=2, passband=(0, 0.3), stopband=(0.7, 1), points=11
    )
    unconstrained = FIRDesigner(0, objective)
    pyo.assert_optimal_termination(unconstrained.solve())
    assert unconstrained.get_impulse_response()[0] == pytest.approx(2 / (1 + cic(0.3)))
    limit = CICDroopLinearConstraint(8, 3, stopband=(0.7, 1), points=5)
    constrained = FIRDesigner(0, objective, [limit])
    pyo.assert_optimal_termination(constrained.solve())
    assert constrained.get_impulse_response()[0] == pytest.approx(1)


def test_quadratic_stopband_bound_is_an_integral() -> None:
    limit = CICDroopQuadraticConstraint(
        8,
        3,
        passband=(0, 0.3),
        passband_bound=1,
        stopband=(0.75, 1),
        stopband_bound=0.16,
    )
    objective = CICDroopLinearObjective(8, 3, passband=(0, 0.3), points=5)
    designer = FIRDesigner(0, objective, [limit])
    pyo.assert_optimal_termination(designer.solve())
    assert designer.get_impulse_response()[0] == pytest.approx(0.8, abs=1e-6)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({}, "specify a passband or stopband"),
        ({"passband": (0,)}, "positive-width intervals"),
        ({"passband": (0, 0.4), "stopband": (0.3, 1)}, "ordered and nonoverlapping"),
        ({"stopband": (0.7, 1), "stopband_weight": -0.01}, "finite nonnegative weight"),
        (
            {"passband": (0, 0.3), "differential_delay": 0},
            "differential_delay must be a positive integer",
        ),
        ({"passband": (0, 0.3), "points": 1}, "points must be at least two"),
        ({"stopband_response": "combined"}, "stopband_response must be"),
    ],
)
def test_invalid_cic_bands(options: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        CICDroopLinearObjective(8, 3, **options)


@pytest.mark.parametrize(
    "objective", [CICDroopLinearObjective, CICDroopQuadraticObjective]
)
def test_stopband_only_needs_nonzero_weight(objective: type) -> None:
    with pytest.raises(
        ValueError, match="active objective band needs a positive weight"
    ):
        objective(8, 3, stopband=(0.7, 1))


def test_touching_bands_keep_their_own_cic_response() -> None:
    objective = CICDroopLinearObjective(
        8,
        3,
        differential_delay=2,
        passband=(0, 0.5),
        stopband=(0.5, 1),
        stopband_weight=2,
        points=2,
    )
    designer = FIRDesigner(0, objective)
    pyo.assert_optimal_termination(designer.solve())
    tap = designer.get_impulse_response()[0]
    np.testing.assert_allclose(
        designer.response_error(weighted=True),
        [tap - 1, tap * cic(0.5) - 1, 2 * tap, 2 * tap],
    )
    np.testing.assert_allclose(
        designer.response_error([0.25, 0.5], weighted=True),
        [tap * cic(0.25) - 1, 2 * tap],
    )
    restored = objective.to_constraint(1).to_objective()
    np.testing.assert_allclose(
        designer.response_error([0.25, 0.5], spec=restored, weighted=True),
        [tap * cic(0.25) - 1, 2 * tap],
    )


@pytest.mark.parametrize("response", ["cascade", "compensator"])
def test_quadratic_band_bounds_and_weighted_sum_in_hz(response: str) -> None:
    options = {
        "differential_delay": 2,
        "passband": (0, 300),
        "stopband": (700, 1000),
        "fs": 2000,
        "stopband_response": response,
    }
    objective = CICDroopQuadraticObjective(
        8, 3, passband_weight=2, stopband_weight=3, **options
    )
    bounds = CICDroopQuadraticConstraint(
        8, 3, passband_bound=0, stopband_bound=0.25, **options
    )
    designer = FIRDesigner(0, objective, [bounds, objective.to_constraint(1)])
    tap = 0.6
    designer.problem.FilterTap[0].set_value(tap)
    pass_error = quad(lambda f: (tap * cic(f) - 1) ** 2, 0, 0.3)[0]
    stop_error = (
        quad(lambda f: (tap * cic(f)) ** 2, 0.7, 1)[0]
        if response == "cascade"
        else 0.3 * tap**2
    )
    weighted_error = 2 * pass_error + 3 * stop_error
    rows = list(designer.problem.constraints.values())
    np.testing.assert_allclose(
        [pyo.value(row.body) for row in rows], [pass_error, stop_error, weighted_error]
    )
    np.testing.assert_allclose([pyo.value(row.upper) for row in rows], [0, 0.25, 1])
    assert pyo.value(designer.problem.objective) == pytest.approx(weighted_error)
