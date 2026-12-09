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
