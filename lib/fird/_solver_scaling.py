"""Temporary numerical scaling of objectives and constraint equations."""

from collections.abc import Iterator
from contextlib import contextmanager
from math import isfinite
from numbers import Real

import pyomo.environ as pyo


def _positive_scale(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be finite and positive")
    if not isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return float(value)


@contextmanager
def _solver_scaling(
    problem: pyo.ConcreteModel,
    objective_scale: float = 1,
    constraint_scale: float = 1,
) -> Iterator[None]:
    """
    Scale active expressions for a solve and restore them even on failure.

    Parameters
    ----------
    problem : :class:`~pyomo.core.base.PyomoModel.ConcreteModel`
        Model whose active objectives and constraints are temporarily scaled,
        including components in descendant blocks.
    objective_scale : :class:`float`, default: 1
        Finite positive multiplier on each active objective expression.
    constraint_scale : :class:`float`, default: 1
        Finite positive multiplier on each active constraint body and finite
        endpoint. Variable bounds and domains are unchanged.
    """
    objective_scale = _positive_scale(objective_scale, "objective_scale")
    constraint_scale = _positive_scale(constraint_scale, "constraint_scale")
    saved = []
    try:
        if objective_scale != 1:
            for objective in problem.component_data_objects(pyo.Objective, active=True):
                saved.append((objective, objective.expr))
                objective.set_value(objective_scale * objective.expr)
        if constraint_scale != 1:
            for constraint in problem.component_data_objects(
                pyo.Constraint, active=True
            ):
                saved.append((constraint, constraint.expr))
                lower, body, upper = constraint.to_bounded_expression()
                if constraint.equality:
                    constraint.set_value(
                        (constraint_scale * body, constraint_scale * lower)
                    )
                    continue
                constraint.set_value(
                    (
                        None if lower is None else constraint_scale * lower,
                        constraint_scale * body,
                        None if upper is None else constraint_scale * upper,
                    )
                )
        yield
    finally:
        for component, expression in reversed(saved):
            component.set_value(expression)
