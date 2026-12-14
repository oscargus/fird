"""Conservative convexity recognition for real linear/quadratic Pyomo models."""

import numpy as np
import pyomo.environ as pyo
from pyomo.core.base.var import VarData
from pyomo.repn import StandardRepn, generate_standard_repn


def _quadratic_matrix(repn: StandardRepn) -> tuple[list[VarData], np.ndarray]:
    variables = list({id(v): v for pair in repn.quadratic_vars for v in pair}.values())
    indices = {id(v): i for i, v in enumerate(variables)}
    gram = np.zeros((len(variables), len(variables)))
    for (a, b), coefficient in zip(
        repn.quadratic_vars, repn.quadratic_coefs, strict=True
    ):
        i, j = indices[id(a)], indices[id(b)]
        gram[i, j] += float(coefficient) / 2
        gram[j, i] += float(coefficient) / 2
    return variables, gram


def _curvature(expression: object) -> tuple[bool, bool, bool]:
    """
    Return affine, convex, and concave flags after substituting fixed values.

    Parameters
    ----------
    expression : :class:`object`
        Real Pyomo expression to inspect without mutating its model.
    """
    repn = generate_standard_repn(expression, compute_values=True)
    if repn.nonlinear_expr is not None:
        return False, False, False
    if not repn.quadratic_vars:
        return True, True, True
    variables, gram = _quadratic_matrix(repn)
    if not np.all(np.isfinite(gram)):
        return False, False, False
    eigenvalues = np.linalg.eigvalsh(gram)
    tolerance = (
        100 * np.finfo(float).eps * len(variables) * max(1, np.max(np.abs(eigenvalues)))
    )
    return (
        bool(np.all(np.abs(eigenvalues) <= tolerance)),
        bool(eigenvalues[0] >= -tolerance),
        bool(eigenvalues[-1] <= tolerance),
    )


def _is_convex(model: pyo.ConcreteModel) -> bool:
    if any(
        not v.fixed and not v.is_continuous()
        for v in model.component_data_objects(pyo.Var, active=True)
    ):
        return False
    for objective in model.component_data_objects(pyo.Objective, active=True):
        _, convex, concave = _curvature(objective.expr)
        if not (convex if objective.sense == pyo.minimize else concave):
            return False
    for constraint in model.component_data_objects(pyo.Constraint, active=True):
        affine, convex, concave = _curvature(constraint.body)
        if constraint.equality:
            if not affine:
                return False
        elif (constraint.has_ub() and not convex) or (
            constraint.has_lb() and not concave
        ):
            return False
    return True
