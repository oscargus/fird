"""Automatic solver selection from the active Pyomo model."""

import numpy as np
import pyomo.environ as pyo
from pyomo.core.expr.numeric_expr import NumericValue
from pyomo.repn import generate_standard_repn


def _convex_quadratic(expr: NumericValue, sign: int) -> bool:
    repn = generate_standard_repn(expr)
    indices: dict[int, int] = {}
    for pair in repn.quadratic_vars:
        for variable in pair:
            indices.setdefault(id(variable), len(indices))
    matrix = np.zeros((len(indices), len(indices)))
    for (left, right), coef in zip(
        repn.quadratic_vars, repn.quadratic_coefs, strict=True
    ):
        i, j = indices[id(left)], indices[id(right)]
        matrix[i, j] += sign * coef
        matrix[j, i] += sign * coef
    eig = np.linalg.eigvalsh(matrix)
    return not eig.size or eig[0] >= -np.finfo(float).eps * eig.size * max(abs(eig))


def _default_solver(model: pyo.ConcreteModel, convex_default: str = "highs") -> str:
    if any(
        v.is_integer() and not v.fixed for v in model.component_data_objects(pyo.Var)
    ):
        return "scip_direct"
    quadratic_constraint = False
    nonlinear = False
    for row in model.component_data_objects(pyo.Constraint, active=True):
        degree = row.body.polynomial_degree()
        if degree == 2:
            quadratic_constraint = True
            if (row.has_lb() and row.has_ub()) or not _convex_quadratic(
                row.body, -1 if row.has_lb() else 1
            ):
                nonlinear = True
                break
        elif degree not in (0, 1):
            nonlinear = True
            break
    for obj in model.component_data_objects(pyo.Objective, active=True):
        degree = obj.expr.polynomial_degree()
        if degree not in (0, 1, 2) or (
            degree == 2 and not _convex_quadratic(obj.expr, int(obj.sense))
        ):
            nonlinear = True
    if nonlinear:
        return "ipopt" if pyo.SolverFactory("ipopt").available(False) else "scip_direct"
    return "scip_direct" if quadratic_constraint else convex_default
