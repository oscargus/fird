"""Evaluate model values with discrete variables on their integer grids."""

import pyomo.environ as pyo
from pyomo.core.expr.numvalue import NumericValue
from pyomo.core.expr.visitor import identify_variables, replace_expressions


def _solution_value(
    expression: NumericValue | float | int, *, exception: bool = True
) -> float | int | None:
    """
    Round discrete leaves before evaluation, without changing model values.

    Parameters
    ----------
    expression : pyomo.core.expr.numvalue.NumericValue or :class:`float` or :class:`int`
        Numeric expression whose integer and binary variable values are
        rounded before evaluating a substituted copy.
    exception : :class:`bool`, default: True
        Whether to raise when a required value is unavailable. False returns
        None when an integer leaf or the resulting expression cannot be evaluated.
    """
    substitutions = {}
    for var in identify_variables(expression, include_fixed=True):
        if var.is_integer() or var.is_binary():
            value = pyo.value(var, exception=exception)
            if value is None:
                return None
            substitutions[id(var)] = round(value)
    if substitutions:
        expression = replace_expressions(expression, substitution_map=substitutions)
    return pyo.value(expression, exception=exception)
