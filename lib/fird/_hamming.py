"""Two's-complement coefficient words and adjacent-bit transitions."""

from itertools import pairwise
from math import ceil, floor
from numbers import Integral

import pyomo.environ as pyo
from pyomo.core.expr.numeric_expr import NumericValue


def _hamming_distance(
    problem: pyo.ConcreteModel,
    coefficients: pyo.Var,
    fractional_bits: int | None,
    whole_filter: bool,
) -> NumericValue:
    if (
        isinstance(fractional_bits, bool)
        or not isinstance(fractional_bits, Integral)
        or fractional_bits < 0
    ):
        raise ValueError(
            "Hamming distance requires nonnegative integer fractional_bits"
        )
    if not hasattr(problem, "_fir_symmetry") or hasattr(problem, "FilterTapImag"):
        raise ValueError("Hamming distance requires real FIR coefficients")

    width = int(fractional_bits) + 1
    scale = 1 << (width - 1)
    if not hasattr(problem, "Hamming"):
        problem.Hamming = pyo.Block()
        block = problem.Hamming
        block.bits = pyo.Var(pyo.Any, domain=pyo.Binary, dense=False)
        block.changes = pyo.Var(pyo.Any, bounds=(0, 1), dense=False)
        block.equations = pyo.ConstraintList()
        block._words = set()
        block._edges = {}
    block = problem.Hamming
    schedule = [(i, 1) for i in coefficients]
    reduction = getattr(problem, "_fir_response_reduction", None)
    if not whole_filter and reduction is not None and 0 in reduction[2]:
        # A forced antisymmetric center tap is not loaded by a folded MAC.
        schedule = schedule[1:]
    if whole_filter and reduction is not None:
        _, indices, signs = reduction
        schedule = [
            (int(i), -1 if sign < 0 else 1)
            for i, sign in zip(indices, signs, strict=True)
        ]
    for i, sign in schedule:
        if (i, sign) in block._words:
            continue
        block._words.add((i, sign))
        var = coefficients[i]
        lower = -scale if sign == 1 else 1 - scale
        upper = scale - 1 if sign == 1 else scale
        if var.lb is not None:
            lower = max(lower, ceil(var.lb))
        if var.ub is not None:
            upper = min(upper, floor(var.ub))
        if var.fixed:
            lower = max(lower, ceil(var.value))
            upper = min(upper, floor(var.value))
        if lower > upper:
            raise ValueError(
                "coefficient bounds exclude all representable Hamming words"
            )
        if sign < 0:
            lower, upper = -upper, -lower
        word = []
        for k in range(width):
            bit = block.bits[i, sign, k]
            if lower >> k == upper >> k:
                bit.fix((lower >> k) & 1)
            weight = -scale if k == width - 1 else 1 << k
            word.append(weight * bit)
        block.equations.add(sign * var == sum(word))

    costs = []
    for left, right in pairwise(schedule):
        if left == right:
            continue
        edge = tuple(sorted((left, right)))
        if edge not in block._edges:
            terms = []
            for k in range(width):
                a, b = block.bits[(*left, k)], block.bits[(*right, k)]
                if a.fixed or b.fixed:
                    fixed, other = (a, b) if a.fixed else (b, a)
                    terms.append(1 - other if fixed.value else other)
                    continue
                z = block.changes[(*edge, k)]
                block.equations.add(z >= a - b)
                block.equations.add(z >= b - a)
                block.equations.add(z <= a + b)
                block.equations.add(z <= 2 - a - b)
                terms.append(z)
            block._edges[edge] = sum(terms)
        costs.append(block._edges[edge])
    return pyo.quicksum(costs, start=0 * coefficients[0])
