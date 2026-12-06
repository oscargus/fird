"""CSD pattern-sharing MILP for linear-phase FIR multiplier blocks."""

from collections.abc import Iterator
from itertools import combinations, pairwise, product
from numbers import Integral

import pyomo.environ as pyo
from pyomo.common.modeling import unique_component_name
from pyomo.core.expr.numeric_expr import NumericValue

from fird._spt import _csd_digits, _spt_terms


def _sharing_options(
    max_pattern_terms: int | None, max_patterns: int
) -> tuple[int | None, int]:
    if max_pattern_terms is not None:
        if (
            isinstance(max_pattern_terms, bool)
            or not isinstance(max_pattern_terms, Integral)
            or max_pattern_terms < 1
        ):
            raise ValueError("max_pattern_terms must be a positive integer or None")
        max_pattern_terms = int(max_pattern_terms)
    if (
        isinstance(max_patterns, bool)
        or not isinstance(max_patterns, Integral)
        or max_patterns < 1
    ):
        raise ValueError("max_patterns must be a positive integer")
    return max_pattern_terms, int(max_patterns)


def _normalize(value: int) -> int:
    value = abs(value)
    return value // (value & -value)


def _variable_patterns(width: int, limit: int | None) -> Iterator[int]:
    """Enumerate positive odd CSD patterns without enumerating coefficient values."""
    for terms in range(2, min((width + 1) // 2, limit or width) + 1):
        for upper in combinations(range(2, width), terms - 1):
            positions = (0, *upper)
            if any(b - a < 2 for a, b in pairwise(positions)):
                continue
            for signs in product((-1, 1), repeat=terms - 1):
                yield (1 << positions[-1]) + sum(
                    sign << bit for bit, sign in zip(positions[:-1], signs, strict=True)
                )


def _patterns(
    coefficients: pyo.Var, limit: int | None, maximum: int
) -> dict[int, dict[int, int]]:
    patterns = {}

    def add(value: int) -> None:
        if value not in patterns:
            if len(patterns) >= maximum:
                raise ValueError(
                    "Subexpression sharing exceeds max_patterns; tighten coefficient "
                    "bounds, set max_pattern_terms, or increase max_patterns"
                )
            patterns[value] = _csd_digits(value)

    width = max(
        (
            max(abs(int(var.lb)), abs(int(var.ub))).bit_length() + 1
            for var in coefficients.values()
            if not var.fixed
        ),
        default=0,
    )
    for value in _variable_patterns(width, limit):
        add(value)
    for var in coefficients.values():
        if not var.fixed:
            continue
        digits = list(_csd_digits(round(pyo.value(var))).items())
        for terms in range(2, min(len(digits), limit or len(digits)) + 1):
            for subset in combinations(digits, terms):
                add(_normalize(sum(sign << bit for bit, sign in subset)))
    return patterns


def _fir_shared_adders(
    problem: pyo.ConcreteModel,
    coefficients: pyo.Var,
    indicators: pyo.Var | None,
    *,
    odd_order: bool,
    fractional_bits: int | None,
    max_pattern_terms: int | None,
    max_patterns: int,
) -> NumericValue:
    if indicators is None:
        raise ValueError("Linf_coefficients must be provided for subexpression sharing")
    options = (odd_order, max_pattern_terms, max_patterns)
    cache = getattr(problem, "_sharing_costs", {})
    if options in cache:
        return cache[options]

    # Validate fixed-point precision and finite native bounds before enumeration.
    terms = _spt_terms(
        problem, [(i, var, fractional_bits) for i, var in coefficients.items()]
    )
    patterns = _patterns(coefficients, max_pattern_terms, max_patterns)
    block = pyo.Block(concrete=True)
    problem.add_component(unique_component_name(problem, "SharedSubexpressions"), block)
    block.constraints = pyo.ConstraintList()
    block.available = pyo.Var(sorted(patterns), domain=pyo.Binary)
    block.uses = pyo.Var(pyo.Any, domain=pyo.Binary, dense=False)
    block.filter_active = pyo.Var(domain=pyo.Binary)

    # Each enabled pattern costs one adder and extends an available pattern
    # with one signed digit. Decreasing digit counts prevent dependency cycles.
    for value, digits in patterns.items():
        if len(digits) > 2:
            children = {
                _normalize(value - (sign << bit)) for bit, sign in digits.items()
            }
            block.constraints.add(
                block.available[value]
                <= pyo.quicksum(block.available[child] for child in children)
            )

    all_patterns = {1: {0: 1}, **patterns}
    for (index, var), term in zip(coefficients.items(), terms, strict=True):
        fixed_digits = _csd_digits(round(pyo.value(var))) if var.fixed else None
        width = (
            max(fixed_digits, default=-1) + 1
            if fixed_digits is not None
            else problem._spt_widths[index]
        )
        covers = {(bit, sign): [] for bit in range(width) for sign in (-1, 1)}
        for value, digits in all_patterns.items():
            span = max(digits) + 1
            for shift in range(width - span + 1):
                for sign in (-1, 1):
                    positions = [
                        (bit + shift, digit * sign) for bit, digit in digits.items()
                    ]
                    if fixed_digits is not None and any(
                        fixed_digits.get(bit) != digit for bit, digit in positions
                    ):
                        continue
                    use = block.uses[index, sign, shift, value]
                    if value != 1:
                        block.constraints.add(use <= block.available[value])
                    for position in positions:
                        covers[position].append(use)
        for (bit, sign), uses in covers.items():
            target = (
                int(fixed_digits.get(bit) == sign)
                if fixed_digits is not None
                else (problem.SPTPositive if sign == 1 else problem.SPTNegative)[
                    index, bit
                ]
            )
            if uses or fixed_digits is None:
                block.constraints.add(pyo.quicksum(uses) == target)
        indicator = indicators[index]
        maximum_terms = (
            len(fixed_digits) if fixed_digits is not None else (width + 1) // 2
        )
        block.constraints.add(term >= indicator)
        block.constraints.add(term <= maximum_terms * indicator)
        block.constraints.add(block.filter_active >= indicator)

    count = pyo.quicksum(indicators.values())
    block.constraints.add(block.filter_active <= count)
    block.subexpression_adders = pyo.Expression(
        expr=pyo.quicksum(block.available.values())
    )
    block.coefficient_adders = pyo.Expression(
        expr=pyo.quicksum(block.uses.values()) - count
    )
    block.multiplier_adders = pyo.Expression(
        expr=block.subexpression_adders + block.coefficient_adders
    )
    block.structural_adders = pyo.Expression(
        expr=pyo.quicksum(indicators[i] for i in coefficients if odd_order or i)
        + count
        - block.filter_active
    )
    block.total_adders = pyo.Expression(
        expr=block.multiplier_adders + block.structural_adders
    )
    cache[options] = block.total_adders
    problem._sharing_costs = cache
    return block.total_adders
