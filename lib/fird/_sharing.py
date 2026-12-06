"""CSD pattern-sharing MILP for linear-phase FIR multiplier blocks."""

from collections.abc import Iterator
from itertools import combinations, pairwise, product
from numbers import Integral

import pyomo.environ as pyo
from pyomo.common.modeling import unique_component_name
from pyomo.core.expr.numeric_expr import NumericValue

from fird._spt import _csd_digits, _prepare_spt, _spt_terms
from fird.sharing import SharingConfig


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
    coefficients: pyo.Var,
    limit: int | None,
    maximum: int,
    config: SharingConfig | None = None,
) -> dict[int, dict[int, int]]:
    patterns = {}

    def add(value: int) -> None:
        if config is not None and not config._allows(value):
            return
        if value not in patterns:
            if len(patterns) >= maximum:
                raise ValueError(
                    "Subexpression sharing exceeds max_patterns; tighten coefficient "
                    "bounds, set max_pattern_terms, or increase max_patterns"
                )
            patterns[value] = _csd_digits(value)

    if config is not None and config.subexpression_values is not None:
        for value in config.subexpression_values:
            if value != 1 and (limit is None or len(_csd_digits(value)) <= limit):
                add(value)
        return patterns

    width = max(
        (
            max(abs(int(var.lb)), abs(int(var.ub))).bit_length() + 1
            for var in coefficients.values()
            if not var.fixed
        ),
        default=0,
    )
    if config is not None and config.max_subexpression_value is not None:
        width = min(width, config.max_subexpression_value.bit_length() + 1)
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
    config: SharingConfig | None = None,
) -> NumericValue:
    if indicators is None:
        raise ValueError("Linf_coefficients must be provided for subexpression sharing")
    options = (odd_order, max_pattern_terms, max_patterns, config)
    cache = getattr(problem, "_sharing_costs", {})
    if options in cache:
        return cache[options]

    # Apply sparse coefficient sets before enumerating patterns or CSD digits.
    # Their interval hull is a valid native tightening; output selectors below
    # retain the holes in the set.
    choices = None
    if config is not None and config.coefficient_values is not None:
        from fird._adder_graph import _coefficient_choices, _select_coefficients  # noqa: PLC0415 -- avoids the graph/CSD helper import cycle

        _prepare_spt([(i, var, fractional_bits) for i, var in coefficients.items()])
        choices = _coefficient_choices(coefficients, config)
        for index, values in choices.items():
            if values and not coefficients[index].fixed:
                coefficients[index].setlb(min(values))
                coefficients[index].setub(max(values))
    # Validate fixed-point precision and finite native bounds before enumeration.
    terms = _spt_terms(
        problem, [(i, var, fractional_bits) for i, var in coefficients.items()]
    )
    patterns = _patterns(coefficients, max_pattern_terms, max_patterns, config)
    block = pyo.Block(concrete=True)
    problem.add_component(unique_component_name(problem, "SharedSubexpressions"), block)
    block.constraints = pyo.ConstraintList()
    block.available = pyo.Var(sorted(patterns), domain=pyo.Binary)
    block.uses = pyo.Var(pyo.Any, domain=pyo.Binary, dense=False)
    block.filter_active = pyo.Var(domain=pyo.Binary)

    depth = config.max_depth if config is not None else None
    if depth is not None:
        # Larger limits cannot constrain any pattern chain plus output tree.
        width_limit = max(
            max(abs(round(pyo.value(var))), 1).bit_length() + 1
            if var.fixed
            else max(abs(int(var.lb)), abs(int(var.ub)), 1).bit_length() + 1
            for var in coefficients.values()
        )
        depth = min(depth, len(patterns) + width_limit)
    if depth is not None:
        block.depth = pyo.Var(
            sorted(patterns), domain=pyo.NonNegativeIntegers, bounds=(0, depth)
        )
        block.construction = pyo.Var(pyo.Any, domain=pyo.Binary, dense=False)
        block.use_depth = pyo.Var(pyo.Any, domain=pyo.Binary, dense=False)

    # Each enabled pattern costs one adder and extends an available pattern
    # with one signed digit. Decreasing digit counts prevent dependency cycles.
    for value, digits in patterns.items():
        children = (
            {_normalize(value - (sign << bit)) for bit, sign in digits.items()}
            if len(digits) > 2
            else {1}
        )
        children = {child for child in children if child == 1 or child in patterns}
        if depth is not None:
            block.constraints.add(block.depth[value] >= block.available[value])
            block.constraints.add(block.depth[value] <= depth * block.available[value])
            for child in children:
                if len(block.construction) >= config.max_candidates:
                    raise ValueError("Sharing CSD constructions exceeds max_candidates")
                selector = block.construction[value, child]
                child_depth = 0 if child == 1 else block.depth[child]
                if child != 1:
                    block.constraints.add(selector <= block.available[child])
                block.constraints.add(
                    block.depth[value] >= child_depth + 1 - (depth + 1) * (1 - selector)
                )
            block.constraints.add(
                block.available[value]
                == pyo.quicksum(block.construction[value, child] for child in children)
            )
        elif len(digits) > 2:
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
        capacity = []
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
                    if config is not None and len(block.uses) > config.max_candidates:
                        raise ValueError("Sharing CSD uses exceeds max_candidates")
                    if value != 1:
                        block.constraints.add(use <= block.available[value])
                    if depth is not None:
                        if value == 1:
                            capacity.append(2.0 ** (-depth) * use)
                        else:
                            levels = range(1, depth + 1)
                            if (
                                len(block.use_depth) + len(levels)
                                > config.max_candidates
                            ):
                                raise ValueError(
                                    "Sharing CSD depth choices exceeds max_candidates"
                                )
                            selected = [
                                block.use_depth[index, sign, shift, value, d]
                                for d in levels
                            ]
                            block.constraints.add(pyo.quicksum(selected) == use)
                            for d, choice in zip(levels, selected, strict=True):
                                block.constraints.add(
                                    block.depth[value] <= d + depth * (1 - choice)
                                )
                                capacity.append(2.0 ** (d - depth) * choice)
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
        if depth is not None:
            # Kraft's inequality is exact for a binary sum tree with given
            # leaf arrival depths. It includes the coefficient-combination
            # stages, rather than bounding only reusable pattern depths.
            block.constraints.add(pyo.quicksum(capacity) <= indicator)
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
    if choices is not None:
        _select_coefficients(block, coefficients, indicators, choices)
    cache[options] = block.total_adders
    problem._sharing_costs = cache
    return block.total_adders
