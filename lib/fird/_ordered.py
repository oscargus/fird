"""Kumm's direct adder-slot MILP with jointly selected FIR coefficients."""

from collections.abc import Mapping

import pyomo.environ as pyo
from pyomo.common.modeling import unique_component_name
from pyomo.core.expr.numeric_expr import NumericValue

from fird._adder_graph import _guard, _maximum_coefficient, _structural_cost
from fird._solution import _solution_value
from fird._spt import _spt_terms
from fird.sharing import SharingConfig


def _conditional_equal(
    block: pyo.Block,
    left: NumericValue,
    right: NumericValue,
    selected: NumericValue,
    bounds: tuple[float, float],
) -> None:
    """
    Enforce equality when a binary selector is active.

    Parameters
    ----------
    block : pyomo.environ.Block
        Block receiving the inequalities in its ``constraints`` list.
    left, right : :class:`~pyomo.core.expr.numeric_expr.NumericValue`
        Expressions equated when the selector is one.
    selected : :class:`~pyomo.core.expr.numeric_expr.NumericValue`
        Binary expression activating the equality.
    bounds : :class:`tuple` of :class:`float`
        Lower and upper bounds on the difference of the left and right
        expressions, used to relax the equality when the selector is zero.
    """
    block.constraints.add(left - right >= bounds[0] * (1 - selected))
    block.constraints.add(left - right <= bounds[1] * (1 - selected))


def _space(coefficients: pyo.Var, config: SharingConfig) -> tuple[int, tuple | None]:
    ceiling = config.max_subexpression_value
    if ceiling is None:
        ceiling = (
            max(config.subexpression_values, default=1)
            if config.subexpression_values is not None
            else (1 << _maximum_coefficient(coefficients, config).bit_length()) - 1
        )
    ceiling = max(1, ceiling)
    allowed = None
    if config.subexpression_values is not None:
        allowed = tuple(
            v
            for v in config.subexpression_values
            if v > 1 and v <= ceiling and config._allows(v)
        )
    return ceiling, allowed


def _outputs(
    block: pyo.Block,
    coefficients: pyo.Var,
    indicators: pyo.Var,
    ceiling: int,
    config: SharingConfig,
) -> None:
    """
    Connect signed, shifted slot values directly to coefficient variables.

    Parameters
    ----------
    block : pyomo.environ.Block
        Adder-slot block with value, usage, and constraint components.
    coefficients : :class:`~pyomo.core.base.var.Var`
        Bounded integer coefficient variables indexed by independent tap.
    indicators : :class:`~pyomo.core.base.var.Var`
        Binary nonzero-coefficient indicators with matching indices.
    ceiling : :class:`int`
        Inclusive upper bound on positive odd slot fundamentals.
    config : :class:`~fird.sharing.SharingConfig`
        Coefficient choices and candidate-space limits for the sharing search.
    """
    block.outputs = pyo.Var(pyo.Any, domain=pyo.Binary, dense=False)
    block.coefficient_choices = pyo.Var(pyo.Any, domain=pyo.Binary, dense=False)
    if isinstance(config.coefficient_values, Mapping) and any(
        index not in coefficients for index in config.coefficient_values
    ):
        raise ValueError("coefficient_values contains an unknown coefficient index")
    for index, var in coefficients.items():
        low, high = (
            (_solution_value(var), _solution_value(var)) if var.fixed else var.bounds
        )
        allowed = config._coefficients(index)
        if allowed is not None:
            values = [v for v in allowed if low <= v <= high]
            if not values:
                block.constraints.add(pyo.Constraint.Infeasible)
                continue
            for value in values:
                block.coefficient_choices[index, value]
                _guard(len(block.coefficient_choices), config, "coefficient choices")
            block.constraints.add(
                pyo.quicksum(block.coefficient_choices[index, v] for v in values) == 1
            )
            block.constraints.add(
                var
                == pyo.quicksum(v * block.coefficient_choices[index, v] for v in values)
            )
        selectors = []
        for shift in range(int(max(abs(low), abs(high))).bit_length()):
            scale = 1 << shift
            for sign in (-1, 1):
                for slot in block.value:
                    lower_value, upper_value = (1, 1) if slot == 0 else (3, ceiling)
                    if sign < 0:
                        lower_value, upper_value = -upper_value, -lower_value
                    if upper_value * scale < low or lower_value * scale > high:
                        continue
                    selector = block.outputs[index, slot, shift, sign]
                    _guard(len(block.outputs), config, "output connections")
                    selectors.append(selector)
                    if slot:
                        block.constraints.add(selector <= block.used[slot])
                    # Inactive slots carry value 1, so use the full variable
                    # bounds here even though selected slots are at least 3.
                    minimum, maximum = sorted((sign * scale, sign * scale * ceiling))
                    _conditional_equal(
                        block,
                        var,
                        sign * scale * block.value[slot],
                        selector,
                        (low - maximum, high - minimum),
                    )
        block.constraints.add(pyo.quicksum(selectors) == indicators[index])


def _fir_ordered_adders(
    problem: pyo.ConcreteModel,
    coefficients: pyo.Var,
    indicators: pyo.Var | None,
    *,
    odd_order: bool,
    config: SharingConfig,
) -> NumericValue:
    if indicators is None:
        raise ValueError("Linf_coefficients must be provided for sharing")
    options = (odd_order, config)
    cache = getattr(problem, "_graph_costs", {})
    if options in cache:
        return cache[options]
    ceiling, allowed = _space(coefficients, config)
    slots = (ceiling - 1) // 2 if allowed is None else len(allowed)
    if config.max_adders is not None:
        slots = min(slots, config.max_adders)
    if config.max_depth == 0:
        slots = 0
    _guard(slots, config, "adder slots (set max_adders)")
    _guard(slots * (slots + 1), config, "source connections (set max_adders)")
    width = ceiling.bit_length()
    _guard(slots * (width + 1), config, "shift choices (set max_adders)")
    depth = slots if config.max_depth is None else min(slots, config.max_depth)
    block = pyo.Block(concrete=True)
    problem.add_component(unique_component_name(problem, "Sharing"), block)
    block.constraints = pyo.ConstraintList()
    block.used = pyo.Var(range(1, slots + 1), domain=pyo.Binary)
    block.value = pyo.Var(
        range(slots + 1), domain=pyo.PositiveIntegers, bounds=(1, ceiling)
    )
    block.value[0].fix(1)
    block.odd_part = pyo.Var(
        block.used.index_set(),
        domain=pyo.NonNegativeIntegers,
        bounds=(0, ceiling // 2),
    )
    block.depth = pyo.Var(
        block.value.index_set(), domain=pyo.NonNegativeIntegers, bounds=(0, depth)
    )
    block.depth[0].fix(0)
    block.sources = pyo.Var(pyo.Any, domain=pyo.Binary, dense=False)
    block.inputs = pyo.Var(block.used.index_set(), (0, 1), bounds=(0, ceiling))
    block.left_shift = pyo.Var(
        block.used.index_set(), range(width + 1), domain=pyo.Binary
    )
    block.right_shift = pyo.Var(
        block.used.index_set(), range(width + 1), domain=pyo.Binary
    )
    block.shifted_left = pyo.Var(block.used.index_set(), bounds=(0, 2 * ceiling))
    block.shifted_result = pyo.Var(block.used.index_set(), bounds=(0, 2 * ceiling))
    block.subtract = pyo.Var(block.used.index_set(), domain=pyo.Binary)
    block.subtract_left = pyo.Var(block.used.index_set(), domain=pyo.Binary)
    block.signed_left = pyo.Var(
        block.used.index_set(), bounds=(-2 * ceiling, 2 * ceiling)
    )
    block.signed_right = pyo.Var(block.used.index_set(), bounds=(-ceiling, ceiling))
    block.allowed_values = pyo.Var(pyo.Any, domain=pyo.Binary, dense=False)
    for slot, active in block.used.items():
        value = block.value[slot]
        block.constraints.add(value == 2 * block.odd_part[slot] + 1)
        block.constraints.add(block.odd_part[slot] >= active)
        block.constraints.add(value <= 1 + (ceiling - 1) * active)
        block.constraints.add(block.depth[slot] <= depth * active)
        if slot > 1:
            block.constraints.add(active <= block.used[slot - 1])
            block.constraints.add(
                block.depth[slot - 1] <= block.depth[slot] + depth * (1 - active)
            )
        if allowed is not None:
            selectors = [block.allowed_values[slot, v] for v in allowed]
            _guard(len(block.allowed_values), config, "slot value choices")
            block.constraints.add(pyo.quicksum(selectors) == active)
            block.constraints.add(
                value
                == 1
                + pyo.quicksum((v - 1) * block.allowed_values[slot, v] for v in allowed)
            )
        for side in (0, 1):
            operand = block.inputs[slot, side]
            block.constraints.add(operand <= ceiling * active)
            for parent in range(slot):
                selector = block.sources[slot, side, parent]
                if parent:
                    block.constraints.add(selector <= block.used[parent])
                _conditional_equal(
                    block, operand, block.value[parent], selector, (-ceiling, ceiling)
                )
                block.constraints.add(
                    block.depth[slot]
                    >= block.depth[parent] + 1 - (depth + 1) * (1 - selector)
                )
            block.constraints.add(
                pyo.quicksum(block.sources[slot, side, p] for p in range(slot))
                == active
            )
        for choices, shifted, operand, lower_operand in (
            (block.left_shift, block.shifted_left[slot], block.inputs[slot, 0], 0),
            (block.right_shift, block.shifted_result[slot], value, 1),
        ):
            block.constraints.add(shifted <= 2 * ceiling * active)
            for shift in range(width + 1):
                scale = 1 << shift
                _conditional_equal(
                    block,
                    shifted,
                    scale * operand,
                    choices[slot, shift],
                    (-scale * ceiling, 2 * ceiling - scale * lower_operand),
                )
            block.constraints.add(
                pyo.quicksum(choices[slot, s] for s in range(width + 1)) == active
            )
        # Odd operands imply either a left shift or a common right shift,
        # never both. This removes equivalent shift assignments.
        block.constraints.add(
            block.left_shift[slot, 0] + block.right_shift[slot, 0] >= active
        )
        minus = block.subtract[slot]
        block.constraints.add(minus <= active)
        right = block.inputs[slot, 1]
        signed = block.signed_right[slot]
        _conditional_equal(block, signed, right, 1 - minus, (-2 * ceiling, 0))
        _conditional_equal(block, signed, -right, minus, (0, 2 * ceiling))
        minus_left = block.subtract_left[slot]
        block.constraints.add(minus_left + minus <= active)
        left = block.shifted_left[slot]
        signed_left = block.signed_left[slot]
        _conditional_equal(block, signed_left, left, 1 - minus_left, (-4 * ceiling, 0))
        _conditional_equal(block, signed_left, -left, minus_left, (0, 4 * ceiling))
        block.constraints.add(block.shifted_result[slot] == signed_left + signed)
    if config.max_subexpression_terms is not None and slots:
        _guard(2 * slots * (width + 1), config, "slot CSD digits")
        terms = _spt_terms(block, [(s, block.value[s], 0) for s in block.used])
        for term in terms:
            block.constraints.add(term <= config.max_subexpression_terms)
    _outputs(block, coefficients, indicators, ceiling, config)
    block.multiplier_adders = pyo.Expression(expr=pyo.quicksum(block.used.values()))
    _structural_cost(block, coefficients, indicators, odd_order)
    cache[options] = block.total_adders
    problem._graph_costs = cache
    return block.total_adders
