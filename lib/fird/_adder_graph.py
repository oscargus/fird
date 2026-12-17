"""Finite-space shift-add and directed-hypergraph MILPs."""

import warnings
from collections.abc import Mapping
from math import ceil, floor, isfinite
from numbers import Integral

import pyomo.environ as pyo
from pyomo.common.modeling import unique_component_name
from pyomo.core.expr.numeric_expr import NumericValue

from fird._sharing import _fir_shared_adders, _normalize, _variable_patterns
from fird._solution import _solution_value
from fird._spt import _prepare_spt
from fird.sharing import SharingApproach, SharingBoundsWarning, SharingConfig


def _prepare_sharing(
    problem: pyo.ConcreteModel,
    coefficients: pyo.Var,
    fractional_bits: int | None,
    config: SharingConfig,
) -> None:
    entries = [(i, var, fractional_bits) for i, var in coefficients.items()]
    if (
        isinstance(fractional_bits, bool)
        or not isinstance(fractional_bits, Integral)
        or fractional_bits < 0
        or any(not var.is_integer() for var in coefficients.values())
    ):
        _prepare_spt(entries)  # Report the existing precision/domain diagnostic.
    missing = [
        (i, var)
        for i, var in coefficients.items()
        if not var.fixed and (var.lb is None or var.ub is None)
    ]
    if missing:
        scale = 2**fractional_bits
        magnitude = getattr(problem, "_sharing_big_m", 100)
        for index, var in missing:
            allowed = config._coefficients(index)
            if allowed is not None:
                allowed = tuple(
                    v
                    for v in allowed
                    if (
                        (var.lb is None or v >= var.lb)
                        and (var.ub is None or v <= var.ub)
                    )
                )
            if allowed:
                low, high = min(allowed), max(allowed)
            else:
                if not isfinite(magnitude) or magnitude <= 0:
                    raise ValueError(
                        "sharing without bounds requires finite positive bigM"
                    )
                low, high = ceil(-magnitude * scale), floor(magnitude * scale)
                if (var.lb is not None and var.lb > high) or (
                    var.ub is not None and var.ub < low
                ):
                    raise ValueError(
                        f"Sharing needs a finite interval for {var.name}; supply the "
                        "missing endpoint or coefficient_values because the explicit "
                        "bound lies outside the bigM fallback."
                    )
            if var.lb is None:
                var.setlb(low)
            if var.ub is None:
                var.setub(high)
        problem._sharing_inferred_bounds = True
    if (
        getattr(problem, "_sharing_inferred_bounds", False)
        and config.warn_missing_bounds
        and not getattr(problem, "_sharing_bounds_warned", False)
    ):
        warnings.warn(
            "Sharing was requested without finite coefficient bounds. Missing "
            "endpoints were inferred from coefficient_values or the designer's "
            "bigM in physical units; this restricts the search space and can "
            "produce a large model. Supply explicit bounds or set "
            "SharingConfig(warn_missing_bounds=False) to silence this warning.",
            SharingBoundsWarning,
            stacklevel=4,
        )
        problem._sharing_bounds_warned = True
    _prepare_spt(entries)


def _fir_sharing_adders(
    problem: pyo.ConcreteModel,
    coefficients: pyo.Var,
    indicators: pyo.Var | None,
    *,
    odd_order: bool,
    fractional_bits: int | None,
    config: SharingConfig,
) -> NumericValue:
    _prepare_sharing(problem, coefficients, fractional_bits, config)
    if config.approach is SharingApproach.CSD:
        return _fir_shared_adders(
            problem,
            coefficients,
            indicators,
            odd_order=odd_order,
            fractional_bits=fractional_bits,
            config=config,
        )
    if config.approach is SharingApproach.ORDERED:
        from fird._ordered import _fir_ordered_adders  # noqa: PLC0415 -- shares helpers without an import cycle

        return _fir_ordered_adders(
            problem, coefficients, indicators, odd_order=odd_order, config=config
        )
    return _fir_graph_adders(
        problem,
        coefficients,
        indicators,
        odd_order=odd_order,
        fractional_bits=fractional_bits,
        config=config,
    )


def _guard(size: int, config: SharingConfig, family: str) -> None:
    if size > config.max_candidates:
        raise ValueError(
            f"Sharing {family} exceeds max_candidates; tighten the search space "
            "or increase max_candidates"
        )


def _coefficient_choices(
    coefficients: pyo.Var,
    config: SharingConfig,
    fundamentals: tuple[int, ...] | None = None,
) -> dict[int, tuple[int, ...]]:
    if isinstance(config.coefficient_values, Mapping) and any(
        index not in coefficients for index in config.coefficient_values
    ):
        raise ValueError("coefficient_values contains an unknown coefficient index")
    result = {}
    total = 0
    for index, var in coefficients.items():
        low, high = (
            (round(_solution_value(var)), round(_solution_value(var)))
            if var.fixed
            else var.bounds
        )
        low, high = int(low), int(high)
        allowed = config._coefficients(index)
        if allowed is None and fundamentals is not None:
            candidates = {0} if low <= 0 <= high else set()
            magnitude = max(abs(low), abs(high))
            for fundamental in fundamentals:
                value = fundamental
                while value <= magnitude:
                    candidates.update(v for v in (value, -value) if low <= v <= high)
                    _guard(total + len(candidates), config, "coefficient choices")
                    value *= 2
            values = tuple(sorted(candidates))
        elif allowed is None:
            _guard(total + high - low + 1, config, "coefficient choices")
            values = tuple(range(low, high + 1))
        else:
            values = tuple(value for value in allowed if low <= value <= high)
        total += len(values)
        _guard(total, config, "coefficient choices")
        result[index] = values
    return result


def _maximum_coefficient(coefficients: pyo.Var, config: SharingConfig) -> int:
    maximum = 0
    for index, var in coefficients.items():
        low, high = (
            (round(_solution_value(var)), round(_solution_value(var)))
            if var.fixed
            else var.bounds
        )
        allowed = config._coefficients(index)
        candidate = (
            max(abs(int(low)), abs(int(high)))
            if allowed is None
            else max((abs(v) for v in allowed if low <= v <= high), default=0)
        )
        maximum = max(maximum, candidate)
    return maximum


def _select_coefficients(
    block: pyo.Block,
    coefficients: pyo.Var,
    indicators: pyo.Var,
    choices: dict[int, tuple[int, ...]],
    *,
    available: pyo.Var | None = None,
) -> None:
    block.outputs = pyo.Var(
        [(index, value) for index, values in choices.items() for value in values],
        domain=pyo.Binary,
    )
    for index, values in choices.items():
        if not values:
            block.constraints.add(pyo.Constraint.Infeasible)
            continue
        block.constraints.add(
            pyo.quicksum(block.outputs[index, v] for v in values) == 1
        )
        block.constraints.add(
            coefficients[index]
            == pyo.quicksum(v * block.outputs[index, v] for v in values)
        )
        block.constraints.add(
            indicators[index]
            == pyo.quicksum(block.outputs[index, v] for v in values if v)
        )
        if available is not None:
            for value in values:
                if value:
                    block.constraints.add(
                        block.outputs[index, value] <= available[_normalize(value)]
                    )


def _fundamentals(maximum: int, config: SharingConfig) -> tuple[int, ...]:
    ceiling = config.max_subexpression_value
    if ceiling is None:
        ceiling = (
            max(config.subexpression_values, default=1)
            if config.subexpression_values is not None
            else (1 << maximum.bit_length()) - 1
        )
    values = {1}
    if config.subexpression_values is not None:
        candidates = config.subexpression_values
    elif config.max_subexpression_terms is not None:
        candidates = _variable_patterns(
            ceiling.bit_length() + 1, config.max_subexpression_terms
        )
    else:
        _guard((ceiling + 1) // 2, config, "fundamentals")
        candidates = range(3, ceiling + 1, 2)
    for value in candidates:
        if value <= ceiling and config._allows(value):
            values.add(value)
            _guard(len(values), config, "fundamentals")
    return tuple(sorted(values))


def _operations(
    nodes: tuple[int, ...], config: SharingConfig
) -> dict[tuple[int, int, int], tuple[int, int, int, int, int]]:
    """
    Deduplicate equivalent parent pairs, retaining a shift/sign witness.

    Parameters
    ----------
    nodes : :class:`tuple` of :class:`int`
        Nonempty candidate set of positive odd graph fundamentals.
    config : :class:`~fird.sharing.SharingConfig`
        Candidate-space limits, including the maximum number of operations.
    """
    allowed = set(nodes)
    maximum = max(nodes)
    operations = {}
    # Strip common input shifts. With odd operands and k>0 the result is odd,
    # so u*2**k <= maximum+v bounds every useful remaining shift exactly.
    for left in nodes:
        for right in nodes:
            shift = 0
            while (left << shift) <= maximum + right:
                for sign in (-1, 1):
                    raw = abs((left << shift) + sign * right)
                    if not raw:
                        continue
                    output = _normalize(raw)
                    if output == 1 or output not in allowed or output in (left, right):
                        continue
                    key = (output, min(left, right), max(left, right))
                    operations.setdefault(
                        key, (left, shift, sign, right, (raw & -raw).bit_length() - 1)
                    )
                    _guard(len(operations), config, "operations")
                shift += 1
    return operations


def _structural_cost(
    block: pyo.Block, coefficients: pyo.Var, indicators: pyo.Var, odd_order: bool
) -> None:
    block.filter_active = pyo.Var(domain=pyo.Binary)
    for indicator in indicators.values():
        block.constraints.add(block.filter_active >= indicator)
    count = pyo.quicksum(indicators.values())
    block.constraints.add(block.filter_active <= count)
    block.structural_adders = pyo.Expression(
        expr=pyo.quicksum(indicators[i] for i in coefficients if odd_order or i)
        + count
        - block.filter_active
    )
    block.total_adders = pyo.Expression(
        expr=block.multiplier_adders + block.structural_adders
    )


def _fir_graph_adders(
    problem: pyo.ConcreteModel,
    coefficients: pyo.Var,
    indicators: pyo.Var | None,
    *,
    odd_order: bool,
    fractional_bits: int | None,
    config: SharingConfig,
) -> NumericValue:
    if indicators is None:
        raise ValueError("Linf_coefficients must be provided for sharing")
    options = (odd_order, config)
    cache = getattr(problem, "_graph_costs", {})
    if options in cache:
        return cache[options]
    _prepare_spt([(i, var, fractional_bits) for i, var in coefficients.items()])
    nodes = _fundamentals(_maximum_coefficient(coefficients, config), config)
    choices = _coefficient_choices(coefficients, config, nodes)
    operations = _operations(nodes, config)
    choices = {
        index: tuple(v for v in values if not v or _normalize(v) in nodes)
        for index, values in choices.items()
    }
    block = pyo.Block(concrete=True)
    problem.add_component(unique_component_name(problem, "Sharing"), block)
    block.constraints = pyo.ConstraintList()
    block.available = pyo.Var(nodes, domain=pyo.Binary)
    block.available[1].fix(1)
    block.operations = pyo.Var(sorted(operations), domain=pyo.Binary)
    # A graph with n non-input nodes has an acyclic realization of depth <= n.
    depth = len(nodes) - 1
    if config.max_depth is not None:
        depth = min(depth, config.max_depth)
    block.depth = pyo.Var(nodes, domain=pyo.NonNegativeIntegers, bounds=(0, depth))
    block.depth[1].fix(0)
    block.operation_values = operations
    incoming = {node: [] for node in nodes}
    for (output, left, right), selector in block.operations.items():
        incoming[output].append(selector)
        for parent in {left, right}:
            block.constraints.add(selector <= block.available[parent])
            block.constraints.add(
                block.depth[output]
                >= block.depth[parent] + 1 - (depth + 1) * (1 - selector)
            )
    for node in nodes:
        if node != 1:
            block.constraints.add(pyo.quicksum(incoming[node]) == block.available[node])
            block.constraints.add(block.depth[node] <= depth * block.available[node])
    _select_coefficients(
        block, coefficients, indicators, choices, available=block.available
    )
    block.multiplier_adders = pyo.Expression(
        expr=pyo.quicksum(block.available[node] for node in nodes if node != 1)
    )
    if config.max_adders is not None:
        block.constraints.add(block.multiplier_adders <= config.max_adders)
    _structural_cost(block, coefficients, indicators, odd_order)
    cache[options] = block.total_adders
    problem._graph_costs = cache
    return block.total_adders
