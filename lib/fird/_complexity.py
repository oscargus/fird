"""Linear hardware-cost expressions shared by FIR and Farrow designs."""

from collections.abc import Hashable, Sequence

import numpy as np
import pyomo.environ as pyo
from pyomo.core.expr.numeric_expr import NumericValue

from fird._adder_graph import _fir_sharing_adders
from fird._solution import _solution_value
from fird._spt import SPTEntry, _csd_digits, _spt_terms
from fird.sharing import SharingConfig


def _direct_costs(
    costs: dict[str, int], branches: Sequence[tuple[np.ndarray, bool]], period: int
) -> dict[str, int]:
    multipliers = adders = registers = 0
    for taps, symmetric in branches:
        active = np.flatnonzero(taps)
        independent = taps[len(taps) // 2 :] if symmetric else taps
        multipliers += int(np.count_nonzero(independent))
        adders += max(0, len(active) - 1)
        if active.size:
            first = active[0] if symmetric else 0
            registers += int(active[-1] - first) * period
    return {
        "multipliers": multipliers,
        "structural_adders": adders,
        "registers": registers,
        **costs,
    }


def _hardware_cost_breakdown(problem: pyo.ConcreteModel, period: int) -> dict[str, int]:
    costs = {}
    sharing = [
        expr.parent_block()
        for cache in ("_sharing_costs", "_graph_costs")
        for expr in getattr(problem, cache, {}).values()
    ]
    independent = hasattr(problem, "MultiplierAdders")
    if len(sharing) + independent > 1:
        raise ValueError("Multiple adder realizations are modeled; no unique breakdown")
    if sharing:
        costs["multiplier_adders"] = sharing[0].multiplier_adders
        costs["structural_adders"] = sharing[0].structural_adders
    elif independent:
        costs["multiplier_adders"] = sum(problem.MultiplierAdders.values())
        costs["structural_adders"] = sum(problem.StructuralAdders.values())
    if hasattr(problem, "FilterOrder"):
        costs["registers"] = period * problem.FilterOrder
    elif hasattr(problem, "subfilter_orders"):
        costs["registers"] = sum(problem.subfilter_orders.values())
    return {key: int(_solution_value(expr)) for key, expr in costs.items()}


def _complexity_weights(
    adder_weight: float, register_weight: float
) -> tuple[float, float]:
    weights = (float(adder_weight), float(register_weight))
    if any(not np.isfinite(w) or w < 0 for w in weights) or not any(weights):
        raise ValueError(
            "complexity weights must be finite and nonnegative, with at least one positive"
        )
    return weights


def _complexity_bound(bound: float) -> float:
    result = float(bound)
    if not np.isfinite(result) or result < 0:
        raise ValueError("complexity bound must be finite and nonnegative")
    return result


def _fir_order(
    problem: pyo.ConcreteModel,
    coefficients: pyo.Var,
    indicators: pyo.Var,
    odd_order: bool,
) -> pyo.Var:
    if not hasattr(problem, "FilterOrder"):
        parity = int(odd_order)
        problem.FilterOrder = pyo.Var(
            domain=pyo.NonNegativeIntegers,
            bounds=(0, 2 * max(coefficients) + parity),
        )
        for i in coefficients:
            problem.constraints.add(
                problem.FilterOrder >= (2 * i + parity) * indicators[i]
            )
    return problem.FilterOrder


def _adder_cost(
    problem: pyo.ConcreteModel,
    branch: Hashable,
    entries: Sequence[SPTEntry],
    indicators: Sequence,
    paired: Sequence[bool],
) -> NumericValue:
    terms = _spt_terms(problem, entries)
    if not hasattr(problem, "ComplexityActive"):
        problem.ComplexityActive = pyo.Var(pyo.Any, domain=pyo.Binary, dense=False)
        problem.MultiplierAdders = pyo.Expression(pyo.Any)
        problem.StructuralAdders = pyo.Expression(pyo.Any)
    if branch not in problem.ComplexityActive:
        active = problem.ComplexityActive[branch]
        for (index, var, _), term, indicator in zip(
            entries, terms, indicators, strict=True
        ):
            # Existing sparsity indicators are otherwise allowed to be one for
            # zero taps. Negative costs require both directions of this link.
            width = problem._spt_widths[index]
            maximum = (
                (width + 1) // 2
                if width
                else len(_csd_digits(round(_solution_value(var))))
            )
            problem.constraints.add(term >= indicator)
            problem.constraints.add(term <= maximum * indicator)
            problem.constraints.add(active >= indicator)
        count = pyo.quicksum(indicators)
        problem.constraints.add(active <= count)
        preadders = pyo.quicksum(
            z for z, pair in zip(indicators, paired, strict=True) if pair
        )
        problem.MultiplierAdders[branch] = pyo.quicksum(terms) - count
        problem.StructuralAdders[branch] = preadders + count - active
    return problem.MultiplierAdders[branch] + problem.StructuralAdders[branch]


def _fir_complexity(
    problem: pyo.ConcreteModel,
    coefficients: pyo.Var,
    indicators: pyo.Var | None,
    *,
    odd_order: bool,
    fractional_bits: int | None,
    period: int,
    adder_weight: float,
    register_weight: float,
    sharing: SharingConfig | None = None,
) -> NumericValue:
    if indicators is None:
        raise ValueError("Linf_coefficients must be provided for complexity costs")
    cost = 0
    if adder_weight:
        adders = (
            _fir_sharing_adders(
                problem,
                coefficients,
                indicators,
                odd_order=odd_order,
                fractional_bits=fractional_bits,
                config=sharing,
            )
            if sharing is not None
            else _adder_cost(
                problem,
                0,
                [(i, var, fractional_bits) for i, var in coefficients.items()],
                list(indicators.values()),
                [bool(odd_order or i) for i in coefficients],
            )
        )
        cost += adder_weight * adders
    if register_weight:
        cost += (
            register_weight
            * period
            * _fir_order(problem, coefficients, indicators, odd_order)
        )
    return cost
