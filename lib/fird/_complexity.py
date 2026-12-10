"""Linear hardware-cost expressions shared by FIR and Farrow designs."""

from collections.abc import Hashable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pyomo.environ as pyo
from pyomo.contrib.fbbt.fbbt import fbbt
from pyomo.core.expr.numeric_expr import NumericValue

from fird._adder_graph import _fir_sharing_adders
from fird._solution import _solution_value
from fird._spt import SPTEntry, _csd_digits, _spt_terms
from fird.sharing import SharingConfig


def _native_interval(var: pyo.Var) -> tuple[float, float]:
    if var.fixed:
        value = _solution_value(var)
        return value, value
    low, high = var.bounds
    return -np.inf if low is None else low, np.inf if high is None else high


@dataclass
class _FallbackLink:
    tap: pyo.Var
    indicator: pyo.Var
    interval: tuple[float, float]
    magnitude: float
    lower: pyo.Constraint
    upper: pyo.Constraint
    shared: bool

    def refresh(self) -> None:
        interval = _native_interval(self.tap)
        if interval == self.interval:
            return
        low, high = interval
        if low > 0 or high < 0 or (low == high == 0 and not self.shared):
            self.lower.set_value(self.indicator == int(low > 0 or high < 0))
            self.upper.set_value(
                (
                    low if np.isfinite(low) else None,
                    self.tap,
                    high if np.isfinite(high) else None,
                )
            )
        else:
            self.lower.set_value(
                self.tap
                >= (low if np.isfinite(low) else -self.magnitude) * self.indicator
            )
            self.upper.set_value(
                self.tap
                <= (high if np.isfinite(high) else self.magnitude) * self.indicator
            )
        self.interval = interval


def _link_nonzero(
    constraints: pyo.ConstraintList,
    coefficient: pyo.Var,
    indicator: pyo.Var,
    bounds: tuple[float, float],
    fallback: float | None = None,
    *,
    shared: bool = False,
) -> None:
    low, high = bounds
    if low > 0 or high < 0 or (low == high == 0 and not shared):
        indicator.fix(int(low > 0 or high < 0))
        # Keep the tap in the solver model even if only its (fixed) count is used.
        constraints.add(
            (
                low if np.isfinite(low) else None,
                coefficient,
                high if np.isfinite(high) else None,
            )
        )
        return
    missing = not (np.isfinite(low) and np.isfinite(high))
    if missing:
        if fallback is None:
            raise ValueError("nonzero complexity requires finite coefficient bounds")
        low = low if np.isfinite(low) else -fallback
        high = high if np.isfinite(high) else fallback
    lower = constraints.add(coefficient >= low * indicator)
    upper = constraints.add(coefficient <= high * indicator)
    if missing:
        model = coefficient.model()
        if not hasattr(model, "_fallback_links"):
            model._fallback_links = []
        model._fallback_links.append(
            _FallbackLink(
                coefficient, indicator, bounds, fallback, lower, upper, shared
            )
        )


_CountMode = Literal["combined", "separate"]
_TapInterval = tuple[pyo.Var, tuple[float, float]]


def _validate_count_mode(count_mode: _CountMode) -> None:
    if count_mode not in ("combined", "separate"):
        raise ValueError("count_mode must be 'combined' or 'separate'")


def _complex_nonzero_count(
    model: pyo.ConcreteModel,
    index: tuple[int, ...],
    real: _TapInterval,
    imag: _TapInterval,
    count_mode: _CountMode,
    *,
    fallback: float | None = None,
) -> NumericValue:
    if not hasattr(model, "ComplexTapNZ"):
        model.ComplexTapNZ = pyo.Var(pyo.Any, domain=pyo.Binary, dense=False)
    indicators = model.ComplexTapNZ
    if count_mode == "separate":
        for component, (var, bounds) in (("real", real), ("imag", imag)):
            key = (*index, component)
            if key not in indicators:
                _link_nonzero(model.constraints, var, indicators[key], bounds, fallback)
        return indicators[(*index, "real")] + indicators[(*index, "imag")]

    key = (*index, "tap")
    if key in indicators:
        return indicators[key]
    indicator = indicators[key]
    components = (real, imag)
    if any(low > 0 or high < 0 for _, (low, high) in components):
        # A mandatory component makes the whole tap active, even if its other
        # component is unbounded. Do not impose an artificial bound on it.
        indicator.fix(1)
        for var, (low, high) in components:
            if np.isfinite(low) or np.isfinite(high):
                model.constraints.add(
                    (
                        low if np.isfinite(low) else None,
                        var,
                        high if np.isfinite(high) else None,
                    )
                )
            elif var.value is None:
                # This free component need not occur elsewhere in the model.
                var.set_value(0)
    else:
        if all(low == high == 0 for _, (low, high) in components):
            indicator.fix(0)
        for var, bounds in components:
            _link_nonzero(
                model.constraints, var, indicator, bounds, fallback, shared=True
            )
    return indicator


def _fir_nonzero_count(
    problem: pyo.ConcreteModel,
    coefficients: pyo.Var,
    indicators: pyo.Var | None,
    count_mode: _CountMode,
    fractional_bits: int | None,
) -> NumericValue:
    if not hasattr(problem, "FilterTapImag"):
        if indicators is None:
            raise ValueError("Linf_coefficients must be provided for nonzero counts")
        return pyo.quicksum(indicators.values())
    fallback = problem._sharing_big_m * 2 ** (fractional_bits or 0)
    return pyo.quicksum(
        _complex_nonzero_count(
            problem,
            (i,),
            (var, _native_interval(var)),
            (imag, _native_interval(imag)),
            count_mode,
            fallback=fallback,
        )
        for i, var in coefficients.items()
        for imag in [problem.FilterTapImag[i]]
    )


def _refresh_sparsity_bounds(model: pyo.ConcreteModel) -> None:
    """
    Honor tap fixes and bounds set on the public Pyomo model after construction.

    Parameters
    ----------
    model : :class:`~pyomo.core.base.PyomoModel.ConcreteModel`
        Model with nonzero indicators linked using fallback bounds.
    """
    with ExitStack() as restore:
        mapped = getattr(model, "_mapped_intervals", ())
        if any(_native_interval(var) != original for var, original in mapped):
            # Propagate through tap equalities only, and do not leave a temporary
            # fixing on a bank or sibling view after the caller unfixes a tap.
            for var, _ in mapped:
                restore.callback(var.setlb, var.lower)
                restore.callback(var.setub, var.upper)
            fbbt(model.tap_map)
        for link in getattr(model, "_fallback_links", ()):
            link.refresh()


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
