"""Shared nonadjacent signed-digit formulation for FIR and Farrow models."""

from collections.abc import Hashable, Sequence
from numbers import Integral
from typing import Literal

import pyomo.environ as pyo
from pyomo.core.base.var import VarData

from fird._solution import _solution_value
from fird.util import coefficient_value_statistics

# Each entry identifies a coefficient and its fractional precision.
SPTEntry = tuple[Hashable, VarData, int | None]


def _spt_component(
    component: Literal["both", "real", "imag"],
) -> Literal["both", "real", "imag"]:
    if component not in ("both", "real", "imag"):
        raise ValueError("component must be 'both', 'real', or 'imag'")
    return component


def _spt_term_counts(problem: pyo.ConcreteModel) -> dict:
    terms = getattr(problem, "SPTTerms", {})
    return {key: int(_solution_value(terms[key])) for key in sorted(terms)}


def _fir_spt_entries(
    problem: pyo.ConcreteModel,
    coefficients: pyo.Var,
    fractional_bits: int | None,
    component: Literal["both", "real", "imag"],
) -> list[SPTEntry]:
    if not hasattr(problem, "FilterTapImag"):
        if component == "imag":
            raise ValueError("imaginary SPT terms require complex coefficients")
        return [(i, var, fractional_bits) for i, var in coefficients.items()]
    return [
        ((i, part), var, fractional_bits)
        for part, variables in (("real", coefficients), ("imag", problem.FilterTapImag))
        if component in ("both", part)
        for i, var in variables.items()
    ]


def _term_limit(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError("SPT term limits must be nonnegative integers")
    return int(value)


def _csd_digits(value: int) -> dict[int, int]:
    digits = {}
    bit = 0
    while value:
        digit = 0 if value % 2 == 0 else 2 - value % 4
        if digit:
            digits[bit] = digit
        value = (value - digit) // 2
        bit += 1
    return digits


def _digit_key(index: Hashable, bit: int) -> tuple:
    return (*index, bit) if isinstance(index, tuple) else (index, bit)


def _prepare_spt(entries: Sequence[SPTEntry]) -> None:
    for _, var, bits in entries:
        if isinstance(bits, bool) or not isinstance(bits, Integral) or bits < 0:
            raise ValueError(
                "SPT terms require nonnegative fractional_bits on selected coefficients"
            )
        if not var.is_integer():
            raise ValueError("SPT terms require fixed-point coefficients")
        if not var.fixed and (var.lb is None or var.ub is None):
            raise ValueError("SPT terms require finite coefficient bounds")


def _spt_terms(problem: pyo.ConcreteModel, entries: Sequence[SPTEntry]) -> list:
    _prepare_spt(entries)
    if not hasattr(problem, "SPTTerms"):
        problem.SPTPositive = pyo.Var(pyo.Any, domain=pyo.Binary, dense=False)
        problem.SPTNegative = pyo.Var(pyo.Any, domain=pyo.Binary, dense=False)
        # Keep fully fixed designs nonempty for solver interfaces such as HiGHS.
        problem.SPTZero = pyo.Var(bounds=(0, 0))
        problem.SPTTerms = pyo.Expression(pyo.Any)
        problem._spt_widths = {}
        problem._spt_variables = {}
    for index, var, _ in entries:
        if index in problem.SPTTerms:
            continue
        problem._spt_variables[index] = var
        if var.fixed:
            problem.SPTTerms[index] = (
                len(_csd_digits(round(_solution_value(var)))) + problem.SPTZero
            )
            problem._spt_widths[index] = 0
            continue
        magnitude = max(abs(int(var.lb)), abs(int(var.ub)))
        # One carry digit represents runs of ones, e.g. 7 = 8 - 1.
        width = max(1, magnitude.bit_length() + 1)
        problem._spt_widths[index] = width
        positive = [problem.SPTPositive[_digit_key(index, j)] for j in range(width)]
        negative = [problem.SPTNegative[_digit_key(index, j)] for j in range(width)]
        occupied = [p + n for p, n in zip(positive, negative, strict=True)]
        for j in range(width):
            problem.constraints.add(occupied[j] <= 1)
            if j:
                problem.constraints.add(occupied[j - 1] + occupied[j] <= 1)
        problem.constraints.add(
            var
            == pyo.quicksum(2**j * (positive[j] - negative[j]) for j in range(width))
        )
        problem.SPTTerms[index] = pyo.quicksum(occupied) + problem.SPTZero
    return [problem.SPTTerms[index] for index, _, _ in entries]


def _seed_spt(problem: pyo.ConcreteModel, start_ids: set[int]) -> None:
    """
    Add signed-digit values for the seeded coefficient variables.

    Parameters
    ----------
    problem : :class:`~pyomo.core.base.PyomoModel.ConcreteModel`
        Model containing the coefficient and SPT digit variables.
    start_ids : :class:`set` of :class:`int`
        Identities of seeded variables. Updated in place with the identities of
        initialized SPT digit variables.
    """
    for index, var in getattr(problem, "_spt_variables", {}).items():
        if id(var) not in start_ids or var.value is None:
            continue
        digits = _csd_digits(round(_solution_value(var)))
        for bit in range(problem._spt_widths[index]):
            key = _digit_key(index, bit)
            for variables, sign in (
                (problem.SPTPositive, 1),
                (problem.SPTNegative, -1),
            ):
                digit = variables[key]
                if not digit.fixed:
                    digit.set_value(int(digits.get(bit) == sign))
                    start_ids.add(id(digit))


def _spt_limits(
    problem: pyo.ConcreteModel,
    entries: Sequence[SPTEntry],
    total: int | None,
    limits: Sequence[int] | None,
) -> None:
    _prepare_spt(entries)
    if limits is not None and len(limits) != len(entries):
        raise ValueError("per_coefficient_terms must match selected coefficients")
    # A total budget also bounds every individual coefficient's term count.
    for offset, (index, var, bits) in enumerate(entries):
        limit = (
            total
            if limits is None
            else limits[offset]
            if total is None
            else min(total, limits[offset])
        )
        if limit is None:
            continue
        scale = 2**bits
        low, high = (
            (_solution_value(var), _solution_value(var)) if var.fixed else var.bounds
        )
        statistics = coefficient_value_statistics(
            low / scale, high / scale, bits, max_spt_terms=limit
        )
        if not statistics["value_count"]:
            raise ValueError(f"SPT term limit leaves no possible value for {var.name}")
        var.setlb(round(statistics["minimum"] * scale))
        var.setub(round(statistics["maximum"] * scale))
        if statistics["fixed_value"] is not None:
            value = round(statistics["fixed_value"] * scale)
            var.fix(value)
            # The objective may already have introduced digits for this tap.
            if hasattr(problem, "SPTTerms") and index in problem.SPTTerms:
                digits = _csd_digits(value)
                for bit in range(problem._spt_widths[index]):
                    key = _digit_key(index, bit)
                    problem.SPTPositive[key].fix(int(digits.get(bit) == 1))
                    problem.SPTNegative[key].fix(int(digits.get(bit) == -1))
    terms = _spt_terms(problem, entries)
    if total is not None:
        problem.constraints.add(pyo.quicksum(terms) <= total)
    if limits is not None:
        for term, limit in zip(terms, limits, strict=True):
            problem.constraints.add(term <= limit)
