"""Configuration of FIR shift-add sharing searches."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from numbers import Integral
from types import MappingProxyType
from typing import Final, Literal


class SharingApproach(Enum):
    """Search method for sharing shift-add expressions across FIR coefficients."""

    #: Share canonical signed-digit patterns.
    CSD = "csd"
    #: Connect each adder slot to inputs or earlier slots.
    ORDERED = "ordered"
    #: Select an acyclic realization from a directed hypergraph.
    HYPERGRAPH = "hypergraph"


class SharingBoundsWarning(UserWarning):
    """Sharing inferred finite coefficient bounds from sets or bigM."""


def _integer_option(value: int, name: str, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _value_set(values: Iterable[int], name: str, maximum: int) -> tuple[int, ...]:
    result = set()
    for value in values:
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise ValueError(f"{name} must contain integers")
        result.add(int(value))
        if len(result) > maximum:
            raise ValueError(f"{name} exceeds max_candidates")
    return tuple(sorted(result))


# The AST-based hook cannot inspect the dataclass-generated constructor.
@dataclass(frozen=True, slots=True)
class SharingConfig:  # numpydoc ignore=PR02
    r"""
    Immutable search settings for FIR multiplier sharing.

    Parameters
    ----------
    approach : :class:`~fird.sharing.SharingApproach` or {"csd", "ordered", "hypergraph"}, default: SharingApproach.ORDERED
        CSD digit partitions, topologically ordered adder slots (Kumm), or unordered
        directed hypergraphs with acyclic selected dependencies. Stored as a
        :class:`~fird.sharing.SharingApproach` member even when passed as a string.
    max_adders : :class:`int`, optional
        Maximum multiplier adders, excluding structural FIR additions. Also
        limits the number of adder slots in the ordered formulation. None
        permits one slot per non-input odd value up to the ceiling (or per
        explicit allowed value); large spaces may
        require an explicit limit to remain within max_candidates.
    max_depth : :class:`int`, optional
        Maximum serial multiplier-adder stages. Input depth is zero; shifts
        and signs are free. Structural FIR additions are excluded.
    max_subexpression_value : :class:`int`, optional
        Inclusive magnitude ceiling for positive odd graph fundamentals.
        For general graphs the default is the all-ones value at the largest
        coefficient's integer width. Larger explicit ceilings allow overshoot.
        For CSD sharing this limits reusable patterns, not output combinations.
    max_subexpression_terms : :class:`int`, optional
        Maximum CSD weight of candidate fundamentals/reusable patterns, without
        restricting how general graph nodes are constructed.
    subexpression_values : :class:`~collections.abc.Iterable` of :class:`int`, optional
        Explicit allowed positive odd fundamentals/reusable patterns. Input 1
        is always available. All supplied space restrictions intersect.
    coefficient_values : :class:`~collections.abc.Iterable` of :class:`int` or :class:`~collections.abc.Mapping` of :class:`int` to :class:`~collections.abc.Iterable`, optional
        Allowed signed integer coefficient-grid values, globally or by
        independent center-out tap index. Unspecified mapping entries retain
        their native bounds. Intersects bounds and other coefficient constraints.
        A grid value :math:`q` represents the physical coefficient
        :math:`q2^{-F}`, where :math:`F` is ``fractional_bits``.
    max_candidates : :class:`int`, default: 10000
        Maximum entries in each candidate family (values, operations, outputs,
        ordered slots/source/shift/value/digit choices, and CSD uses/depth
        choices). Exceeding it raises ValueError;
        no silent truncation is performed.
    warn_missing_bounds : :class:`bool`, default: True
        Warn when a coefficient lacks a finite native endpoint. Explicit
        coefficient sets supply inferred endpoints where possible; otherwise
        the designer's ``bigM`` supplies a finite physical magnitude limit.
        False suppresses this warning without changing the model.

    Notes
    -----
    General graph outputs also belong to the allowed fundamental space. Zero
    and signed powers of two need no multiplier adders. Optimality is within
    the selected finite space and depth. Coefficient statistics and SPT limits
    continue to describe actual coefficient integers, independently of graphs.
    """

    approach: SharingApproach | Literal["csd", "ordered", "hypergraph"] = (
        SharingApproach.ORDERED
    )
    max_adders: int | None = None
    max_depth: int | None = None
    max_subexpression_value: int | None = None
    max_subexpression_terms: int | None = None
    subexpression_values: Iterable[int] | None = None
    coefficient_values: Iterable[int] | Mapping[int, Iterable[int]] | None = field(
        default=None, compare=False, hash=False
    )
    max_candidates: int = 10000
    warn_missing_bounds: bool = field(default=True, compare=False, hash=False)
    _coefficient_key: tuple = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Validate settings and snapshot caller-owned iterables."""
        try:
            approach = SharingApproach(self.approach)
        except ValueError as error:
            raise ValueError(
                "approach must be 'csd', 'ordered', or 'hypergraph'"
            ) from error
        object.__setattr__(self, "approach", approach)
        if not isinstance(self.warn_missing_bounds, bool):
            raise TypeError("warn_missing_bounds must be a bool")
        for name, minimum in (
            ("max_candidates", 1),
            ("max_adders", 0),
            ("max_depth", 0),
            ("max_subexpression_value", 1),
            ("max_subexpression_terms", 1),
        ):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _integer_option(value, name, minimum))
            elif name == "max_candidates":
                raise ValueError("max_candidates must be a positive integer")
        if self.subexpression_values is not None:
            values = _value_set(
                self.subexpression_values, "subexpression_values", self.max_candidates
            )
            if any(value < 1 or value % 2 == 0 for value in values):
                raise ValueError(
                    "subexpression_values must contain positive odd integers"
                )
            object.__setattr__(self, "subexpression_values", values)
        values = self.coefficient_values
        key = ()
        if isinstance(values, Mapping):
            items = {}
            for index, candidates in values.items():
                tap_index = _integer_option(index, "coefficient index", 0)
                items[tap_index] = _value_set(
                    candidates, "coefficient_values", self.max_candidates
                )
            key = ("mapping", tuple(sorted(items.items())))
            object.__setattr__(self, "coefficient_values", MappingProxyType(items))
        elif values is not None:
            values = _value_set(values, "coefficient_values", self.max_candidates)
            key = ("global", values)
            object.__setattr__(self, "coefficient_values", values)
        object.__setattr__(self, "_coefficient_key", key)

    def _allows(self, value: int) -> bool:
        from fird._spt import _csd_digits  # noqa: PLC0415 -- keep enum imports independent of Pyomo

        return value == 1 or (
            (
                self.max_subexpression_value is None
                or value <= self.max_subexpression_value
            )
            and (
                self.subexpression_values is None or value in self.subexpression_values
            )
            and (
                self.max_subexpression_terms is None
                or len(_csd_digits(value)) <= self.max_subexpression_terms
            )
        )

    def _coefficients(self, index: int) -> tuple[int, ...] | None:
        if isinstance(self.coefficient_values, Mapping):
            return self.coefficient_values.get(index)
        return self.coefficient_values


#: CSD pattern sharing with unrestricted depth and default candidate limits.
CSD: Final = SharingConfig(approach=SharingApproach.CSD)

#: Topologically ordered adder slots with default search settings.
ORDERED: Final = SharingConfig(approach=SharingApproach.ORDERED)

#: Unordered directed-hypergraph sharing with default search settings.
HYPERGRAPH: Final = SharingConfig(approach=SharingApproach.HYPERGRAPH)
