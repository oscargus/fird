"""Tap symmetry shared by FIR and Farrow designs."""

from collections.abc import Sequence
from enum import Enum
from typing import Literal


class Symmetry(Enum):
    """
    Tap reflection or branch classification.

    Use the lowercase string value to construct a member. For example,
    ``Symmetry("odd")`` returns ``Symmetry.ODD``.
    """

    #: Independent taps without reflection.
    NONE = "none"
    #: Reflection preserves the tap.
    EVEN = "even"
    #: Reflection negates the tap.
    ODD = "odd"
    #: Reflection conjugates the tap.
    CONJUGATE = "conjugate"
    #: Farrow shorthand for even and odd branches in ascending power order.
    ALTERNATING = "alternating"
    #: An identically zero fast FIR branch or output phase (analysis only).
    ZERO = "zero"


_LinearSymmetry = Symmetry | Literal["even", "odd"]
_RealSymmetry = _LinearSymmetry | Literal["none"]
_FIRSymmetry = _RealSymmetry | Literal["conjugate"]
_FarrowSymmetry = (
    Symmetry
    | Literal["none", "alternating", "conjugate"]
    | Sequence[_FIRSymmetry | None]
)


def _parse_symmetry(
    value: _FIRSymmetry | Literal["alternating"], *allowed: Symmetry
) -> Symmetry:
    for kind in allowed:
        if value is kind or value == kind.value:
            return kind
    choices = ", ".join(repr(kind.value) for kind in allowed)
    raise ValueError(f"symmetry must be one of {choices}")


def _fir_symmetry(symmetry: _FIRSymmetry) -> Symmetry:
    return _parse_symmetry(
        symmetry, Symmetry.NONE, Symmetry.EVEN, Symmetry.ODD, Symmetry.CONJUGATE
    )


def _real_symmetry(symmetry: _RealSymmetry) -> Symmetry:
    return _parse_symmetry(symmetry, Symmetry.NONE, Symmetry.EVEN, Symmetry.ODD)


def _amplitude_symmetry(symmetry: _FIRSymmetry) -> Symmetry:
    return _parse_symmetry(symmetry, Symmetry.EVEN, Symmetry.ODD)


def _farrow_symmetries(
    symmetry: _FarrowSymmetry | None, count: int
) -> tuple[Symmetry, ...]:
    if symmetry is None:
        return (Symmetry.NONE,) * count
    if isinstance(symmetry, (str, Symmetry)):
        kind = _parse_symmetry(
            symmetry, Symmetry.NONE, Symmetry.ALTERNATING, Symmetry.CONJUGATE
        )
        if kind is Symmetry.ALTERNATING:
            return tuple(
                Symmetry.EVEN if p % 2 == 0 else Symmetry.ODD for p in range(count)
            )
        return (kind,) * count
    try:
        branches = tuple(symmetry)
    except TypeError as error:
        raise ValueError("symmetry must be a mode or a sequence") from error
    if len(branches) != count:
        raise ValueError("symmetry must have one entry per subfilter")
    return tuple(
        Symmetry.NONE if branch is None else _fir_symmetry(branch)
        for branch in branches
    )
