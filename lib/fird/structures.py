"""Builders for named FIR interconnections."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import comb
from numbers import Integral
from types import MappingProxyType

import numpy as np
import numpy.typing as npt

from fird.expression import FIRDelay, FIRExpression, _FixedFIR
from fird.joint import FIRCoefficients, FIRView
from fird.symmetry import Symmetry
from fird.util import _integer

Stage = int | FIRCoefficients | FIRExpression | npt.ArrayLike


@dataclass(frozen=True)
class FIRStructure:
    """
    Named components of a filter interconnection.

    Parameters
    ----------
    filters : :class:`~collections.abc.Mapping`
        Names mapped to :class:`~fird.expression.FIRExpression` objects,
        including the complete expression under the name total.
    banks : :class:`~collections.abc.Mapping`
        Stage names mapped to their :class:`~fird.joint.FIRCoefficients`
        when backed directly by a single bank.
    """

    filters: Mapping[str, FIRExpression]
    banks: Mapping[str, FIRCoefficients]

    def __init__(
        self, filters: Mapping[str, FIRExpression], banks: Mapping[str, FIRCoefficients]
    ) -> None:
        filters = dict(filters)
        if "total" not in filters:
            raise ValueError("filters must include the complete expression as 'total'")
        object.__setattr__(self, "filters", MappingProxyType(filters))
        object.__setattr__(self, "banks", MappingProxyType(dict(banks)))

    @property
    def total(self) -> FIRExpression:
        """Return the complete filter expression."""
        return self.filters["total"]


class _Parts:
    def __init__(self) -> None:
        self.filters: dict[str, FIRExpression] = {}
        self.banks: dict[str, FIRCoefficients] = {}

    def stage(self, name: str, part: Stage) -> FIRExpression:
        if isinstance(part, Integral):
            part = FIRCoefficients(part)
        if isinstance(part, FIRCoefficients):
            part = FIRView(part)
        if not isinstance(part, FIRExpression):
            taps = np.asarray(part)
            if taps.ndim != 1 or not taps.size or taps.dtype.kind not in "iuf":
                raise ValueError(
                    f"{name} must be a stage or a nonempty real tap vector"
                )
            part = _FixedFIR(tuple(map(float, taps)))
        if isinstance(part, FIRView) and isinstance(part.coefficients, FIRCoefficients):
            self.banks[name] = part.coefficients
        self.filters[name] = part
        return part

    def finish(self, total: FIRExpression) -> FIRStructure:
        self.filters["total"] = total
        return FIRStructure(self.filters, self.banks)


def _delay_by(expr: FIRExpression, samples: float) -> FIRExpression:
    if samples != int(samples):
        raise ValueError("branch alignment requires a whole number of samples")
    return expr.delay(int(samples)) if samples else expr


def interpolated_fir(
    stages: Sequence[Stage], *, spacings: Sequence[int]
) -> FIRStructure:
    """
    Cascade stages with tap spacings specified at the final sample rate.

    Parameters
    ----------
    stages : :class:`~collections.abc.Sequence`
        One or more orders, :class:`~fird.joint.FIRCoefficients` banks,
        :class:`~fird.expression.FIRExpression` objects, or fixed tap vectors.
    spacings : :class:`~collections.abc.Sequence` of :class:`int`
        Positive integer spacing of each stage; one leaves its taps unchanged.

    Returns
    -------
    :class:`FIRStructure`
        Total and unexpanded stages named stage_0, stage_1, etc.
    """
    if not len(stages) or len(stages) != len(spacings):
        raise ValueError("provide at least one stage and one spacing per stage")
    expanded = []
    parts = _Parts()
    for i, (stage, spacing) in enumerate(zip(stages, spacings, strict=True)):
        expr = parts.stage(f"stage_{i}", stage)
        expanded.append(
            expr if _integer(spacing, "spacing", 1) == 1 else expr.upsample(spacing)
        )
    total = expanded[0]
    for expr in expanded[1:]:
        total = total * expr
    return parts.finish(total)


def frm(
    model: Stage, mask: Stage, complement_mask: Stage, *, factor: int
) -> FIRStructure:
    """
    Combine an interpolated model and its delayed complement through two masks.

    Parameters
    ----------
    model : :class:`int`, :class:`~fird.joint.FIRCoefficients`, :class:`~fird.expression.FIRExpression`, or :obj:`~numpy.typing.ArrayLike`
        Symmetric model with integer group delay after interpolation.
    mask, complement_mask : :class:`int`, :class:`~fird.joint.FIRCoefficients`, :class:`~fird.expression.FIRExpression`, or :obj:`~numpy.typing.ArrayLike`
        Filters for the model and complementary paths. The shorter path is
        delayed to match the longer; the delay difference must be integral.
    factor : :class:`int`
        Positive model tap spacing.

    Returns
    -------
    :class:`FIRStructure`
        Total and the named model and mask inputs. Any input can itself be
        the total of another structure.
    """
    parts = _Parts()
    prototype = parts.stage("model", model).upsample(factor)
    delay = prototype.group_delay
    if delay != int(delay):
        raise ValueError("FRM complement requires an integer model group delay")
    complement = FIRDelay(int(delay), gain=prototype.normalization_gain) - prototype
    direct = prototype * parts.stage("mask", mask)
    other = complement * parts.stage("complement_mask", complement_mask)
    target = max(direct.group_delay, other.group_delay)
    return parts.finish(
        _delay_by(direct, target - direct.group_delay)
        + _delay_by(other, target - other.group_delay)
    )


def tapped_cascade(
    *,
    stage: Stage | None = None,
    repeats: int = 1,
    stages: Sequence[Stage] | None = None,
    weights: Sequence[Stage] | None = None,
) -> FIRStructure:
    """
    Sum the aligned, weighted outputs of successive cascade prefixes.

    Parameters
    ----------
    stage : :class:`int`, :class:`~fird.joint.FIRCoefficients`, :class:`~fird.expression.FIRExpression`, or :obj:`~numpy.typing.ArrayLike`, optional
        Order, bank, expression, or fixed taps of a single repeated stage.
    repeats : :class:`int`, default: 1
        Number of uses of the same stage, sharing its coefficients.
    stages : :class:`~collections.abc.Sequence`, optional
        Explicit stages instead of a repeated stage. Each order creates an
        independent bank, even when two orders are equal.
    weights : :class:`~collections.abc.Sequence`, optional
        Order-zero stages for the bypass and each prefix. By default each is
        a new tunable scalar. Use a one-element tap vector for a fixed scalar.

    Returns
    -------
    :class:`FIRStructure`
        Total, weight_0 (bypass) through the last weight, and either
        stage or individually numbered stages starting at stage_0.
    """
    parts = _Parts()
    repeats = _integer(repeats, "repeats", 1)
    if stage is not None and stages is None:
        chain = [parts.stage("stage", stage)] * repeats
    elif stages is not None and len(stages) and stage is None and repeats == 1:
        chain = [parts.stage(f"stage_{i}", item) for i, item in enumerate(stages)]
    else:
        raise ValueError("provide stage with repeats or a nonempty stages sequence")
    if weights is None:
        weights = [0] * (len(chain) + 1)
    if len(weights) != len(chain) + 1:
        raise ValueError("provide one weight for the bypass and each stage")
    scalars = [parts.stage(f"weight_{i}", item) for i, item in enumerate(weights)]
    if any(w.group_delay != 0 for w in scalars):
        raise ValueError("weights must be order-zero stages without delay")
    total = scalars[0]
    prefix = None
    for item, weight in zip(chain, scalars[1:], strict=True):
        prefix = item if prefix is None else prefix * item
        if item.group_delay:
            if item.group_delay != int(item.group_delay):
                raise ValueError("branch alignment requires a whole number of samples")
            total = total * FIRDelay(int(item.group_delay))
        total = total + prefix * weight
    return parts.finish(total)


def sharpened_fir(
    prototype: Stage, *, passband_order: int = 1, stopband_order: int = 1
) -> FIRStructure:
    r"""
    Sharpen a symmetric FIR prototype by cascading repeated uses of it.

    Parameters
    ----------
    prototype : :class:`int`, :class:`~fird.joint.FIRCoefficients`, :class:`~fird.expression.FIRExpression`, or :obj:`~numpy.typing.ArrayLike`
        Symmetric stage with normalized signed amplitude near one in the
        passband and zero in the stopband. Its group delay must be integral
        when passband_order is positive.
    passband_order, stopband_order : :class:`int`, default: 1
        Nonnegative numbers of vanishing derivatives of the sharpening
        polynomial at one and zero, respectively.

    Returns
    -------
    :class:`FIRStructure`
        The named prototype and sharpened total, sharing the prototype's taps.

    Notes
    -----
    For prototype amplitude :math:`A`, passband order :math:`m`, and stopband
    order :math:`n`, the Kaiser--Hamming amplitude map
    (:ref:`ref-kaiser-hamming1977`) is

    .. math::

       P(A) = A^{n+1} \sum_{k=0}^{m} \binom{n+k}{k} \left(1-A\right)^k.

    The default gives :math:`3A^2-2A^3`. Both orders zero leave the
    prototype unchanged. For degree :math:`d=m+n+1`, prototype delay
    :math:`\tau`, and normalization gain :math:`g`, the total has delay
    :math:`d\tau` and normalization gain :math:`g^d`.
    """
    m = _integer(passband_order, "passband_order")
    n = _integer(stopband_order, "stopband_order")
    parts = _Parts()
    stage = parts.stage("prototype", prototype)
    if stage._layout()[2] is not Symmetry.EVEN:
        raise ValueError("sharpening requires a symmetric prototype")
    total = stage
    for _ in range(n):
        total = total * stage

    if m:
        delay = stage.group_delay
        if not delay.is_integer():
            raise ValueError("passband sharpening requires an integer group delay")
        complement = FIRDelay(int(delay), gain=stage.normalization_gain) - stage
        # Horner evaluation in the aligned complement. Fixed tap weights
        # change physical amplitude without changing the branch gain.
        factor = _FixedFIR((float(comb(n + m, m)),))
        for k in reversed(range(m)):
            product = factor * complement
            bypass = FIRDelay(int(product.group_delay), gain=product.normalization_gain)
            factor = _FixedFIR((float(comb(n + k, k)),)) * bypass + product
        total = total * factor
    return parts.finish(total)
