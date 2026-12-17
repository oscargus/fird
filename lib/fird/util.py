from collections.abc import Iterator
from functools import lru_cache
from math import ceil, floor
from numbers import Integral
from typing import TypedDict

import numpy as np
import numpy.typing as npt

from fird.symmetry import Symmetry


def _integer(value: int, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _fir_basis(
    indices: npt.ArrayLike,
    frequency: float,
    *,
    odd_order: bool,
    symmetry: Symmetry,
    period: int,
) -> npt.NDArray[np.float64]:
    """
    Return the real amplitude basis for a linear-phase FIR filter.

    Parameters
    ----------
    indices : :obj:`~numpy.typing.ArrayLike`
        Independent coefficient indices ordered from the center outwards.
    frequency : :class:`float`
        Frequency normalized to Nyquist.
    odd_order : :class:`bool`
        Whether the filter order is odd, giving half-sample tap offsets
        relative to the symmetry center.
    symmetry : :class:`~fird.symmetry.Symmetry`
        Select the cosine basis for symmetric taps or the sine basis for
        antisymmetric taps.
    period : :class:`int`
        Spacing of designed tap positions in samples.
    """
    indices = np.asarray(indices)
    positions = indices + 0.5 if odd_order else indices
    angles = positions * frequency * period * np.pi
    basis = 2 * (np.cos(angles) if symmetry is Symmetry.EVEN else np.sin(angles))
    if not odd_order and symmetry is Symmetry.EVEN:
        basis = np.where(indices == 0, 1, basis)
    return basis


def expand(a: npt.NDArray[float], m: int) -> npt.NDArray[float]:
    """
    Insert zeros/expand array.

    Insert :math:`m-1` zeros between every element of *a*.
    Useful for upsampling impulse responses.

    Parameters
    ----------
    a : 1D :obj:`~numpy.typing.ArrayLike`
        The array to expand.
    m : :class:`int`
        Expansion factor.
    """
    # Create a new array with space for the original elements and the zeros
    result = np.zeros(m * len(a), dtype=a.dtype)

    # Place the original elements at the correct positions
    result[::m] = a
    return result


def magnitude_response(
    impulse_response: npt.NDArray[float], frequencies: npt.NDArray[float]
) -> npt.NDArray[float]:
    """
    Determine magnitude response from impulse response.

    Parameters
    ----------
    impulse_response : :obj:`~numpy.typing.ArrayLike`
        Impulse response.
    frequencies : :obj:`~numpy.typing.ArrayLike`
        Frequency-points.

    Returns
    -------
    :class:`~numpy.ndarray`
        The frequency response.
    """
    wexp = np.exp(-1j * frequencies * np.pi)
    return np.abs(
        np.polynomial.polynomial.polyval(wexp, impulse_response, tensor=False)
    )


def _plot_mag(
    a: npt.NDArray[float], zero_phase: bool, plot_db: bool
) -> npt.NDArray[float]:
    """
    Adapt magnitude values for plotting based on the *zero_phase* and *plot_db* arguments.

    Parameters
    ----------
    a : :class:`~numpy.ndarray`
        Response values to transform for plotting.
    zero_phase : :class:`bool`
        Retain signed zero-phase values when True and decibel plotting is
        disabled. Otherwise use the absolute response.
    plot_db : :class:`bool`
        Convert the absolute response to decibels when True, regardless of
        the zero-phase setting.
    """
    if plot_db:
        with np.errstate(divide="ignore"):
            return 20 * np.log10(np.abs(a))
    if not zero_phase:
        return np.abs(a)
    return a


class CoefficientValueStatistics(TypedDict):
    """Counts and extrema of values on a bounded fixed-point grid."""

    value_count: int
    positive_count: int
    negative_count: int
    zero_possible: bool
    minimum: float | None
    maximum: float | None
    fixed_value: float | None


@lru_cache(maxsize=4096)
def _spt_count_up_to(upper: int, terms: int) -> int:
    """
    Count nonnegative integers under an inclusive bound with a CSD digit budget.

    Parameters
    ----------
    upper : :class:`int`
        Inclusive integer upper bound. Negative bounds give an empty set.
    terms : :class:`int`
        Maximum number of nonzero CSD digits. Negative budgets give an empty set.
    """
    if upper < 0 or terms < 0:
        return 0
    if upper == 0 or terms == 0:
        return 1
    # Even values have a zero low digit. Odd values are 4*k+1 or 4*k-1;
    # removing their low signed digit also removes the following zero digit.
    return (
        _spt_count_up_to(upper // 2, terms)
        + _spt_count_up_to((upper - 1) // 4, terms - 1)
        + _spt_count_up_to((upper + 1) // 4, terms - 1)
        - 1
    )


def _coefficient_value_count(first: int, last: int, terms: int | None) -> int:
    """
    Count signed grid indices in an inclusive interval.

    Parameters
    ----------
    first, last : :class:`int`
        Inclusive integer endpoints.
    terms : :class:`int` or :obj:`None`
        Maximum nonzero CSD digits, or None for an unrestricted grid.
    """
    if first > last:
        return 0
    if terms is None:
        return last - first + 1

    def positive_count(low: int, high: int) -> int:
        if low > high:
            return 0
        return _spt_count_up_to(high, int(terms)) - _spt_count_up_to(
            low - 1, int(terms)
        )

    return (
        positive_count(max(1, first), last)
        + positive_count(max(1, -last), -first)
        + int(first <= 0 <= last)
    )


def _coefficient_grid(
    lower: float, upper: float, fractional_bits: int, max_spt_terms: int | None
) -> tuple[int, int, int]:
    if (
        isinstance(fractional_bits, bool)
        or not isinstance(fractional_bits, Integral)
        or fractional_bits < 0
    ):
        raise ValueError("fractional_bits must be a nonnegative integer")
    if max_spt_terms is not None and (
        isinstance(max_spt_terms, bool)
        or not isinstance(max_spt_terms, Integral)
        or max_spt_terms < 0
    ):
        raise ValueError("max_spt_terms must be a nonnegative integer or None")
    if not np.isfinite(lower) or not np.isfinite(upper):
        raise ValueError("coefficient statistics require finite bounds")
    scale = 2 ** int(fractional_bits)
    return ceil(lower * scale), floor(upper * scale), scale


def coefficient_value_statistics(
    lower: float,
    upper: float,
    fractional_bits: int,
    *,
    max_spt_terms: int | None = None,
) -> CoefficientValueStatistics:
    r"""
    Count representable values in a finite physical coefficient interval.

    For interval :math:`\left[l,u\right]` and :math:`F` fractional bits, count
    :math:`q\,2^{-F}` for integers
    :math:`\left\lceil2^F l\right\rceil\leq q\leq\left\lfloor2^F u\right\rfloor`.
    Without a term limit the count is
    :math:`\max\left(0,\left\lfloor2^F u\right\rfloor-\left\lceil2^F l\right\rceil+1\right)`.
    Endpoints are rounded inwards to the fixed-point grid. Optionally count
    only values whose canonical signed-digit representation has at most
    ``max_spt_terms`` nonzero digits. Counts are exact Python integers; a digit
    recurrence avoids enumerating the interval. Gain is already included in
    the supplied physical endpoints. For adaptive-gain FIR designs, obtain
    endpoints with ``BoundSolver(..., unity_gain=False)`` and the same gain
    and precision as the final design. Do not normalize these endpoints by
    gain: CSD/SPT counts describe the actual coefficient grid. Interval counts
    do not encode correlations between coefficients and the shared gain.

    Returns counts by sign, whether zero is possible, attainable minimum and
    maximum, and ``fixed_value`` when exactly one value remains. Empty
    intervals have zero counts and None extrema. ``fractional_bits`` and an
    optional term limit must be nonnegative integers.

    Parameters
    ----------
    lower, upper : :class:`float`
        Finite physical endpoints :math:`l` and :math:`u`.
    fractional_bits : :class:`int`
        Nonnegative fractional precision :math:`F`.
    max_spt_terms : :class:`int`, optional
        Maximum number :math:`K` of nonzero CSD digits per value. None
        counts every fixed-point value in the interval.

    Returns
    -------
    :class:`~fird.util.CoefficientValueStatistics`
        Counts by sign, zero membership, extrema, and the sole candidate
        when exactly one value is possible.
    """
    low, high, scale = _coefficient_grid(lower, upper, fractional_bits, max_spt_terms)

    def count(first: int, last: int) -> int:
        return _coefficient_value_count(first, last, max_spt_terms)

    total = count(low, high)
    minimum = maximum = None
    if total and max_spt_terms is None:
        minimum, maximum = low / scale, high / scale
    elif total:
        # Locate attainable extrema by rank on the digit-limited grid.
        left, right = low, high
        while left < right:
            mid = (left + right) // 2
            if count(low, mid):
                right = mid
            else:
                left = mid + 1
        minimum = left / scale
        left, right = low, high
        while left < right:
            mid = (left + right + 1) // 2
            if count(mid, high):
                left = mid
            else:
                right = mid - 1
        maximum = left / scale
    return {
        "value_count": total,
        "positive_count": count(max(1, low), high),
        "negative_count": count(low, min(-1, high)),
        "zero_possible": low <= 0 <= high,
        "minimum": minimum,
        "maximum": maximum,
        "fixed_value": minimum if total == 1 else None,
    }


def coefficient_values(
    lower: float,
    upper: float,
    fractional_bits: int,
    *,
    max_spt_terms: int | None = None,
    max_values: int = 100_000,
) -> npt.NDArray[np.float64]:
    r"""
    Enumerate representable values in a finite physical coefficient interval.

    Return the candidates counted by :func:`~fird.util.coefficient_value_statistics`
    in ascending order, optionally restricting their nonzero CSD digit count.
    Endpoints are rounded inwards to the grid :math:`q2^{-F}`. Gain is already
    included in the physical endpoints; no gain normalization is applied.
    Candidate values need not satisfy coupled filter constraints together.

    Parameters
    ----------
    lower, upper : :class:`float`
        Finite physical coefficient endpoints. Reversed intervals are empty.
    fractional_bits : :class:`int`
        Nonnegative fractional precision :math:`F`.
    max_spt_terms : :class:`int`, optional
        Maximum number of nonzero CSD digits per value. None includes every
        fixed-point value in the interval. Zero includes only zero, if bounded.
    max_values : :class:`int`, default: 100000
        Positive maximum number of returned candidates. The exact count is
        checked before enumeration or allocation.

    Returns
    -------
    :class:`~numpy.ndarray`
        Sorted, distinct physical values, or an empty one-dimensional array.

    Raises
    ------
    ValueError
        If endpoints are not finite, precision or digit budget is invalid,
        or the candidate count exceeds ``max_values`` or that limit is invalid.

    Notes
    -----
    Enumeration skips empty integer subintervals using the CSD counting
    recurrence, so sparse candidate sets do not require scanning the whole grid.
    Use :func:`~fird.util.coefficient_value_statistics` to inspect large sets
    without enumerating them.
    """
    if (
        isinstance(max_values, bool)
        or not isinstance(max_values, Integral)
        or max_values < 1
    ):
        raise ValueError("max_values must be a positive integer")
    low, high, scale = _coefficient_grid(lower, upper, fractional_bits, max_spt_terms)
    count = _coefficient_value_count(low, high, max_spt_terms)
    if count > max_values:
        raise ValueError(
            f"{count} coefficient values exceed max_values={max_values}; "
            "narrow the interval, reduce precision or max_spt_terms, "
            "or explicitly increase max_values"
        )
    indices = _coefficient_indices(low, high, count, max_spt_terms)
    return np.fromiter(
        (index / scale for index in indices), dtype=np.float64, count=count
    )


def _coefficient_indices(
    low: int, high: int, count: int, max_spt_terms: int | None
) -> Iterator[int]:
    if not count:
        return
    pending = [(low, high, count)]
    while pending:
        first, last, size = pending.pop()
        if size == last - first + 1:
            yield from range(first, last + 1)
            continue
        mid = (first + last) // 2
        left_size = _coefficient_value_count(first, mid, max_spt_terms)
        if size > left_size:
            pending.append((mid + 1, last, size - left_size))
        if left_size:
            pending.append((first, mid, left_size))
