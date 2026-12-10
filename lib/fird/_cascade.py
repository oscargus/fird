"""Known output-clock filters used in sampled FIR specifications."""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt


@dataclass(frozen=True)
class _IIRCascade:
    numerator: np.ndarray
    denominator: np.ndarray


def _coefficients(values: npt.ArrayLike, name: str) -> np.ndarray:
    coefficients = np.atleast_1d(values)
    if (
        coefficients.ndim != 1
        or not coefficients.size
        or coefficients.dtype.kind not in "biufc"
        or not np.all(np.isfinite(coefficients))
    ):
        raise ValueError(f"{name} must be a nonempty finite 1D coefficient array")
    return coefficients.astype(np.result_type(coefficients, np.float64), copy=True)


def _known_cascade(
    numerator: npt.ArrayLike | None, denominator: npt.ArrayLike | None
) -> npt.ArrayLike | _IIRCascade | None:
    if denominator is None:
        return numerator
    if numerator is None:
        raise ValueError("cascade_denominator requires a cascade_filter numerator")
    b = _coefficients(numerator, "cascade_filter")
    a = _coefficients(denominator, "cascade_denominator")
    if a[0] == 0:
        raise ValueError("cascade_denominator must have a nonzero leading coefficient")
    a = np.trim_zeros(a, "b")
    if len(a) == 1:
        return b / a[0]
    return _IIRCascade(b, a)


def _cascade_response(
    cascade: npt.ArrayLike | _IIRCascade, frequencies: np.ndarray
) -> np.ndarray:
    z = np.exp(-1j * np.pi * frequencies)
    if not isinstance(cascade, _IIRCascade):
        taps = np.atleast_1d(np.asarray(cascade, dtype=complex))
        if taps.ndim != 1 or not taps.size or not np.all(np.isfinite(taps)):
            raise ValueError("cascade_filter must be a nonempty finite 1D array")
        return np.polynomial.polynomial.polyval(z, taps)
    a = cascade.denominator
    denominator = np.polynomial.polynomial.polyval(z, a)
    # Testing exact zero would miss unit-circle poles, e.g. at Nyquist.
    tolerance = np.finfo(float).eps * len(a) * np.sum(np.abs(a))
    singular = np.abs(denominator) <= tolerance
    if np.any(singular):
        frequency = frequencies[singular][0]
        raise ValueError(
            f"cascade_denominator is numerically zero at frequency {frequency:g}"
        )
    return np.polynomial.polynomial.polyval(z, cascade.numerator) / denominator


def _require_fir_cascade(cascade: object, specification: str) -> None:
    if isinstance(cascade, _IIRCascade):
        raise ValueError(f"{specification} does not support an IIR cascade")
