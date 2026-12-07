"""Sampling utilities for bandwise callable specifications."""

from collections.abc import Callable, Sequence

import numpy as np
import numpy.typing as npt

ResponseFunction = Callable[[float], float | tuple[float, float]]


def _sample_bands(
    bounds: Sequence[float],
    functions: ResponseFunction | Sequence[ResponseFunction],
    sample_number: Sequence[int] | int,
) -> list[tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]]:
    """
    Sample each band independently, retaining both sides of shared edges.

    Parameters
    ----------
    bounds : :class:`~collections.abc.Sequence` of :class:`float`
        Ordered, nonoverlapping band endpoint pairs normalized to Nyquist.
        Endpoints lie in the closed interval from zero to one.
    functions : :class:`~collections.abc.Callable` or :class:`~collections.abc.Sequence` of :class:`~collections.abc.Callable`
        One function for all bands, or one per band. Each receives a scalar
        frequency and returns a desired value or a pair containing the desired
        value and its nonnegative weight or deviation. Scalar outputs use one
        for the second component.
    sample_number : :class:`int` or :class:`~collections.abc.Sequence` of :class:`int`
        Number of samples per band, including both endpoints. Each count must
        be at least two; a scalar applies to all bands.
    """
    endpoints = np.asarray(bounds, dtype=float)
    if endpoints.ndim != 1 or not endpoints.size or endpoints.size % 2:
        raise ValueError("bounds must be a nonempty, even-length sequence")
    if not np.all(np.isfinite(endpoints)) or np.any((endpoints < 0) | (endpoints > 1)):
        raise ValueError("bounds must be finite and in [0, 1]")
    pairs = endpoints.reshape(-1, 2)
    if np.any(pairs[:, 0] >= pairs[:, 1]) or np.any(pairs[1:, 0] < pairs[:-1, 1]):
        raise ValueError(
            "bands must be ordered, nonoverlapping, and have positive widths"
        )
    if callable(functions):
        functions = [functions] * len(pairs)
    if len(functions) != len(pairs) or not all(callable(f) for f in functions):
        raise ValueError("functions must contain one callable per band")
    counts = (
        [sample_number] * len(pairs)
        if np.isscalar(sample_number)
        else list(sample_number)
    )
    if len(counts) != len(pairs) or any(
        isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n < 2
        for n in counts
    ):
        raise ValueError("sample_number must contain integers >= 2, one per band")
    result = []
    for (lo, hi), function, count in zip(pairs, functions, counts, strict=True):
        # linspace derives sample_step = (hi - lo) / (count - 1) and
        # includes both endpoints without cumulative step rounding.
        frequencies = np.linspace(lo, hi, count)
        values = []
        for frequency in frequencies:
            value = function(float(frequency))
            values.append(value if isinstance(value, tuple) else (value, 1))
        samples = np.asarray(values, dtype=float)
        if samples.shape != (count, 2) or not np.all(np.isfinite(samples)):
            raise ValueError(
                "functions must return finite scalars or (desired, weight/deviation) pairs"
            )
        if np.any(samples[:, 1] < 0):
            raise ValueError("weights/deviations must be nonnegative")
        result.append((frequencies, samples))
    return result
