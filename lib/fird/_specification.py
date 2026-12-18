"""Sampling utilities for bandwise callable specifications."""

from collections.abc import Callable, Iterator, Sequence
from numbers import Integral

import numpy as np
import numpy.typing as npt
import pyomo.environ as pyo
from pyomo.core.expr.numeric_expr import NumericValue

from fird._cascade import _cascade_response
from fird._frequency import _nyquist, _sample_indices
from fird.symmetry import _amplitude_symmetry, _FIRSymmetry
from fird.util import _fir_basis

ResponseFunction = Callable[[float], float | tuple[float, float]]


def _band_point_counts(
    points: Sequence[int] | int | None, bands: int
) -> tuple[int, ...]:
    """
    Return one sample count per band, including both endpoints.

    Parameters
    ----------
    points : :class:`int` or :class:`~collections.abc.Sequence` of :class:`int`, optional
        Shared count or one count per band. Defaults to 100 per band.
    bands : :class:`int`
        Number of specified bands.
    """
    if points is None:
        points = 100
    counts = (points,) * bands if np.isscalar(points) else tuple(points)
    if len(counts) != bands:
        raise ValueError(
            f"Length of points ({len(counts)}) must be the same as number of bands ({bands})"
        )
    if any(not isinstance(n, Integral) or n < 2 for n in counts):
        raise ValueError("points must contain integers of at least two per band")
    return tuple(int(n) for n in counts)


def _real_array(values: npt.ArrayLike, name: str) -> np.ndarray:
    array = np.asarray(values)
    if np.iscomplexobj(array) or (
        array.dtype.kind == "O" and any(np.iscomplexobj(value) for value in array.flat)
    ):
        raise ValueError(f"{name} must be real")
    return np.asarray(array, dtype=float)


def _frequency_grid(frequencies: npt.ArrayLike, fs: float | None = None) -> np.ndarray:
    grid = _real_array(frequencies, "frequencies")
    if fs is not None:
        grid = grid / _nyquist(fs)
    if grid.ndim != 1 or not np.all(np.abs(grid) <= 1):
        raise ValueError("frequencies must be a finite 1D array in [-1, 1]")
    return grid


def _linear_band_pairs(bounds: Sequence[float], fs: float | None = None) -> np.ndarray:
    endpoints = _frequency_grid(bounds, fs)
    if not endpoints.size:
        raise ValueError("bounds must be nonempty")
    if endpoints.size % 2:
        raise ValueError(f"bounds must be of even length, not {endpoints.size}")
    pairs = endpoints.reshape(-1, 2)
    if np.any(pairs[:, 0] > pairs[:, 1]) or np.any(pairs[1:, 0] < pairs[:-1, 1]):
        raise ValueError("band endpoints must be ordered and bands must not overlap")
    return pairs.copy()


class _SampledAmplitudeTarget:
    _response_multiplier = 1.0
    _points: tuple[int, ...] | None = None

    def _sample_functions(
        self,
        bounds: Sequence[float],
        functions: ResponseFunction | Sequence[ResponseFunction],
        sample_number: Sequence[int] | int,
        fs: float | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        bands = _sample_bands(bounds, functions, sample_number, fs=fs)
        self._points = tuple(len(f) for f, _ in bands)
        self._bound_pairs = np.array([f[[0, -1]] for f, _ in bands])
        frequencies = np.concatenate([f for f, _ in bands])
        values = np.concatenate([v for _, v in bands])
        return frequencies, values[:, 0], values[:, 1]

    def _band_slices(self) -> Iterator[slice]:
        # A shared edge can have two targets, so split by count, not frequency.
        start = 0
        for count in self._points or (len(self._frequencies),):
            yield slice(start, start + count)
            start += count

    def _copy_response_to(self, converted: "_SampledAmplitudeTarget") -> None:
        # Conversions use the already normalized grid, even for physical rates.
        converted._fs = self.fs
        converted._response_multiplier = self._response_multiplier
        if hasattr(self, "_cic_response"):
            converted._cic_response = self._cic_response
            converted._cascade_stopband = self._cascade_stopband

    def _response_rows(
        self,
        coefficients: pyo.Var,
        *,
        odd_order: bool,
        symmetry: _FIRSymmetry,
        period: int,
        fractional_bits: int | None,
        gain: float,
        cascade_filter: npt.ArrayLike | None,
        selection: slice | np.ndarray = slice(None),
    ) -> Iterator[NumericValue]:
        symmetry = _amplitude_symmetry(symmetry)
        frequencies = self._frequencies[selection]
        if not frequencies.size:
            return
        multiplier = np.broadcast_to(
            self._response_multiplier, self._frequencies.shape
        )[selection]
        if cascade_filter is not None:
            multiplier = multiplier * np.abs(
                _cascade_response(cascade_filter, frequencies)
            )
        indices = list(coefficients)
        scale = gain * 2 ** (fractional_bits or 0)
        for freq, mag in zip(frequencies, multiplier, strict=True):
            basis = _fir_basis(
                indices,
                freq,
                odd_order=odd_order,
                symmetry=symmetry,
                period=period,
            )
            yield (
                pyo.quicksum(
                    coefficient * value
                    for coefficient, value in zip(
                        coefficients.values(), basis, strict=True
                    )
                )
                * mag
                / scale
            )

    def target_response(self, frequencies: npt.ArrayLike) -> np.ndarray:
        """
        Return signed amplitudes at design samples without interpolating.

        Parameters
        ----------
        frequencies : 1D :obj:`~numpy.typing.ArrayLike`
            Frequencies normalized to Nyquist.

        Returns
        -------
        :class:`numpy.ndarray`
            Desired response in the supplied frequency order.
        """
        grid = _frequency_grid(frequencies)
        return self._desired_value_points[_sample_indices(grid, self._frequencies)]


class _BandTarget:
    def _band_weights(self, grid: np.ndarray) -> np.ndarray:
        values = np.ones_like(grid)
        for (lo, hi), weight in zip(self._bound_pairs, self._weights, strict=True):
            inside = (grid >= lo) & (grid <= hi)
            values[inside] = np.interp(
                grid[inside], [lo, hi], np.broadcast_to(weight, (2,))
            )
        return values

    def target_response(self, frequencies: npt.ArrayLike) -> np.ndarray:
        """
        Evaluate the band target, returning NaN in gaps; later bands own shared edges.

        Parameters
        ----------
        frequencies : 1D :obj:`~numpy.typing.ArrayLike`
            Frequencies normalized to Nyquist.

        Returns
        -------
        :class:`numpy.ndarray`
            Desired response in the supplied frequency order.
        """
        grid = _frequency_grid(frequencies)
        values = np.full(grid.shape, np.nan)
        for bounds, desired in zip(
            self._bound_pairs, self._desired_values_pairs, strict=True
        ):
            inside = (grid >= bounds[0]) & (grid <= bounds[1])
            values[inside] = self._band_values(grid[inside], bounds, desired)
        return values

    def _band_values(
        self, grid: np.ndarray, bounds: Sequence, desired: Sequence
    ) -> np.ndarray:
        return np.interp(grid, bounds, desired)


class _FunctionTarget:
    _function_nyquist: float = 1.0

    def _generate_values(
        self,
    ) -> tuple[npt.NDArray[float], npt.NDArray[float], npt.NDArray[float]]:
        frequencies = []
        targets = []
        weights = []
        for bounds, points in zip(self._bound_pairs, self._points, strict=True):
            for frequency in np.linspace(*bounds, points):
                value = self._function(frequency * self._function_nyquist)
                target, weight = value if isinstance(value, tuple) else (value, 1)
                frequencies.append(frequency)
                targets.append(target)
                weights.append(weight)
        return np.asarray(frequencies), np.asarray(targets), np.asarray(weights)

    def _callable_amplitudes(self, grid: np.ndarray) -> np.ndarray:
        outputs = (
            self._function(frequency * self._function_nyquist) for frequency in grid
        )
        targets = [value[0] if isinstance(value, tuple) else value for value in outputs]
        amplitudes = _real_array(targets, "desired_values")
        if amplitudes.shape != grid.shape or not np.all(np.isfinite(amplitudes)):
            raise ValueError("desired_values must be finite scalars")
        return amplitudes

    def target_response(self, frequencies: npt.ArrayLike) -> np.ndarray:
        """
        Evaluate the callable amplitude target, returning NaN outside its bands.

        Parameters
        ----------
        frequencies : 1D :obj:`~numpy.typing.ArrayLike`
            Frequencies normalized to Nyquist.

        Returns
        -------
        :class:`numpy.ndarray`
            Desired response in the supplied frequency order.
        """
        grid = _frequency_grid(frequencies)
        values = np.full(grid.shape, np.nan)
        for lower, upper in self._bound_pairs:
            inside = (grid >= lower) & (grid <= upper)
            values[inside] = self._callable_amplitudes(grid[inside])
        return values


def _sample_bands(
    bounds: Sequence[float],
    functions: ResponseFunction | Sequence[ResponseFunction],
    sample_number: Sequence[int] | int,
    *,
    fs: float | None = None,
    two_sided: bool = False,
) -> list[tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]]:
    """
    Sample each band independently, retaining both sides of shared edges.

    Parameters
    ----------
    bounds : :class:`~collections.abc.Sequence` of :class:`float`
        Ordered, nonoverlapping band endpoint pairs normalized to Nyquist.
        Endpoints lie between zero and one by default.
    functions : :class:`~collections.abc.Callable` or :class:`~collections.abc.Sequence` of :class:`~collections.abc.Callable`
        One function for all bands, or one per band. Each receives a scalar
        frequency and returns a desired value or a pair containing the desired
        value and its nonnegative weight or deviation. Scalar outputs use one
        for the second component.
    sample_number : :class:`int` or :class:`~collections.abc.Sequence` of :class:`int`
        Number of samples per band, including both endpoints. Each count must
        be at least two; a scalar applies to all bands.
    fs : :class:`float`, optional
        Sample rate for the band edges and function arguments.
    two_sided : :class:`bool`, default: False
        Allow negative frequencies down to negative Nyquist.
    """
    if np.iscomplexobj(bounds):
        raise ValueError("bounds must be real")
    nyquist = _nyquist(fs)
    endpoints = np.asarray(bounds, dtype=float) / nyquist
    if endpoints.ndim != 1 or not endpoints.size or endpoints.size % 2:
        raise ValueError("bounds must be a nonempty, even-length sequence")
    minimum = -1 if two_sided else 0
    if not np.all(np.isfinite(endpoints)) or np.any(
        (endpoints < minimum) | (endpoints > 1)
    ):
        raise ValueError(f"bounds must be finite and in [{minimum}, 1]")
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
            value = function(float(frequency * nyquist))
            values.append(value if isinstance(value, tuple) else (value, 1))
        if np.iscomplexobj(values):
            raise ValueError(
                "functions must return real targets and weights/deviations"
            )
        samples = np.asarray(values, dtype=float)
        if samples.shape != (count, 2) or not np.all(np.isfinite(samples)):
            raise ValueError(
                "functions must return finite scalars or (desired, weight/deviation) pairs"
            )
        if np.any(samples[:, 1] < 0):
            raise ValueError("weights/deviations must be nonnegative")
        result.append((frequencies, samples))
    return result
