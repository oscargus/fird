"""Evaluate and plot residuals in the native units of a response specification."""

from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, Literal, NamedTuple

import numpy as np
import numpy.typing as npt

from fird._cascade import _cascade_response, _IIRCascade
from fird._frequency import _nyquist
from fird._magnitude import _MagnitudeTarget
from fird._specification import (
    _BandTarget,
    _frequency_grid,
    _FunctionTarget,
    _sample_indices,
    _SampledAmplitudeTarget,
)
from fird.constraint import _ObjectiveUpperBound
from fird.objective import (
    ChromaticDispersionObjective,
    CompoundObjective,
    MinimaxObjective,
    PowerLeastSquaresObjective,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.lines import Line2D

ErrorView = Literal["absolute", "real", "imag"]


class _ErrorData(NamedTuple):
    frequencies: np.ndarray
    residual: np.ndarray
    pieces: np.ndarray
    sampled: bool
    delays: np.ndarray | None
    quantity: str
    target: np.ndarray
    weights: npt.ArrayLike


def _signed_taps(
    f: np.ndarray,
    taps: np.ndarray,
    *,
    period: int,
    even: bool,
    gain: float,
    cascade: npt.ArrayLike | _IIRCascade | None,
) -> np.ndarray:
    if np.iscomplexobj(taps) or not np.allclose(
        taps, taps[::-1] if even else -taps[::-1]
    ):
        raise ValueError(
            "Signed amplitude requires real symmetric or antisymmetric taps"
        )
    z = np.exp(-1j * np.pi * f)
    center = (len(taps) - 1) * period / 2
    centered = np.polynomial.polynomial.polyval(z**period, taps) * np.exp(
        1j * np.pi * f * center
    )
    values = centered.real if even else -centered.imag
    if cascade is not None:
        values *= np.abs(_cascade_response(cascade, f))
    return values / gain


def _spec_leaves(specs: Iterable) -> Iterable:
    for spec in specs:
        if isinstance(spec, _ObjectiveUpperBound):
            yield from _spec_leaves((spec.objective,))
        elif isinstance(spec, CompoundObjective):
            yield from _spec_leaves(child for child, _ in spec._terms)
        elif isinstance(spec, MinimaxObjective):
            yield from _spec_leaves(spec._objectives)
        else:
            yield getattr(spec, "_objective", spec)


def _leaves(specs: Iterable) -> Iterable:
    return (leaf for leaf in _spec_leaves(specs) if hasattr(leaf, "target_response"))


def _common_fs(specs: Iterable) -> float | None:
    rates = {
        leaf._clock_fs
        for leaf in _spec_leaves(specs)
        if getattr(leaf, "fs", None) is not None
    }
    return rates.pop() if len(rates) == 1 else None


def _default_error_specs(objectives: Iterable, constraints: Iterable) -> tuple:
    # Performance objectives define the default; hardware-only designs use constraints.
    return tuple(_leaves(objectives)) or tuple(_leaves(constraints))


def _bands(spec: object) -> np.ndarray:
    if hasattr(spec, "_cic"):
        return np.array([edges for edges, _, _, _ in _cic_rows(spec)])
    if hasattr(spec, "_bound_pairs"):
        return np.asarray(spec._bound_pairs)
    if getattr(spec, "_plot_counts", None) is not None:
        chunks = np.split(spec.frequencies, spec._plot_counts.cumsum()[:-1])
        return np.array([f[[0, -1]] for f in chunks])
    for name in ("frequency_range", "_frequency_bounds", "bounds"):
        if hasattr(spec, name):
            return np.asarray(getattr(spec, name)).reshape(-1, 2)
    return np.empty((0, 2))


def _cic_rows(spec: object) -> list:
    return [
        row
        for row in spec._cic.bands
        if not hasattr(spec, "_weight_points") or row[3] != 0
    ]


def _grid(
    spec: object, frequencies: npt.ArrayLike | None, bands: np.ndarray
) -> np.ndarray:
    if frequencies is None:
        frequencies = getattr(spec, "frequencies", getattr(spec, "_frequencies", None))
        if frequencies is None:
            if not len(bands):
                raise ValueError("Supply frequencies: there is no design grid")
            frequencies = np.concatenate([np.linspace(lo, hi, 101) for lo, hi in bands])
    grid = _frequency_grid(frequencies)
    if not grid.size:
        raise ValueError("frequencies must be nonempty")
    return grid


def _weights(  # noqa: PLR0911 -- band, sampled, and callable specifications store weights differently.
    spec: object, f: np.ndarray, mu: np.ndarray | None, bands: np.ndarray
) -> np.ndarray:
    if hasattr(spec, "_weight_points") and np.array_equal(f, spec._frequencies):
        return spec._weight_points
    if hasattr(spec, "_cic"):
        if not hasattr(spec, "_weights") and not hasattr(spec, "_weight_points"):
            return np.ones_like(f)
        return np.select(
            [(f >= lo) & (f <= hi) for (lo, hi), *_ in reversed(_cic_rows(spec))],
            [row[3] for row in reversed(_cic_rows(spec))],
        )
    if isinstance(spec, _FunctionTarget) and hasattr(spec, "_weight_points"):
        values = [spec._function(x * spec._function_nyquist) for x in f]
        return np.array([v[1] if isinstance(v, tuple) else 1 for v in values])
    if getattr(spec, "_weight_function", None) is not None:
        return spec._values(
            spec._weight_function(f * _nyquist(spec.fs)), "weights", f.shape
        )
    if hasattr(spec, "_weights") and len(bands):
        weights = np.ones_like(f)
        for (lo, hi), w in zip(bands, spec._weights, strict=True):
            inside = (f >= lo) & (f <= hi)
            weights[inside] = np.interp(f[inside], [lo, hi], np.broadcast_to(w, (2,)))
        return weights
    values = np.asarray(getattr(spec, "weights", getattr(spec, "_weight_points", 1)))
    if np.all(values == values.flat[0]):
        return values.flat[0]
    samples = getattr(spec, "frequencies", getattr(spec, "_frequencies", None))
    if getattr(spec, "_plot_counts", None) is not None:
        if np.array_equal(f, samples):
            return values
        result = np.empty_like(f)
        for indices in np.split(
            np.arange(len(samples)), spec._plot_counts.cumsum()[:-1]
        ):
            segment = samples[indices]
            inside = (f >= segment[0]) & (f <= segment[-1])
            result[inside] = np.interp(f[inside], segment, values[indices])
        return result
    rows = _sample_indices(f, samples)
    if mu is None:
        return values[rows]
    return values[np.ix_(rows, _sample_indices(mu, spec.delays))]


def _evaluate(
    spec: object,
    frequencies: npt.ArrayLike | None,
    target: npt.ArrayLike | Callable | None,
    *,
    nyquist: float,
    weighted: bool,
    response: Callable,
    signed: Callable | None,
    delays: npt.ArrayLike | None,
    base_delay: float | None,
    physical_order: int | None,
) -> _ErrorData:
    bands = _bands(spec)
    f = _grid(spec, frequencies, bands)
    mu = delays
    if base_delay is not None:
        if mu is None:
            mu = getattr(spec, "delays", None)
        if mu is None:
            raise ValueError("Supply delays: there is no design delay grid")
        mu = np.asarray(mu)
    pieces = np.zeros(len(f), dtype=int)
    if len(bands) and (target is None or weighted or hasattr(spec, "_cic")):
        pieces.fill(-1)
        for i, (lo, hi) in enumerate(bands):
            pieces[(lo <= f) & (f <= hi)] = i
        if np.any(pieces < 0):
            raise ValueError(
                "Requested frequencies fall outside the specification bands"
            )
    native_samples = np.array_equal(f, getattr(spec, "_frequencies", None))
    if native_samples and hasattr(spec, "_cic"):
        # CIC sample grids have the same number of rows per active band.
        pieces = np.repeat(np.arange(len(bands)), len(f) // len(bands))
    counts = getattr(spec, "_points", getattr(spec, "_plot_counts", None))
    if counts is not None and np.array_equal(
        f, getattr(spec, "frequencies", getattr(spec, "_frequencies", None))
    ):
        pieces = np.repeat(np.arange(len(counts)), counts)
    explicit_target = target is not None
    if target is None:
        if mu is not None:
            if hasattr(spec, "delay_bounds") and np.any(
                (mu < spec.delay_bounds[0]) | (mu > spec.delay_bounds[1])
            ):
                raise ValueError(
                    "Requested delays fall outside the specification range"
                )
            target = spec.target_response(f, mu, base_delay=base_delay)
        elif native_samples:
            target = spec._desired_value_points
        elif isinstance(spec, ChromaticDispersionObjective):
            target = spec.target_response(f, physical_order=physical_order)
        elif hasattr(spec, "_cic"):
            target = np.array([row[1] for row in _cic_rows(spec)])[pieces]
        else:
            target = spec.target_response(f)
    elif callable(target):
        grid = f * nyquist
        target = target(grid) if mu is None else target(grid[:, None], mu[None, :])
    if isinstance(spec, (_BandTarget, _SampledAmplitudeTarget, _FunctionTarget)):
        if signed is None:
            raise ValueError("Signed amplitude requires a linear-phase FIR output")
        quantity = "signed"
        actual = signed(f)
        if hasattr(spec, "_cic"):
            cascade = np.array([row[2] for row in _cic_rows(spec)])[pieces]
            actual = actual * np.where(cascade, spec._cic.response(f), 1)
        elif np.ndim(getattr(spec, "_response_multiplier", 1)):
            actual *= spec._response_multiplier[_sample_indices(f, spec._frequencies)]
    else:
        quantity = "complex"
        actual = response(f) if mu is None else response(f, mu)
        if isinstance(spec, _MagnitudeTarget):
            quantity = "magnitude"
            actual = np.abs(actual)
            if isinstance(spec, PowerLeastSquaresObjective):
                quantity = "power"
                actual = actual**2
    target = np.broadcast_to(target, actual.shape)
    if not np.all(np.isfinite(target)):
        raise ValueError("Target is undefined on the requested grid")
    if quantity != "complex" and np.iscomplexobj(target) and np.any(target.imag != 0):
        raise ValueError("A real response quantity requires a real target")
    error = actual - target
    weights = _weights(spec, f, mu, bands) if weighted else 1
    sampled = (
        not len(bands)
        and not callable(getattr(spec, "desired_values", None))
        and getattr(spec, "_target_function", None) is None
    )
    if mu is not None:
        desired = getattr(spec, "desired_values", None)
        sampled = desired is not None and not callable(desired)
    return _ErrorData(
        f,
        error * weights,
        pieces,
        sampled and not explicit_target,
        mu,
        quantity,
        target,
        weights,
    )


def _error_data(
    specs: Iterable,
    spec: object,
    frequencies: npt.ArrayLike | None,
    target: npt.ArrayLike | Callable | None,
    *,
    nyquist: float,
    weighted: bool,
    response: Callable,
    signed: Callable | None = None,
    delays: npt.ArrayLike | None = None,
    base_delay: float | None = None,
    physical_order: int | None = None,
) -> _ErrorData:
    if frequencies is not None:
        frequencies = np.asarray(frequencies) / nyquist
    if spec is not None:
        candidates = list(_leaves([spec]))
        if not candidates:
            raise ValueError("Selected specification has no response target")
    else:
        candidates = list(dict.fromkeys(_leaves(specs)))
    if not candidates:
        if target is None or weighted:
            raise ValueError(
                "No response target or weights: supply a target-bearing spec or an explicit target"
            )
        candidates = [None]
    result = None
    for candidate in candidates:
        try:
            current = _evaluate(
                candidate,
                frequencies,
                target,
                nyquist=nyquist,
                weighted=weighted,
                response=response,
                signed=signed,
                delays=delays,
                base_delay=base_delay,
                physical_order=physical_order,
            )
        except ValueError as exc:
            if len(candidates) == 1:
                raise
            raise ValueError(
                "No unique target on this grid; select spec explicitly"
            ) from exc
        if result is None:
            result = current
            continue
        if not all(
            np.array_equal(getattr(result, field), getattr(current, field))
            for field in ("frequencies", "delays", "quantity", "target", "residual")
        ) or (weighted and not np.array_equiv(result.weights, current.weights)):
            raise ValueError("Multiple response targets; select spec explicitly")
        # Respect both domains even when the target values agree at every sample.
        cuts = (np.diff(result.pieces) != 0) | (np.diff(current.pieces) != 0)
        result = result._replace(
            pieces=np.r_[0, np.cumsum(cuts)], sampled=result.sampled or current.sampled
        )
    return result


def _plot_error(
    ax: "Axes",
    data: _ErrorData,
    view: ErrorView,
    peak: bool,
    scale: float,
    **kwargs: object,
) -> list["Line2D"]:
    f, error, pieces, sampled = (
        data.frequencies,
        data.residual,
        data.pieces,
        data.sampled,
    )
    if view == "absolute":
        values = np.abs(error)
    elif view == "real":
        values = error.real
    elif view == "imag":
        values = error.imag
    else:
        raise ValueError("view must be 'absolute', 'real', or 'imag'")
    if peak:
        if view != "absolute":
            raise ValueError("Peak over delays requires absolute error")
        values = np.max(values, axis=1)
    if sampled:
        kwargs.setdefault("linestyle", "none")
        kwargs.setdefault("marker", ".")
    # Break the curve even when no requested sample lies inside the gap.
    cuts = np.flatnonzero(np.diff(pieces)) + 1
    lines = []
    for group in np.split(np.arange(len(f)), cuts):
        lines.extend(ax.plot(f[group] * scale, values[group], **kwargs))
    return lines
