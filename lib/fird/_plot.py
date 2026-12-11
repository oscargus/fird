"""Plot solved taps and frequency responses."""

from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal

import numpy as np
import numpy.typing as npt

from fird._frequency import _nyquist, _PlotRate, _Unset

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.lines import Line2D

ResponseMode = Literal["magnitude", "db", "power", "phase", "signed"]


def _plot_axes(ax: "Axes | None") -> "Axes":
    if ax is None:
        from matplotlib.pyplot import gca  # noqa: PLC0415 (optional dependency)

        return gca()
    return ax


def _plot_frequency_grid(
    frequencies: npt.ArrayLike | None, scale: float, *, two_sided: bool
) -> np.ndarray:
    if frequencies is None:
        return np.linspace(-1.0 if two_sided else 0.0, 1.0, 1025)
    return np.asarray(frequencies) / scale


def _plot_nyquist(ax: "Axes", fs: _PlotRate, stored: float | None) -> float:
    rate = stored if isinstance(fs, _Unset) else fs
    nyquist = _nyquist(rate)
    normalized = "Frequency (normalized to Nyquist)"
    physical = "Frequency (Hz)"
    if ax.get_xlabel() in ("", normalized, physical):
        ax.set_xlabel(normalized if rate is None else physical)
    return nyquist


def _plot_response(  # noqa: PLR0917
    ax: "Axes",
    frequencies: npt.ArrayLike,
    response: np.ndarray,
    mode: ResponseMode,
    reference_delay: float | None,
    scale: float,
    **plot_kwargs: object,
) -> list["Line2D"]:
    grid = np.asarray(frequencies, dtype=float)
    if grid.ndim != 1 or not grid.size or not np.all(np.isfinite(grid)):
        raise ValueError("frequencies must be a nonempty finite 1D grid")
    if reference_delay is not None and mode != "signed":
        raise ValueError("reference_delay is only used for signed amplitude")
    if mode == "signed":
        if reference_delay is None or not np.isfinite(reference_delay):
            raise ValueError("signed amplitude requires a finite reference_delay")
        rotation = np.exp(1j * np.pi * grid * reference_delay)
        compensated = response * (rotation[:, None] if response.ndim == 2 else rotation)
        if not np.allclose(compensated.imag, 0, atol=1e-10):
            raise ValueError("response is not real after removing the reference delay")
        values = compensated.real
    elif mode == "phase":
        values = np.unwrap(np.angle(response), axis=0)
    elif mode == "power":
        values = np.abs(response) ** 2
    elif mode == "db":
        with np.errstate(divide="ignore"):
            values = 20 * np.log10(np.abs(response))
    elif mode == "magnitude":
        values = np.abs(response)
    else:
        raise ValueError(f"Unknown frequency response mode: {mode!r}")
    return ax.plot(grid * scale, values, **plot_kwargs)


def _plot_taps(
    ax: "Axes",
    series: Sequence[tuple[np.ndarray, np.ndarray, str | None]],
    *,
    x_offset: float | None = None,
    x_shift: float = 0.0,
    **stem_kwargs: object,
) -> None:
    from matplotlib.ticker import MaxNLocator  # noqa: PLC0415 (optional dependency)

    traces = []
    for positions, taps, label in series:
        if np.iscomplexobj(taps):
            for component, values in (("Real", taps.real), ("Imaginary", taps.imag)):
                name = f"{label} ({component})" if label else component
                traces.append((positions, values, name))
        else:
            traces.append((positions, taps, label))

    # Center each group on its sample, even for many complex branches.
    count = len(traces)
    spacing = min(0.12, 0.6 / count) if x_offset is None else x_offset
    if not np.isfinite(spacing) or spacing < 0:
        raise ValueError("x_offset must be finite and nonnegative")
    if not np.isfinite(x_shift):
        raise ValueError("x_shift must be finite")
    for i, (positions, values, name) in enumerate(traces):
        offset = x_shift + (i - (count - 1) / 2) * spacing
        color = f"C{i % 10}"
        style = {
            "linefmt": color + "-",
            "markerfmt": color + ("o", "s")[i % 2],
            "basefmt": "k-",
            **stem_kwargs,
        }
        ax.stem(positions + offset, values, label=name, **style)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))
    ax.set(xlabel="Tap index", ylabel="Coefficient")
