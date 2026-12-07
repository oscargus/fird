"""Stem plots for solved FIR taps and Farrow branches."""

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from matplotlib.axes import Axes


def _plot_taps(
    ax: "Axes",
    series: Sequence[tuple[np.ndarray, np.ndarray, str | None]],
    *,
    x_offset: float | None = None,
    **stem_kwargs: object,
) -> None:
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
    for i, (positions, values, name) in enumerate(traces):
        offset = (i - (count - 1) / 2) * spacing
        color = f"C{i % 10}"
        style = {
            "linefmt": color + "-",
            "markerfmt": color + ("o", "s")[i % 2],
            "basefmt": "k-",
            **stem_kwargs,
        }
        ax.stem(positions + offset, values, label=name, **style)
    ax.set(xlabel="Tap index", ylabel="Coefficient")
