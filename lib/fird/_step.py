"""Shared sampling and real causal FIR unit-step expressions."""

from itertools import accumulate

import numpy as np
import numpy.typing as npt
import pyomo.environ as pyo
from pyomo.core.expr.numeric_expr import NumericValue

from fird._cascade import _require_fir_cascade


def _step_indices(samples: npt.ArrayLike) -> np.ndarray:
    indices = np.asarray(samples)
    if (
        indices.ndim != 1
        or not indices.size
        or indices.dtype.kind not in "iu"
        or np.any(indices < 0)
    ):
        raise ValueError("samples must be a nonempty vector of nonnegative integers")
    return indices.copy()


def _step_values(values: npt.ArrayLike, samples: np.ndarray) -> np.ndarray:
    if np.iscomplexobj(values):
        raise ValueError("step specifications must be real")
    result = np.broadcast_to(np.asarray(values, dtype=float), samples.shape)
    if not np.all(np.isfinite(result)):
        raise ValueError("step specifications must be finite")
    return result.copy()


def _step_response(
    problem: pyo.ConcreteModel, samples: np.ndarray
) -> list[NumericValue]:
    if not hasattr(problem, "_fir_response") or hasattr(problem, "FilterTapImag"):
        raise ValueError("step specifications require a real FIRDesigner")
    taps, period, cascade, gain = problem._fir_response
    _require_fir_cascade(cascade, "Step specifications")
    kernel = np.asarray([1.0] if cascade is None else cascade)
    if (
        kernel.ndim != 1
        or not kernel.size
        or np.iscomplexobj(kernel)
        or not np.all(np.isfinite(kernel))
    ):
        raise ValueError("step specifications require a finite real cascade")
    prefix = list(accumulate(real / gain for real, _ in taps))
    # A dilated FIR holds its cumulative sum between tap positions. Convolve
    # that step with the known cascade, including its startup and settled tail.
    return [
        pyo.quicksum(
            weight * prefix[min((int(sample) - lag) // period, len(prefix) - 1)]
            for lag, weight in enumerate(kernel[: int(sample) + 1])
        )
        for sample in samples
    ]
