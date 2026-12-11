"""Sampled group delay of an FIR stage and a known output-clock cascade."""

from numbers import Real

import numpy as np
import numpy.typing as npt
import pyomo.environ as pyo
from pyomo.common.modeling import unique_component_name

from fird._cascade import _cascade_response, _IIRCascade
from fird._response import _complex_parts, _fold_basis
from fird._specification import _frequency_grid, _real_array


def _polynomial_delay(
    taps: np.ndarray,
    frequencies: np.ndarray,
    period: int = 1,
    *,
    denominator: bool = False,
) -> np.ndarray:
    z = np.exp(-1j * np.pi * period * frequencies)
    response = np.polynomial.polynomial.polyval(z, taps)
    singular = np.abs(response) <= np.finfo(float).eps * len(taps) * np.sum(
        np.abs(taps)
    )
    if np.any(singular):
        cause = "plant pole" if denominator else "response zero"
        raise ValueError(
            f"group delay is undefined at a {cause} (frequency {frequencies[singular][0]:g})"
        )
    moment = np.polynomial.polynomial.polyval(z, period * np.arange(len(taps)) * taps)
    return (moment / response).real


def _cascade_delay(
    cascade: npt.ArrayLike | _IIRCascade, frequencies: np.ndarray
) -> np.ndarray:
    if isinstance(cascade, _IIRCascade):
        return _polynomial_delay(cascade.numerator, frequencies) - _polynomial_delay(
            cascade.denominator, frequencies, denominator=True
        )
    return _polynomial_delay(np.atleast_1d(cascade), frequencies)


def _delay_limit(value: float, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not np.isfinite(value)
        or value < 0
    ):
        raise ValueError(f"{name} must be finite and nonnegative")
    return float(value)


class _GroupDelaySpec:
    _supports_complex_response = True

    def __init__(
        self,
        frequencies: npt.ArrayLike,
        min_magnitude: float,
        free_offset: bool,
        reference_frequency: float | None,
        *,
        fs: float | None = None,
    ) -> None:
        self._fs = fs
        self.frequencies = _frequency_grid(frequencies, fs).copy()
        if not self.frequencies.size:
            raise ValueError("frequencies must be nonempty")
        self.min_magnitude = _delay_limit(min_magnitude, "min_magnitude")
        if not self.min_magnitude:
            raise ValueError("min_magnitude must be strictly positive")
        if not isinstance(free_offset, bool):
            raise TypeError("free_offset must be a bool")
        if reference_frequency is not None:
            if free_offset:
                raise ValueError(
                    "free_offset and reference_frequency are mutually exclusive"
                )
            reference_frequency = float(_frequency_grid([reference_frequency], fs)[0])
        self.free_offset = free_offset
        self.reference_frequency = reference_frequency

    def _values(self, value: npt.ArrayLike, name: str) -> np.ndarray:
        result = np.broadcast_to(_real_array(value, name), self.frequencies.shape)
        if not np.all(np.isfinite(result)):
            raise ValueError(f"{name} must be finite")
        return result.copy()

    def _delay_rows(
        self, problem: pyo.Block, grid: np.ndarray, lift_power: bool
    ) -> list[tuple]:
        if not hasattr(problem, "_fir_response") or hasattr(problem, "GainScale"):
            raise ValueError(
                "group delay specifications require an FIRDesigner with fixed gain"
            )
        components, period, cascade, gain = problem._fir_response
        positions = period * np.arange(len(components))
        basis = np.exp(-1j * np.pi * np.outer(grid, positions))
        # Scale the power floor to one. The plant phase cancels from the
        # stage quotient; its known group delay adds independently.
        plant_delay = np.zeros_like(grid)
        if cascade is not None:
            basis *= np.abs(_cascade_response(cascade, grid))[:, None]
            plant_delay = _cascade_delay(cascade, grid)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            basis = basis / gain / self.min_magnitude
            row_scale = np.max(np.abs(basis), axis=1) ** 2
        if not np.all(np.isfinite(row_scale) & (row_scale > 0)):
            raise ValueError("group delay magnitude-floor scaling is not representable")
        _, moment = _fold_basis(problem, basis * positions)
        components, basis = _fold_basis(problem, basis)
        # Lift the power only when a variable multiplies it, keeping the
        # formulation quadratic even for minimax or a fitted latency.
        powers = None
        if lift_power:
            powers = pyo.Var(range(len(grid)), bounds=(1, None), initialize=1)
            problem.add_component(unique_component_name(problem, "delay_power"), powers)
        rows = []
        for i, row in enumerate(basis):
            real, imag = _complex_parts(row, components)
            mr, mi = _complex_parts(moment[i], components)
            power = real**2 + imag**2
            if powers is None:
                problem.constraints.add((1, power, None))
            else:
                problem.constraints.add(powers[i] == power)
                power = powers[i]
            numerator = mr * real + mi * imag + float(plant_delay[i]) * power
            rows.append((numerator, power))
        return rows

    def _bind(
        self,
        problem: pyo.Block,
        lower: np.ndarray,
        upper: np.ndarray,
        *,
        radii: list | None = None,
    ) -> None:
        grid = self.frequencies
        if self.reference_frequency is not None:
            grid = np.append(grid, self.reference_frequency)
        grid, indices = np.unique(grid, return_inverse=True)
        relative = self.free_offset or self.reference_frequency is not None
        rows = self._delay_rows(problem, grid, relative or radii is not None)
        offset = 0
        if relative:
            offset = pyo.Var(initialize=0)
            problem.add_component(
                unique_component_name(problem, "delay_offset"), offset
            )
        if self.reference_frequency is not None:
            numerator, power = rows[indices[-1]]
            problem.constraints.add(numerator == offset * power)
        for i, index in enumerate(indices[: len(lower)]):
            numerator, power = rows[index]
            radius = 0 if radii is None else radii[i]
            problem.constraints.add(
                (None, (offset + float(lower[i]) - radius) * power - numerator, 0)
            )
            problem.constraints.add(
                (None, numerator - (offset + float(upper[i]) + radius) * power, 0)
            )
