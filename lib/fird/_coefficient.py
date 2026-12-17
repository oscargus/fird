"""Physical coefficient norms shared by tap specifications."""

import pyomo.environ as pyo
from pyomo.core.expr.numeric_expr import NumericValue

from fird.symmetry import Symmetry


def _fir_coefficient_energy(
    problem: pyo.ConcreteModel,
    coefficients: pyo.Var,
    *,
    whole_filter: bool,
    odd_order: bool = True,
    fractional_bits: int | None = None,
    gain: float = 1,
    **kwargs: object,
) -> NumericValue:
    if hasattr(problem, "Autocorrelation"):
        # Autocorrelations use gain-normalized taps; lag zero is their energy.
        return gain**2 * problem.Autocorrelation[0]
    symmetric = getattr(problem, "_fir_symmetry", Symmetry.EVEN) is not Symmetry.NONE
    imaginary = getattr(problem, "FilterTapImag", None)
    scale = 2 ** (fractional_bits or 0)
    return pyo.quicksum(
        (2 if whole_filter and symmetric and (odd_order or i != 0) else 1)
        * (
            (value / scale) ** 2
            + (0 if imaginary is None else (imaginary[i] / scale) ** 2)
        )
        for i, value in coefficients.items()
    )


def _fir_coefficient_l1(
    problem: pyo.ConcreteModel,
    magnitudes: pyo.Var | None,
    *,
    whole_filter: bool,
    odd_order: bool,
    fractional_bits: int | None,
) -> NumericValue:
    if magnitudes is None:
        raise ValueError("L1_coefficients must be provided")
    paired = (
        whole_filter and getattr(problem, "_fir_symmetry", None) is not Symmetry.NONE
    )
    return pyo.quicksum(
        (2 if paired and (odd_order or i != 0) else 1) * value
        for i, value in magnitudes.items()
    ) / 2 ** (fractional_bits or 0)
