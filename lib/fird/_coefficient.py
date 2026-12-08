"""Physical coefficient energy shared by tap specifications."""

import pyomo.environ as pyo
from pyomo.core.expr.numeric_expr import NumericValue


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
    symmetric = getattr(problem, "_fir_symmetry", "even") != "none"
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
