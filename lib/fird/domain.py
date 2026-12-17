"""Coefficient domains shared by FIR and Farrow designs."""

from enum import Enum
from typing import Literal


class CoefficientDomain(Enum):
    """Scalar domain of the filter coefficients, independent of precision."""

    #: Optimize real coefficients.
    REAL = "real"
    #: Optimize the real and imaginary components of each coefficient.
    COMPLEX = "complex"


_CoefficientDomain = CoefficientDomain | Literal["real", "complex"]


def _parse_coefficient_domain(value: _CoefficientDomain) -> CoefficientDomain:
    try:
        return CoefficientDomain(value)
    except ValueError as error:
        raise ValueError("coefficient_domain must be 'real' or 'complex'") from error
