"""Formulations for magnitude-only FIR design."""

from enum import Enum
from typing import Literal


class MagnitudeFormulation(Enum):
    """Optimization model for magnitude-only FIR design."""

    #: Select linked taps for bounded or fixed-point designs, otherwise autocorrelation.
    AUTO = "auto"
    #: Optimize autocorrelations and recover taps by spectral factorization.
    AUTOCORRELATION = "autocorrelation"
    #: Optimize taps linked to their autocorrelations.
    TAPS = "taps"


_MagnitudeFormulation = (
    MagnitudeFormulation | Literal["auto", "autocorrelation", "taps"]
)
