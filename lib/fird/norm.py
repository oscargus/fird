"""Coefficient measures for Farrow objectives and constraints."""

from enum import Enum
from typing import Literal


class Norm(Enum):
    """Coefficient norm or nonzero count over selected Farrow branches."""

    #: Sum of tap magnitudes.
    L1 = "l1"
    #: Tap energy objective or Euclidean norm constraint.
    L2 = "l2"
    #: Count of nonzero taps or components.
    NONZERO = "nonzero"
    #: Alias for the nonzero count.
    L0 = NONZERO


_Norm = Norm | Literal["l1", "l2", "nonzero"]
