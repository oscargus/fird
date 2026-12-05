from collections.abc import Sequence

import apytypes as apy
import numpy as np
import numpy.typing as npt
import pulp

from fird.constraint import Constraint
from fird.objective import Objective


class FIRDesigner:
    """
    Base class for designing FIR filters.

    Parameters
    ----------
    filter_order : int
        Order of the filter to be designed.
    objective : :class:`~objective.Objective`
        The objective function to optimize for.
    constraints : :class:`~constraint.Constraint` or sequence of :class:`~constraint.Constraint`, optional
        The constraints to consider during optimization.
    fractional_bits : int, optional
        Number of fractional bits for fixed-point coefficients.
        If not provided, continuous (floating-point) coefficients are used.
    even_symmetry : bool, default: True
        If the filter to be designed is of odd or even symmetry.
    cascade_filter : 1D array, optional
        The optional filter in cascade with the designed.
    period : int, default: 1
        The period of the designed filter in relation to the specification.
    gain : float, default: 1
        Positive coefficient gain. Frequency objectives and constraints are evaluated
        using the response divided by this gain, including when a cascade filter is
        supplied. Returned coefficients retain the gain and, for fixed-point designs,
        are optimized directly on the specified fractional-bit grid. Coefficient
        bounds, L1 limits, and bigM apply to the actual, unnormalized coefficients.
        For an interpolating Nyquist filter, set gain to the Nyquist factor.
    bigM : float, default: 100
        The big-M value to use for Linf constraints.
        An estimate of the maximum absolute coefficient value expected.
        Smaller values gives tighter constraints and faster solving times,
        but may lead to worse approximations if set too small.
    """

    __slots__ = (
        "_L1_coefficients",
        "_Linf_coefficients",
        "_bigM",
        "_cascade_filter",
        "_coefficients",
        "_even_symmetry",
        "_fractional_bits",
        "_gain",
        "_objective",
        "_odd_order",
        "_period",
        "_problem",
    )

    def __init__(
        self,
        filter_order: int,
        objective: Objective,
        constraints: Constraint | Sequence[Constraint] | None = None,
        *,
        fractional_bits: int | None = None,
        even_symmetry: bool = True,
        cascade_filter: npt.ArrayLike | None = None,
        period: int = 1,
        gain: float = 1,
        bigM: float = 100,
    ) -> None:
        if not np.isfinite(gain) or gain <= 0:
            raise ValueError("gain must be finite and positive")

        # Determine if L1 or Linf variables are needed
        need_L1 = objective._need_L1
        need_Linf = objective._need_Linf
        if constraints is not None:
            if isinstance(constraints, Constraint):
                need_L1 |= constraints._need_L1
                need_Linf |= constraints._need_Linf
            else:
                for constraint in constraints:
                    need_L1 |= constraint._need_L1
                    need_Linf |= constraint._need_Linf

        self._problem = pulp.LpProblem("fird")
        self._odd_order = bool(filter_order % 2)
        self._objective = objective
        self._fractional_bits = fractional_bits
        self._gain = gain
        self._bigM = bigM

        # Create variables
        self._coefficients = pulp.LpVariable.dict(
            "FilterTap",
            range((filter_order + 1) // 2),
            cat="Continuous" if fractional_bits is None else "Integer",
        )
        self._even_symmetry = even_symmetry
        self._cascade_filter = cascade_filter
        self._period = period
        self._L1_coefficients = (
            pulp.LpVariable.dict(
                "FilterTapAbs",
                range((filter_order + 1) // 2),
                lowBound=0,
                cat="Continuous" if fractional_bits is None else "Integer",
            )
            if need_L1
            else None
        )
        self._Linf_coefficients = (
            pulp.LpVariable.dict(
                "FilterTapNZ",
                range((filter_order + 1) // 2),
                cat="Binary",
            )
            if need_Linf
            else None
        )
        objective.add_to_problem(
            self._problem,
            self._coefficients,
            odd_order=self._odd_order,
            fractional_bits=self._fractional_bits,
            even_symmetry=even_symmetry,
            cascade_filter=cascade_filter,
            period=period,
            gain=gain,
            L1_coefficients=self._L1_coefficients,
            Linf_coefficients=self._Linf_coefficients,
        )
        if constraints is not None:
            if isinstance(constraints, Constraint):
                constraints.add_to_problem(
                    self._problem,
                    self._coefficients,
                    odd_order=self._odd_order,
                    fractional_bits=self._fractional_bits,
                    even_symmetry=even_symmetry,
                    cascade_filter=cascade_filter,
                    period=period,
                    gain=gain,
                    L1_coefficients=self._L1_coefficients,
                    Linf_coefficients=self._Linf_coefficients,
                )
            else:
                for constraint in constraints:
                    constraint.add_to_problem(
                        self._problem,
                        self._coefficients,
                        odd_order=self._odd_order,
                        fractional_bits=self._fractional_bits,
                        even_symmetry=even_symmetry,
                        cascade_filter=cascade_filter,
                        period=period,
                        gain=gain,
                        L1_coefficients=self._L1_coefficients,
                        Linf_coefficients=self._Linf_coefficients,
                    )
        if need_L1:
            for i in range((filter_order + 1) // 2):
                self._problem += (
                    self._L1_coefficients[i] >= self._coefficients[i],
                    f"L1_pos_{i}",
                )
                self._problem += (
                    self._L1_coefficients[i] >= -self._coefficients[i],
                    f"L1_neg_{i}",
                )
        if need_Linf:
            frac_scale = 2**fractional_bits if fractional_bits is not None else 1
            for i in range((filter_order + 1) // 2):
                if need_L1:
                    self._problem += (
                        self._L1_coefficients[i]
                        <= self._bigM * frac_scale * self._Linf_coefficients[i],
                        f"Linf_pos_{i}",
                    )
                else:
                    self._problem += (
                        self._coefficients[i]
                        <= self._bigM * frac_scale * self._Linf_coefficients[i],
                        f"Linf_pos_{i}",
                    )
                    self._problem += (
                        -self._coefficients[i]
                        <= self._bigM * frac_scale * self._Linf_coefficients[i],
                        f"Linf_neg_{i}",
                    )

    def solve(self, solver: pulp.LpSolver | None = None) -> None:
        """
        Optimize FIR filter using *solver*.

        Parameters
        ----------
        solver : :class:`~pulp.LpSolver`, optional
            The solver to use. To see which solvers are available:

            .. code-block:: python

                import pulp

                print(pulp.listSolvers(onlyAvailable=True))
        """
        self._problem.solve(solver=solver)

    def get_impulse_response(
        self, apytypes: bool = False
    ) -> npt.NDArray[np.float64] | apy.APyFixedArray:
        """
        Return the impulse response of the optimized FIR filter.

        The coefficients include the configured gain.

        Parameters
        ----------
        apytypes : bool, default: False
            If True, return the impulse response as an APyTypes array.
        """
        if apytypes:
            if self._fractional_bits is None:
                raise ValueError(
                    "APyTypes impulse response requires fixed-point coefficients."
                )

            int_coeffs = np.asarray(
                [pulp.value(c) for c in self._coefficients.values()], dtype=np.int64
            )
            if self._odd_order:
                int_coeffs = np.hstack((np.flip(int_coeffs), int_coeffs))
            else:
                int_coeffs = np.hstack((np.flip(int_coeffs[1:]), int_coeffs))
            # Include enough signed bits for the actual coefficients, which may
            # reach or exceed one when a coefficient gain is used.
            required_bits = max(
                (int(value) if value >= 0 else ~int(value)).bit_length() + 1
                for value in int_coeffs
            )
            apy_coeffs = apy.fx(
                int_coeffs,
                bits=max(self._fractional_bits + 1, required_bits),
                frac_bits=0,
            )
            apy_coeffs >>= self._fractional_bits
            return apy_coeffs
        frac_scale = (
            2**self._fractional_bits if self._fractional_bits is not None else 1
        )
        coeffs = np.asarray([pulp.value(c) for c in self._coefficients.values()])
        if self._odd_order:
            return np.hstack((np.flip(coeffs), coeffs)) / frac_scale
        else:
            return np.hstack((np.flip(coeffs[1:]), coeffs)) / frac_scale

    @property
    def objective_value(self) -> float:
        """
        The objective value of the optimized problem.

        Frequency objective values use the gain-normalized response.
        """
        return self._problem.objective.value()
