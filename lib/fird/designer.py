from collections.abc import Callable, Sequence
from numbers import Integral
from os import PathLike
from typing import TYPE_CHECKING, Literal

import apytypes as apy
import numpy as np
import numpy.typing as npt
import pyomo.environ as pyo
from pyomo.opt import OptSolver, SolverResults

from fird import export
from fird._cascade import _cascade_response, _known_cascade, _require_fir_cascade
from fird._complexity import (
    _direct_costs,
    _hardware_cost_breakdown,
    _link_nonzero,
    _native_interval,
    _refresh_sparsity_bounds,
)
from fird._convexity import _is_convex
from fird._error import (
    ErrorView,
    _common_fs,
    _default_error_specs,
    _error_data,
    _ErrorData,
    _plot_error,
    _signed_taps,
)
from fird._frequency import _UNSET, _nyquist, _PlotRate
from fird._group_delay import _cascade_delay, _polynomial_delay
from fird._magnitude import _MagnitudeDesign
from fird._plot import (
    ResponseMode,
    _plot_axes,
    _plot_frequency_grid,
    _plot_nyquist,
    _plot_response,
    _plot_taps,
)
from fird._response import _factored_objective
from fird._solution import _solution_value
from fird._solver import _solve_model
from fird._solver_log import LogDestination
from fird._solver_start import _initial_taps, _seed_component
from fird._specification import _frequency_grid
from fird._spt import _spt_term_counts
from fird.constraint import (
    CICDroopQuadraticConstraint,
    Constraint,
    FlatnessConstraint,
    GroupDelayBoundsConstraint,
    LinearConstraint,
    MagnitudeBoundsConstraint,
    NyquistConstraint,
    NyquistRippleConstraint,
    PiecewiseQuadraticConstraint,
    PowerLeastSquaresConstraint,
    ResponseErrorConstraint,
    ResponseLeastSquaresConstraint,
    StepResponseConstraint,
)
from fird.domain import CoefficientDomain, _CoefficientDomain, _parse_coefficient_domain
from fird.farrow import FarrowDesigner  # noqa: F401 -- public designer API
from fird.magnitude import MagnitudeFormulation, Phase, _MagnitudeFormulation, _Phase
from fird.objective import Objective
from fird.symmetry import Symmetry, _fir_symmetry, _FIRSymmetry

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.lines import Line2D

    from fird.bound import Bound, ComplexBound


def _real_fixed_array(native: np.ndarray, fractional_bits: int) -> apy.APyFixedArray:
    integers = [round(float(value)) for value in native]
    signed_bits = max((v if v >= 0 else ~v).bit_length() + 1 for v in integers)
    return (
        apy.fx(integers, bits=max(signed_bits, fractional_bits + 1), frac_bits=0)
        >> fractional_bits
    )


def _complex_fixed_array(
    native: np.ndarray, fractional_bits: int
) -> apy.APyCFixedArray:
    real, imag = np.rint(native.real), np.rint(native.imag)
    bits = max(
        (int(v) if v >= 0 else ~int(v)).bit_length() + 1
        for component in (real, imag)
        for v in component
    )
    return (
        apy.APyCFixedArray.from_complex(
            real + 1j * imag, bits=max(fractional_bits + 1, bits), frac_bits=0
        )
        >> fractional_bits
    )


def _constraint_list(
    constraints: Constraint | Sequence[Constraint] | None,
) -> list[Constraint]:
    if constraints is None:
        return []
    result = [constraints] if isinstance(constraints, Constraint) else list(constraints)
    if any(not isinstance(c, Constraint) for c in result):
        raise TypeError("constraints must contain Constraint instances")
    return result


class FIRDesigner:
    r"""
    Base class for designing FIR filters.

    Parameters
    ----------
    filter_order : :class:`int`
        Order of the filter to be designed. With
        :class:`~fird.objective.FilterOrderObjective`, this is the upper bound.
    objective : :class:`~fird.objective.Objective`
        The objective function to optimize for.
    constraints : :class:`~fird.constraint.Constraint` or :class:`~collections.abc.Sequence` of :class:`~fird.constraint.Constraint`, optional
        Constraints with their existing scopes. Use this argument when
        ``cascade_filter`` is ``None``: there is no cascade to distinguish from
        the designed stage. See :ref:`fir-constraint-scope`.
    designed_constraints : :class:`~fird.constraint.Constraint` or :class:`~collections.abc.Sequence` of :class:`~fird.constraint.Constraint`, optional
        When ``cascade_filter`` is not ``None``, constrain the designed stage
        alone. Frequency and step constraints retain the tap period.
    total_constraints : :class:`~fird.constraint.Constraint` or :class:`~collections.abc.Sequence` of :class:`~fird.constraint.Constraint`, optional
        When ``cascade_filter`` is not ``None``, constrain the complete filter,
        including the known cascade. Exact Nyquist and
        flatness constraints act on the product taps. Coefficient budgets and
        hardware constraints belong to the designed stage.
    bounds : :class:`~fird.bound.Bound` or :class:`~fird.bound.ComplexBound`, optional
        Native bounds on independent coefficients in physical units. Finite
        endpoints also tighten sparsity links and identify mandatory nonzeros.
        Complex designs require :class:`~fird.bound.ComplexBound`, containing
        separate real and imaginary component intervals.
    fractional_bits : :class:`int`, optional
        Nonnegative number of fractional bits for fixed-point coefficients.
        For complex coefficients, the same precision applies separately to
        both real and imaginary components.
        If not provided, continuous (floating-point) coefficients are used.
    coefficient_domain : :class:`~fird.domain.CoefficientDomain` or {"real", "complex"}, default: CoefficientDomain.REAL
        Complex coefficients use two real component variables per independent
        tap, or two integer grid indices when fractional_bits is supplied.
    symmetry : :class:`~fird.symmetry.Symmetry` or {"none", "even", "odd", "conjugate"}, optional
        Tap symmetry, independent of coefficient domain. Defaults to even for
        real coefficients and none for complex coefficients. Even and odd
        symmetry apply to both components. Conjugate symmetry uses even real
        and odd imaginary components. Unsymmetric or complex
        designs support sampled complex-response and group-delay specifications,
        magnitude bounds, and supported tap-cost specifications.
        See :ref:`fir-complex-symmetry` and :ref:`ref-bruekers2009`.
    phase : :class:`~fird.magnitude.Phase` or {"unrestricted", "minimum"}, optional
        Select magnitude-only design with real or complex coefficients, explicit
        ``symmetry="none"``, fixed gain, unit period, no cascade,
        and standalone magnitude/power specifications. Minimum phase verifies
        all zeros lie inside the unit circle. The tap formulation supports
        fixed-point grids and finite native coefficient bounds.
        Omit to preserve ordinary tap optimization. See :ref:`fir-magnitude-design`.
    magnitude_formulation : :class:`~fird.magnitude.MagnitudeFormulation` or {"auto", "autocorrelation", "taps"}, default: MagnitudeFormulation.AUTO
        Auto selects linked tap/autocorrelation optimization when fractional
        bits or bounds are supplied, otherwise autocorrelation optimization
        followed by spectral factorization. The tap formulation requires finite
        bounds for every coefficient and uses SCIP by default. Autocorrelation
        recovery requires continuous coefficients without tap bounds.
        Nondefault selections require a phase mode.
    minimum_phase_radius : :class:`float`, default: 0.999999
        Maximum zero radius for minimum-phase tap optimization. Must lie
        strictly between zero and one. A Schur recursion enforces this margin
        during optimization; final taps are also checked for strict minimum
        phase. Unused by autocorrelation recovery or unrestricted phase.
    spectral_floor : :class:`float`, default: 1e-8
        Lower bound on normalized power across all frequencies in magnitude
        modes. Must be finite and nonnegative, and strictly positive for minimum
        phase. This explicit regularization excludes exact spectral zeros.
        Unused when phase is omitted.
    cascade_filter : 1D :obj:`~numpy.typing.ArrayLike`, optional
        Numerator coefficients of the known filter on the output clock.
        Without a denominator, these are its FIR taps.
    cascade_denominator : 1D :obj:`~numpy.typing.ArrayLike`, optional
        Denominator coefficients of the known filter in ascending delay order.
        Requires a numerator and a nonzero leading denominator coefficient.
        Sampled frequency specifications support IIR cascades; see
        :ref:`fir-constraint-scope`. Only the designed FIR taps are optimized.
    period : :class:`int`, default: 1
        The period of the designed filter in relation to the specification.
    gain : :class:`float`, default: 1
        Positive coefficient gain. Frequency objectives and constraints are evaluated
        using the response divided by this gain, including when a cascade filter is
        supplied. Returned coefficients retain the gain and, for fixed-point designs,
        are optimized directly on the specified fractional-bit grid. Coefficient
        bounds, :math:`\ell_1` limits, and ``bigM`` apply to the actual, unnormalized coefficients.
        For an interpolating Nyquist filter, set gain to the Nyquist factor.
    unity_gain : :class:`bool`, default: True
        Keep the supplied gain fixed. If False, optimize a shared multiplier
        in :math:`\left[\frac{2}{3},\frac{4}{3}\right]` around ``gain``. Requires nonnegative integer
        ``fractional_bits`` and a coefficient/complexity objective; response
        error objectives are currently unsupported, including in compound or
        minimax objectives. Frequency targets and tolerances are relative to
        the adapted gain. Coefficient bounds, L1 limits, and hardware counts
        still use actual coefficients. Read :attr:`gain` after solving to
        obtain the adapted gain; returned coefficients retain it.
    digit_correlations : :class:`bool`, default: True
        Fix constant CSD sign indicators and link equal or complementary
        indicators within each coefficient component. False skips these
        inferences without changing the feasible designs.
    bigM : :class:`float`, default: 100
        Fallback magnitude limit for sparsity links on unbounded coefficient
        sides. Finite coefficient endpoints replace this value on their side.
        Smaller values tighten the formulation, but may exclude feasible
        coefficients when no explicit bound is supplied.
        Sharing models also use this physical magnitude limit for missing
        native bounds when no explicit coefficient set supplies them, and
        emit :class:`~fird.sharing.SharingBoundsWarning` by default.
    """

    __slots__ = (
        "_L1_coefficients",
        "_Linf_coefficients",
        "_bigM",
        "_cascade_filter",
        "_coefficient_domain",
        "_coefficients",
        "_designed_error_specs",
        "_designed_fs",
        "_error_specs",
        "_fractional_bits",
        "_gain",
        "_imag_coefficients",
        "_magnitude",
        "_objective",
        "_odd_order",
        "_period",
        "_problem",
        "_response_fs",
        "_symmetry",
    )

    def __init__(
        self,
        filter_order: int,
        objective: Objective,
        constraints: Constraint | Sequence[Constraint] | None = None,
        *,
        designed_constraints: Constraint | Sequence[Constraint] | None = None,
        total_constraints: Constraint | Sequence[Constraint] | None = None,
        bounds: "Bound | ComplexBound | None" = None,
        fractional_bits: int | None = None,
        coefficient_domain: _CoefficientDomain = CoefficientDomain.REAL,
        symmetry: _FIRSymmetry | None = None,
        phase: _Phase | None = None,
        magnitude_formulation: _MagnitudeFormulation = MagnitudeFormulation.AUTO,
        minimum_phase_radius: float = 0.999999,
        spectral_floor: float = 1e-8,
        cascade_filter: npt.ArrayLike | None = None,
        cascade_denominator: npt.ArrayLike | None = None,
        period: int = 1,
        gain: float = 1,
        unity_gain: bool = True,
        digit_correlations: bool = True,
        bigM: float = 100,
    ) -> None:
        self._magnitude = None
        cascade = _known_cascade(cascade_filter, cascade_denominator)
        ordinary = _constraint_list(constraints)
        designed = _constraint_list(designed_constraints)
        total = _constraint_list(total_constraints)
        for constraint in total:
            if not isinstance(
                constraint,
                (
                    LinearConstraint,
                    PiecewiseQuadraticConstraint,
                    CICDroopQuadraticConstraint,
                    ResponseErrorConstraint,
                    ResponseLeastSquaresConstraint,
                    StepResponseConstraint,
                    NyquistRippleConstraint,
                    NyquistConstraint,
                    FlatnessConstraint,
                    GroupDelayBoundsConstraint,
                    MagnitudeBoundsConstraint,
                    PowerLeastSquaresConstraint,
                ),
            ):
                raise TypeError(
                    f"{type(constraint).__name__} is not supported in total_constraints"
                )
        self._response_fs = _common_fs([objective, *ordinary, *total])
        self._designed_fs = _common_fs(designed) if designed else self._response_fs
        constraints = ordinary + designed + total
        self._designed_error_specs = _default_error_specs([], designed)
        try:
            formulation = MagnitudeFormulation(magnitude_formulation)
        except ValueError as error:
            raise ValueError(
                "magnitude_formulation must be auto, autocorrelation, or taps"
            ) from error
        if (
            isinstance(minimum_phase_radius, bool)
            or not np.isfinite(minimum_phase_radius)
            or not 0 < minimum_phase_radius < 1
        ):
            raise ValueError(
                "minimum_phase_radius must be finite and strictly between zero and one"
            )
        if phase is None and formulation is not MagnitudeFormulation.AUTO:
            raise ValueError("magnitude_formulation requires a magnitude phase mode")
        if phase is not None:
            try:
                phase = Phase(phase)
            except ValueError as error:
                raise ValueError(
                    "phase must be None, 'unrestricted', or 'minimum'"
                ) from error
        if fractional_bits is not None:
            if (
                isinstance(fractional_bits, bool)
                or not isinstance(fractional_bits, Integral)
                or fractional_bits < 0
            ):
                raise ValueError(
                    "unity_gain=False requires nonnegative integer fractional_bits"
                    if unity_gain is False
                    else "fractional_bits must be a nonnegative integer or None"
                )
            fractional_bits = int(fractional_bits)
        coefficient_domain = _parse_coefficient_domain(coefficient_domain)
        self._coefficient_domain = coefficient_domain
        if symmetry is not None:
            symmetry = _fir_symmetry(symmetry)
        if phase is not None:
            if (
                isinstance(filter_order, bool)
                or not isinstance(filter_order, Integral)
                or filter_order < 0
            ):
                raise ValueError("filter_order must be a nonnegative integer")
            if (
                symmetry is not Symmetry.NONE
                or unity_gain is not True
                or isinstance(period, bool)
                or not isinstance(period, Integral)
                or period != 1
                or cascade_filter is not None
            ):
                raise ValueError(
                    'magnitude modes require real or complex coefficients, symmetry="none", '
                    "fixed gain, period=1, and no cascade"
                )
            needs_taps = fractional_bits is not None or bounds is not None
            if formulation is MagnitudeFormulation.AUTO:
                formulation = (
                    MagnitudeFormulation.TAPS
                    if needs_taps
                    else MagnitudeFormulation.AUTOCORRELATION
                )
            elif formulation is MagnitudeFormulation.AUTOCORRELATION and needs_taps:
                raise ValueError(
                    "autocorrelation formulation requires continuous coefficients without tap bounds"
                )
            if isinstance(gain, bool) or not np.isfinite(gain) or gain <= 0:
                raise ValueError("gain must be finite and positive")
            if (
                isinstance(spectral_floor, bool)
                or not np.isfinite(spectral_floor)
                or spectral_floor < 0
                or (phase is Phase.MINIMUM and spectral_floor == 0)
            ):
                raise ValueError(
                    "spectral_floor must be finite and nonnegative, and positive for minimum phase"
                )
            self._magnitude = _MagnitudeDesign(
                filter_order,
                objective,
                constraints,
                phase,
                spectral_floor,
                fractional_bits=fractional_bits,
                gain=gain,
                bounds=bounds,
                formulation=formulation,
                minimum_phase_radius=minimum_phase_radius,
                complex_taps=coefficient_domain is CoefficientDomain.COMPLEX,
            )
            self._problem = self._magnitude.model
            self._symmetry = Symmetry.NONE
            self._gain = gain
            self._period = period
            self._cascade_filter = None
            self._objective = objective
            self._error_specs = _default_error_specs([objective], ordinary + total)
            self._fractional_bits = fractional_bits
            return
        if isinstance(period, bool) or not isinstance(period, Integral) or period < 1:
            raise ValueError("period must be a positive integer")
        if symmetry is None:
            symmetry = (
                Symmetry.NONE
                if coefficient_domain is CoefficientDomain.COMPLEX
                else Symmetry.EVEN
            )
        self._symmetry = symmetry
        if not isinstance(objective, Objective):
            raise TypeError("objective must be an Objective")
        if coefficient_domain is CoefficientDomain.COMPLEX or symmetry is Symmetry.NONE:
            if (
                isinstance(filter_order, bool)
                or not isinstance(filter_order, Integral)
                or filter_order < 0
            ):
                raise ValueError("filter_order must be a nonnegative integer")
            if not unity_gain:
                raise ValueError(
                    "complex or unsymmetric response design requires fixed gain"
                )
            if not all(s._supports_complex_response for s in [objective, *constraints]):
                raise ValueError(
                    "complex or unsymmetric design requires response objectives and constraints, L1/L2 or nonzero tap specifications, or SPT specifications"
                )
        if not np.isfinite(gain) or gain <= 0:
            raise ValueError("gain must be finite and positive")
        if not isinstance(unity_gain, bool):
            raise TypeError("unity_gain must be a bool")
        if not unity_gain:
            if fractional_bits is None:
                raise ValueError(
                    "unity_gain=False requires nonnegative integer fractional_bits"
                )
            if not objective._supports_adaptive_gain:
                raise ValueError(
                    "unity_gain=False currently supports only coefficient/complexity "
                    "objectives, not response error minimization"
                )

        # Determine if L1 or Linf variables are needed
        need_L1 = objective._need_L1 or any(c._need_L1 for c in constraints)
        need_Linf = objective._need_Linf or any(c._need_Linf for c in constraints)

        self._problem = pyo.ConcreteModel(name="fird")
        self._problem._digit_correlations = digit_correlations
        self._problem.constraints = pyo.ConstraintList()
        self._problem._sharing_big_m = bigM
        if not unity_gain:
            self._problem.GainScale = pyo.Var(bounds=(2 / 3, 4 / 3), initialize=1)
        self._odd_order = bool(filter_order % 2)
        self._objective = objective
        self._error_specs = _default_error_specs([objective], ordinary + total)
        self._fractional_bits = fractional_bits
        self._gain = gain
        self._bigM = bigM

        # Create variables
        coefficient_count = (
            filter_order + 1 if symmetry is Symmetry.NONE else filter_order // 2 + 1
        )
        self._problem.FilterTap = pyo.Var(
            range(coefficient_count),
            domain=pyo.Reals if fractional_bits is None else pyo.Integers,
        )
        self._coefficients = self._problem.FilterTap
        self._imag_coefficients = None
        if coefficient_domain is CoefficientDomain.COMPLEX:
            self._problem.FilterTapImag = pyo.Var(
                range(coefficient_count),
                domain=pyo.Reals if fractional_bits is None else pyo.Integers,
            )
            self._imag_coefficients = self._problem.FilterTapImag
        if symmetry is Symmetry.ODD and not self._odd_order:
            self._coefficients[0].fix(0)
            if self._imag_coefficients is not None:
                self._imag_coefficients[0].fix(0)
        if (
            symmetry is Symmetry.CONJUGATE
            and not self._odd_order
            and self._imag_coefficients is not None
        ):
            self._imag_coefficients[0].fix(0)
        if bounds is not None:
            from fird.bound import ComplexBound  # noqa: PLC0415 -- bound imports the designer

            if coefficient_domain is CoefficientDomain.COMPLEX:
                if not isinstance(bounds, ComplexBound):
                    raise ValueError(
                        "complex design requires ComplexBound component bounds"
                    )
                bounds.apply_to(
                    self._coefficients, self._imag_coefficients, fractional_bits
                )
            else:
                if isinstance(bounds, ComplexBound):
                    raise ValueError("ComplexBound requires complex coefficients")
                bounds.apply_to(self._coefficients, fractional_bits)
        self._cascade_filter = cascade
        self._period = period
        components = [
            (c, 0 if self._imag_coefficients is None else self._imag_coefficients[i])
            for i, c in self._coefficients.items()
        ]
        if symmetry is not Symmetry.NONE:
            left = list(reversed(components if self._odd_order else components[1:]))
            if symmetry is Symmetry.ODD:
                left = [(-real, -imag) for real, imag in left]
            elif symmetry is Symmetry.CONJUGATE:
                left = [(real, -imag) for real, imag in left]
            components = left + components
        scale = 1 if fractional_bits is None else 2**fractional_bits
        self._problem._fir_symmetry = symmetry
        self._problem._fir_response = (
            [(real / scale, imag / scale) for real, imag in components],
            period,
            cascade,
            gain,
        )
        if symmetry in (Symmetry.EVEN, Symmetry.ODD):
            indices = np.arange(coefficient_count)
            left = np.flip(indices if self._odd_order else indices[1:])
            signs = np.r_[
                np.full(len(left), 1 if symmetry is Symmetry.EVEN else -1),
                np.ones(coefficient_count),
            ]
            if symmetry is Symmetry.ODD and not self._odd_order:
                signs[filter_order // 2] = 0
            self._problem._fir_response_reduction = (
                [
                    (
                        c / scale,
                        0
                        if self._imag_coefficients is None
                        else self._imag_coefficients[i] / scale,
                    )
                    for i, c in self._coefficients.items()
                ],
                np.r_[left, indices],
                signs,
            )
        self._L1_coefficients = None
        if need_L1:
            self._problem.FilterTapAbs = pyo.Var(
                range(coefficient_count),
                domain=(
                    pyo.NonNegativeReals
                    if fractional_bits is None or self._imag_coefficients is not None
                    else pyo.NonNegativeIntegers
                ),
            )
            self._L1_coefficients = self._problem.FilterTapAbs
        self._Linf_coefficients = None
        if need_Linf and self._imag_coefficients is None:
            self._create_nonzero_indicators()
        settings = {
            "odd_order": self._odd_order,
            "fractional_bits": fractional_bits,
            # For real taps conjugate reflection is ordinary even symmetry.
            "symmetry": Symmetry.EVEN
            if coefficient_domain is CoefficientDomain.REAL
            and symmetry is Symmetry.CONJUGATE
            else symmetry,
            "cascade_filter": cascade,
            "period": period,
            "gain": gain,
            "L1_coefficients": self._L1_coefficients,
            "Linf_coefficients": self._Linf_coefficients,
        }
        self._problem.objective = pyo.Objective(
            expr=objective.expression(self._problem, self._coefficients, **settings)
        )
        for constraint in ordinary:
            constraint.add_to_problem(self._problem, self._coefficients, **settings)
        if designed:
            # Sampled complex-response and step specifications read the model
            # context; signed-amplitude specifications use the keyword context.
            response = self._problem._fir_response
            self._problem._fir_response = (response[0], period, None, gain)
            stage_settings = settings | {"cascade_filter": None}
            for constraint in designed:
                constraint.add_to_problem(
                    self._problem,
                    self._coefficients,
                    **stage_settings,
                )
            self._problem._fir_response = response
        product_specs = []
        for constraint in total:
            if isinstance(constraint, (FlatnessConstraint, NyquistConstraint)):
                product_specs.append(constraint)
            else:
                constraint.add_to_problem(self._problem, self._coefficients, **settings)
        if product_specs:
            self._add_product_constraints(product_specs)
        if need_L1:
            for i, real in self._coefficients.items():
                if self._imag_coefficients is not None:
                    self._problem.constraints.add(
                        real**2 + self._imag_coefficients[i] ** 2
                        <= self._L1_coefficients[i] ** 2
                    )
                    continue
                self._problem.constraints.add(
                    self._L1_coefficients[i] >= self._coefficients[i]
                )
                self._problem.constraints.add(
                    self._L1_coefficients[i] >= -self._coefficients[i]
                )
        if self._Linf_coefficients is not None:
            self._link_nonzero_indicators()

    def _create_nonzero_indicators(self) -> None:
        self._problem.FilterTapNZ = pyo.Var(
            self._coefficients.index_set(), domain=pyo.Binary
        )
        self._Linf_coefficients = self._problem.FilterTapNZ
        if self._symmetry is Symmetry.ODD and not self._odd_order:
            self._Linf_coefficients[0].fix(0)

    def _link_nonzero_indicators(self) -> None:
        scale = 2 ** (self._fractional_bits or 0)
        for i, coefficient in self._coefficients.items():
            _link_nonzero(
                self._problem.constraints,
                coefficient,
                self._Linf_coefficients[i],
                _native_interval(coefficient),
                self._bigM * scale,
            )

    def _add_product_constraints(
        self, constraints: Sequence[FlatnessConstraint | NyquistConstraint]
    ) -> None:
        """
        Bind centered tap specifications to the physical, output-clock FIR.

        Parameters
        ----------
        constraints : :class:`~collections.abc.Sequence`
            Exact Nyquist or flatness specifications in the total scope.
        """
        components, period, cascade, gain = self._problem._fir_response
        _require_fir_cascade(cascade, "Total tap constraints")
        kernel = np.asarray([1.0] if cascade is None else cascade)
        if (
            kernel.ndim != 1
            or not kernel.size
            or kernel.dtype.kind not in "biuf"
            or not np.all(np.isfinite(kernel))
        ):
            raise ValueError(
                "Total tap constraints require a finite real cascade vector"
            )
        kernel = kernel.astype(float, copy=False)
        even = self._symmetry is not Symmetry.ODD
        if not np.array_equal(kernel, kernel[::-1]):
            if not np.array_equal(kernel, -kernel[::-1]):
                raise ValueError("Total tap constraints require a linear-phase cascade")
            even = not even

        order = period * (len(components) - 1) + len(kernel) - 1
        # Only form the right half, in the center-out order expected by the
        # constraints. These expressions add no decision variables.
        first = (order + 1) // 2
        right = {}
        for i, (tap, _) in enumerate(components):
            start = i * period - first
            for j in range(max(0, -start), len(kernel)):
                if kernel[j]:
                    index = start + j
                    right[index] = right.get(index, 0) + float(kernel[j]) * tap
        # Structural zeros need no equations. In particular a constant 0 == 0
        # row is not a valid expression for all supported solver interfaces.
        if 0 not in right and any(
            isinstance(c, NyquistConstraint) for c in constraints
        ):
            raise ValueError("Total Nyquist center is structurally zero")
        self._problem.ProductTap = pyo.Expression(sorted(right), initialize=right)
        for constraint in constraints:
            constraint.add_to_problem(
                self._problem,
                self._problem.ProductTap,
                odd_order=bool(order % 2),
                symmetry=Symmetry.EVEN if even else Symmetry.ODD,
                gain=gain,
            )

    def is_convex(self) -> bool:
        """
        Return whether the current optimization is recognized as convex.

        Returns
        -------
        :class:`bool`
            True for continuous models with a convex quadratic or affine
            objective, affine equalities, and appropriately curved quadratic
            inequalities. Fixed variables are substituted. Unfixed discrete
            variables, unsupported nonlinear expressions, and magnitude minimax
            bisection return False. Without linked taps, magnitude minimax is
            quasiconvex and each fixed-error feasibility model is convex.
            Power least squares is convex in free autocorrelations; linked
            tap formulations are generally nonconvex. Checks include active
            user-added model components.

        Notes
        -----
        This is conservative recognition, not a proof that every False result
        is nonconvex. Semidefiniteness uses floating-point eigenvalue tolerances.
        The method does not solve the model or test feasibility.
        """
        if self._magnitude is not None and self._magnitude.minimax:
            return False
        return _is_convex(self._problem)

    def solve(
        self,
        solver: str | OptSolver | None = None,
        *,
        assert_optimal: bool = False,
        solver_options: dict[str, object] | None = None,
        max_time: float | None = None,
        initial_coefficients: npt.ArrayLike | None = None,
        objective_scale: float = 1,
        constraint_scale: float = 1,
        log: LogDestination = False,
        verbose: bool = False,
    ) -> SolverResults:
        """
        Optimize FIR filter using *solver*.

        Parameters
        ----------
        solver : :class:`str` or :class:`~pyomo.opt.base.solvers.OptSolver`, optional
            A Pyomo solver name or a configured solver instance. If omitted,
            use SCIP's Python interface for mixed-integer quadratic problems
            (MIQP) or nonlinear constraints, and HiGHS otherwise. Quadratic
            minimax components introduce quadratic constraints even with
            continuous coefficients. Both solvers are installed with fird.
            Explicit solver choices are preserved.
            For example, to configure a solver:

            .. code-block:: python

                designer.solve("highs", solver_options={"time_limit": 60})

        assert_optimal : :class:`bool`, default: False
            Raise :class:`RuntimeError` if Pyomo does not report optimal
            termination. The solver result is still returned on success.

            .. versionadded:: 0.2

        solver_options : :class:`dict`, optional
            Solver-native options for this call only. The log argument controls
            native logging settings.
        max_time : :class:`float`, optional
            Positive time limit in seconds per solver invocation. Overrides the
            corresponding native solver option when supplied.
        initial_coefficients : :obj:`~numpy.typing.ArrayLike`, optional
            Full causal taps in physical units, as returned by
            :meth:`get_impulse_response`. Mirrored pairs are averaged according
            to the design symmetry. Fixed-point components are rounded to the
            nearest grid value (ties to even), respecting fixed taps and bounds.
            SPT digit variables are initialized from these rounded coefficients
            when present. HiGHS and SCIP receive a partial start without an error
            or objective value. Solvers may complete, repair, or ignore the hint; it does not
            constrain the optimized coefficients.
        objective_scale : :class:`float`, default: 1
            Finite positive multiplier on the complete objective during this solve.
            Reported objective values retain their original units. Raw solver
            results, including objective bounds, use the scaled objective units.
        constraint_scale : :class:`float`, default: 1
            Finite positive multiplier on every active constraint body and its
            endpoints during this solve. Includes auxiliary and user constraints;
            variable bounds and domains are unchanged. Both scales are temporary
            and the original expressions are restored even if the solver fails.
            See :ref:`solver-scaling` for numerical tolerance considerations.

        log : :class:`bool`, :class:`~io.TextIOBase`, or :class:`~logging.Logger`, default: False
            False suppresses solver progress; True streams it to stdout.
            A writable text stream receives the output, or a logger receives
            progress lines at INFO level. Overrides native logging settings
            for this call and restores supplied solver settings afterward.
            Python warnings are controlled separately.

        verbose : :class:`bool`, default: False
            Include local DEBUG details such as individual variable fixings.
            Requires an enabled log destination; logger filters still apply.

        Returns
        -------
        :class:`~pyomo.opt.results.results_.SolverResults`
            Pyomo solver results, including the termination condition.
        """
        if self._magnitude is not None:
            return self._magnitude.solve(
                solver,
                objective_scale,
                constraint_scale,
                log,
                verbose,
                assert_optimal=assert_optimal,
                solver_options=solver_options,
                max_time=max_time,
                initial_coefficients=initial_coefficients,
            )
        _refresh_sparsity_bounds(self._problem)
        with _factored_objective(
            self._problem, self._objective._supports_complex_response
        ):
            start_ids = (
                None
                if initial_coefficients is None
                else self._seed_taps(initial_coefficients)
            )
            return _solve_model(
                self._problem,
                solver,
                label="FIR",
                start_ids=start_ids,
                assert_optimal=assert_optimal,
                solver_options=solver_options,
                max_time=max_time,
                log=log,
                verbose=verbose,
                objective_scale=objective_scale,
                constraint_scale=constraint_scale,
            )

    def _seed_taps(self, initial_coefficients: npt.ArrayLike) -> set[int]:
        taps = _initial_taps(
            initial_coefficients,
            len(self._problem._fir_response[0]),
            complex_taps=self._imag_coefficients is not None,
        )
        if self._symmetry is not Symmetry.NONE:
            mirror = taps[::-1]
            if self._symmetry is Symmetry.CONJUGATE:
                mirror = mirror.conj()
            elif self._symmetry is Symmetry.ODD:
                mirror = -mirror
            taps = (0.5 * taps + 0.5 * mirror)[len(taps) // 2 :]
        _seed_component(self._coefficients, taps.real, self._fractional_bits)
        start_ids = {id(v) for v in self._coefficients.values()}
        if self._imag_coefficients is not None:
            _seed_component(self._imag_coefficients, taps.imag, self._fractional_bits)
            start_ids.update(id(v) for v in self._imag_coefficients.values())
        return start_ids

    def get_impulse_response(
        self, apytypes: bool = False
    ) -> (
        npt.NDArray[np.float64]
        | npt.NDArray[np.complex128]
        | apy.APyFixedArray
        | apy.APyCFixedArray
    ):
        """
        Return the impulse response of the optimized FIR filter.

        The coefficients include the configured gain.

        Parameters
        ----------
        apytypes : :class:`bool`, default: False
            If True, return the impulse response as an APyTypes fixed-point
            array, using APyCFixedArray for complex coefficients. Both
            components share a format wide enough to prevent overflow.
        """
        if self._magnitude is not None:
            if self._magnitude.taps is None:
                raise ValueError(
                    "solve the magnitude design successfully before reading coefficients"
                )
            taps = self._magnitude.taps.copy()
            if not apytypes:
                return taps
            if self._fractional_bits is None:
                raise ValueError(
                    "APyTypes impulse response requires fixed-point coefficients."
                )
            if self._coefficient_domain is CoefficientDomain.COMPLEX:
                return _complex_fixed_array(
                    taps * 2**self._fractional_bits, self._fractional_bits
                )
            return _real_fixed_array(
                taps * 2**self._fractional_bits, self._fractional_bits
            )
        if apytypes and self._fractional_bits is None:
            raise ValueError(
                "APyTypes impulse response requires fixed-point coefficients."
            )
        coeffs = np.asarray([_solution_value(c) for c in self._coefficients.values()])
        if self._imag_coefficients is not None:
            coeffs = coeffs + 1j * np.asarray(
                [_solution_value(c) for c in self._imag_coefficients.values()]
            )
        if self._symmetry is Symmetry.NONE:
            impulse_response = coeffs
        else:
            left = np.flip(coeffs if self._odd_order else coeffs[1:])
            if self._symmetry is Symmetry.ODD:
                left = -left
            elif self._symmetry is Symmetry.CONJUGATE:
                left = np.conj(left)
            impulse_response = np.hstack((left, coeffs))
        if apytypes:
            if self._coefficient_domain is CoefficientDomain.COMPLEX:
                return _complex_fixed_array(impulse_response, self._fractional_bits)
            return _real_fixed_array(impulse_response, self._fractional_bits)
        frac_scale = (
            2**self._fractional_bits if self._fractional_bits is not None else 1
        )
        return impulse_response / frac_scale

    def _export_taps(self, *, integer: bool) -> np.ndarray | apy.APyFixedArray:
        if self._coefficient_domain is CoefficientDomain.COMPLEX:
            raise ValueError(
                "Export requires real taps; export each component separately"
            )
        if integer and self._fractional_bits is None:
            raise ValueError("Integer export requires fixed-point coefficients")
        taps = self.get_impulse_response(apytypes=integer)
        assert isinstance(taps, (np.ndarray, apy.APyFixedArray))
        return taps

    def write_coe(
        self, filename: str | PathLike[str], *, integer: bool = False
    ) -> None:
        """
        Write the designed real FIR taps to an AMD FIR Compiler COE file.

        Export the full causal sequence from :meth:`get_impulse_response`,
        including gain but not period expansion or a known cascade. For complex
        designs, use :func:`~fird.export.write_coe` on each component separately.
        See `AMD PG149, Filter Coefficient Data
        <https://docs.amd.com/r/en-US/pg149-fir-compiler/Filter-Coefficient-Data>`__.

        Parameters
        ----------
        filename : :class:`str` or :class:`os.PathLike`
            Output path, including the .coe extension. Replaces an existing file.
        integer : :class:`bool`, default: False
            Write signed decimal grid indices instead of physical tap values.
            Requires a fixed-point design with specified fractional bits.
        """
        export.write_coe(filename, self._export_taps(integer=integer))

    def write_txt(
        self,
        filename: str | PathLike[str],
        *,
        integer: bool = False,
        layout: Literal["rows", "column", "corefir_pf"] = "rows",
    ) -> None:
        """
        Write the full real FIR tap sequence to a text file.

        Use ``"rows"`` for `Altera FIR II, Loading Coefficients from a File
        <https://docs.altera.com/r/docs/683208/24.1/fir-ii-ip-user-guide/loading-coefficients-from-a-file>`__.
        Use ``"column"`` for `Lattice DA-FIR (IPUG58, p. 10)
        <https://www.latticesemi.com/-/media/LatticeSemi/Documents/UserManuals/1D/DAFIRFilterIPCoreUsersGuide.ashx?document_id=21198#page=10>`__
        or `Gowin Advanced FIR (IPUG543, section 3.2)
        <https://www.gowinsemi.com/upload/database_doc/605/document/60700307ee366.pdf#page=12>`__.
        For ``"corefir_pf"``, see `Microchip CoreFIR_PF v3.0, section 5
        <https://www.microchip.com/content/dam/mchp/documents/FPGA/ProductDocuments/UserGuides/ip_cores/directcores/corefir_pf_ug.pdf#page=42>`__.
        The writer does not infer symmetry or check device-specific tap counts.

        Parameters
        ----------
        filename : :class:`str` or :class:`os.PathLike`
            Output file to create or replace.
        integer : :class:`bool`, default: False
            Write signed grid indices instead of physical tap values. Requires
            a fixed-point design. Set to True for ``"corefir_pf"``.
        layout : {"rows", "column", "corefir_pf"}, default: "rows"
            Write one space-separated bank per line, one tap per line for a
            single bank, or labelled integer banks for Microchip CoreFIR_PF.
        """
        export.write_txt(filename, self._export_taps(integer=integer), layout=layout)

    def write_mif(
        self,
        filename: str | PathLike[str],
        *,
        width: int | None = None,
        radix: Literal[2, 10, 16] = 16,
    ) -> None:
        """
        Write real fixed-point taps to a Quartus memory initialization file.

        See `Altera AN 179, Memory Initialization File (p. 55)
        <https://cdrdv2-public.intel.com/653624/an179.pdf#page=55>`__.

        Parameters
        ----------
        filename : :class:`str` or :class:`os.PathLike`
            Output file to create or replace.
        width : :class:`int`, optional
            Signed word width in bits. Defaults to the fixed-point array width
            returned by :meth:`get_impulse_response`. Overflow is rejected.
        radix : {2, 10, 16}, default: 16
            Two's-complement binary, signed decimal, or two's-complement hexadecimal.
        """
        export.write_mif(
            filename, self._export_taps(integer=True), width=width, radix=radix
        )

    def write_mem(
        self,
        filename: str | PathLike[str],
        *,
        width: int | None = None,
        radix: Literal[2, 16] = 16,
    ) -> None:
        """
        Write real fixed-point taps to a Verilog memory image.

        See `AMD UG901, Loading Memory Contents With File I/O Tasks
        <https://docs.amd.com/r/en-US/ug901-vivado-synthesis/Loading-Memory-Contents-With-File-I/O-Tasks>`__.

        Parameters
        ----------
        filename : :class:`str` or :class:`os.PathLike`
            Output file to create or replace.
        width : :class:`int`, optional
            Signed word width in bits. Defaults to the fixed-point array width
            returned by :meth:`get_impulse_response`. Overflow is rejected.
        radix : {2, 16}, default: 16
            Binary for ``$readmemb`` or hexadecimal for ``$readmemh``.
        """
        export.write_mem(
            filename, self._export_taps(integer=True), width=width, radix=radix
        )

    @property
    def spt_term_counts(self) -> dict:
        """
        Return solved digit counts for modeled coefficients, sorted by key.

        Keys are independent tap indices, paired with the component for complex taps.
        Only modeled entries are included; no digit model gives an empty dictionary.
        """
        return _spt_term_counts(self.problem)

    @property
    def hardware_cost_breakdown(self) -> dict[str, int]:
        """
        Return unweighted counts from the solved hardware model.

        Without an adder model, count direct-form multipliers (one per nonzero
        independent tap), structural adders, and registers. An adder model
        reports multiplier_adders instead. Modeled register counts can have slack.
        """
        costs = _hardware_cost_breakdown(self.problem, self._period)
        if "structural_adders" not in costs:
            if self._coefficient_domain is CoefficientDomain.COMPLEX:
                raise ValueError("Hardware costs are not defined for complex taps")
            taps = self.get_impulse_response()
            return _direct_costs(
                costs, [(taps, self._symmetry is not Symmetry.NONE)], self._period
            )
        return costs

    def _response_error_data(
        self,
        *,
        frequencies: npt.ArrayLike | None,
        target: npt.ArrayLike | Callable | None,
        spec: object,
        nyquist: float,
        weighted: bool,
        scope: Literal["designed", "total"],
    ) -> _ErrorData:
        if scope not in ("designed", "total"):
            raise ValueError("scope must be 'designed' or 'total'")
        taps = self.get_impulse_response()
        return _error_data(
            self._designed_error_specs if scope == "designed" else self._error_specs,
            spec,
            frequencies,
            target,
            nyquist=nyquist,
            weighted=weighted,
            response=lambda f: self.frequency_response(f, scope=scope),
            signed=lambda f: _signed_taps(
                f,
                taps,
                period=self._period,
                even=self._symmetry is not Symmetry.ODD,
                gain=self.gain,
                cascade=self._cascade_filter if scope == "total" else None,
            ),
            physical_order=(len(taps) - 1) * self._period,
        )

    def response_error(
        self,
        frequencies: npt.ArrayLike | None = None,
        target: npt.ArrayLike | Callable | None = None,
        *,
        spec: Objective | Constraint | None = None,
        weighted: bool = False,
        scope: Literal["designed", "total"] = "total",
        fs: float | None = None,
    ) -> np.ndarray:
        """
        Return the gain-normalized designed response minus the target in its native units.

        Parameters
        ----------
        frequencies : :obj:`~numpy.typing.ArrayLike`, optional
            Frequencies in Hz or, by default, normalized to Nyquist.
            Defaults to the design samples
            or a grid within each specified band.
        target : :obj:`~numpy.typing.ArrayLike` or :class:`~collections.abc.Callable`, optional
            Override target values on the evaluation grid. A callable receives frequencies
            in the same units as that grid. By default use
            the selected specification; sampled targets are not interpolated.
        spec : :class:`~fird.objective.Objective` or :class:`~fird.constraint.Constraint`, optional
            Override the response objective or resolve ambiguity. If no objective
            defines a target, use the target-bearing constraints.
        weighted : :class:`bool`, optional
            Multiply the residual by the specification weight, without squaring or summing.
        scope : {"designed", "total"}, optional
            Compare the designed stage alone or the complete filter (default).
            The designed scope uses the targets from ``designed_constraints``.
        fs : :class:`float`, optional
            Local sample rate for frequencies in Hz. Omit for local Nyquist units.

        Returns
        -------
        :class:`~numpy.ndarray`
            Residuals in frequency order.
        """
        data = self._response_error_data(
            frequencies=frequencies,
            target=target,
            spec=spec,
            nyquist=_nyquist(fs),
            weighted=weighted,
            scope=scope,
        )
        return data.residual

    def plot_response_error(
        self,
        ax: "Axes | None" = None,
        frequencies: npt.ArrayLike | None = None,
        target: npt.ArrayLike | Callable | None = None,
        *,
        fs: _PlotRate = _UNSET,
        spec: Objective | Constraint | None = None,
        weighted: bool = False,
        scope: Literal["designed", "total"] = "total",
        view: ErrorView = "absolute",
        **kwargs: object,
    ) -> list["Line2D"]:
        """
        Plot the response residual without connecting disjoint specification bands.

        Parameters
        ----------
        ax : :class:`~matplotlib.axes.Axes`, optional
            Destination axes. Defaults to the current axes.
        frequencies : :obj:`~numpy.typing.ArrayLike`, optional
            Frequencies in the units selected by ``fs``.
            Defaults to the design samples
            or a grid within each specified band.
        target : :obj:`~numpy.typing.ArrayLike` or :class:`~collections.abc.Callable`, optional
            Override target values on the evaluation grid. A callable receives frequencies
            in the same units as that grid. By default use
            the selected specification; sampled targets are not interpolated.
        fs : :class:`float`, optional
            Sample rate for the axis and supplied grid. Defaults to the common rate
            of the selected response specifications, or normalized if not unique.
            Explicit None always selects normalized frequencies.
        spec : :class:`~fird.objective.Objective` or :class:`~fird.constraint.Constraint`, optional
            Override the response objective or resolve ambiguity. If no objective
            defines a target, use the target-bearing constraints.
        weighted : :class:`bool`, optional
            Multiply the residual by the specification weight, without squaring or summing.
        scope : {"designed", "total"}, optional
            Compare the designed stage alone or the complete filter (default).
        view : {"absolute", "real", "imag"}
            Plot absolute error or a signed component of the residual.
        **kwargs : :class:`object`
            Style arguments passed to :meth:`~matplotlib.axes.Axes.plot`.

        Returns
        -------
        :class:`list` of :class:`~matplotlib.lines.Line2D`
            Plotted error curves.
        """
        ax = _plot_axes(ax)
        scale = _plot_nyquist(
            ax,
            fs,
            _common_fs([spec])
            if spec is not None
            else (self._designed_fs if scope == "designed" else self._response_fs),
        )
        data = self._response_error_data(
            frequencies=frequencies,
            target=target,
            spec=spec,
            nyquist=scale,
            weighted=weighted,
            scope=scope,
        )
        return _plot_error(ax, data, view, False, scale, **kwargs)

    def plot_frequency_response(
        self,
        ax: "Axes | None" = None,
        frequencies: npt.ArrayLike | None = None,
        *,
        fs: _PlotRate = _UNSET,
        scope: Literal["designed", "total"] = "total",
        mode: ResponseMode = "magnitude",
        reference_delay: float | None = None,
        **plot_kwargs: object,
    ) -> list["Line2D"]:
        """
        Plot the solved frequency response on the supplied grid.

        Parameters
        ----------
        ax : :class:`~matplotlib.axes.Axes`, optional
            Destination axes. Defaults to the current axes.
        frequencies : :obj:`~numpy.typing.ArrayLike`, optional
            Defaults to 1025 points up to Nyquist, starting at negative Nyquist
            for complex taps or DC for real taps. Grid in the frequency units selected by ``fs``. For phase, pass one
            contiguous band per call to unwrap each band independently.
        fs : :class:`float`, optional
            Sample rate for the axis and supplied grid. Defaults to the common rate
            of the selected response specifications, or normalized if not unique.
            Explicit None always selects normalized frequencies.
        scope : {"designed", "total"}, optional
            Exclude the known cascade or include it (default).
        mode : {"magnitude", "db", "power", "phase", "signed"}
            Magnitude, magnitude in decibels, squared magnitude, unwrapped
            phase in radians, or signed amplitude after removing linear phase.
        reference_delay : :class:`float`, optional
            Linear-phase delay in samples. Required for signed amplitude,
            which is defined only when the compensated response is real.
        **plot_kwargs : :class:`object`
            Style arguments passed to :meth:`~matplotlib.axes.Axes.plot`.

        Returns
        -------
        :class:`list` of :class:`~matplotlib.lines.Line2D`
            Plotted response curves.
        """
        ax = _plot_axes(ax)
        scale = _plot_nyquist(
            ax,
            fs,
            (self._designed_fs if scope == "designed" else self._response_fs),
        )
        frequencies = _plot_frequency_grid(
            frequencies,
            scale,
            two_sided=self._coefficient_domain is CoefficientDomain.COMPLEX,
        )
        response = self.frequency_response(frequencies, scope=scope)
        return _plot_response(
            ax, frequencies, response, mode, reference_delay, scale, **plot_kwargs
        )

    def plot_impulse_response(
        self,
        ax: "Axes | None" = None,
        *,
        x_offset: float | None = None,
        x_shift: float = 0.0,
        label: str | None = None,
        **stem_kwargs: object,
    ) -> None:
        """
        Plot the designed taps at their sample positions, before any known cascade.

        Simultaneous traces are offset horizontally to keep their stems visible.

        Parameters
        ----------
        ax : :class:`~matplotlib.axes.Axes`, optional
            Destination axes. Defaults to the current axes.
        x_offset : :class:`float`, optional
            Horizontal spacing in samples between adjacent traces. By default,
            traces are centered in a narrow group around each tap.
        x_shift : :class:`float`, default: 0.0
            Shift all stems horizontally in samples. Negative values shift left.
        label : :class:`str`, optional
            Legend label or prefix for multiple traces.
        **stem_kwargs
            Style arguments for :meth:`~matplotlib.axes.Axes.stem`, such as
            ``linefmt``, ``markerfmt``, and ``basefmt``.
        """
        ax = _plot_axes(ax)
        taps = np.asarray(self.get_impulse_response())
        _plot_taps(
            ax,
            [(np.arange(len(taps)) * self._period, taps, label)],
            x_offset=x_offset,
            x_shift=x_shift,
            **stem_kwargs,
        )

    def group_delay(
        self,
        frequencies: npt.ArrayLike,
        *,
        scope: Literal["designed", "total"] = "total",
        fs: float | None = None,
    ) -> np.ndarray:
        """
        Evaluate the group delay in output samples without unwrapping phase.

        Parameters
        ----------
        frequencies : 1D :obj:`~numpy.typing.ArrayLike`
            Nonempty grid in Hz or, by default, normalized to Nyquist. A numerical response zero
            or a plant pole on the evaluation grid makes delay undefined.
        scope : {"designed", "total"}, optional
            Evaluate the FIR alone or include the known cascade (default).
        fs : :class:`float`, optional
            Local sample rate for frequencies in Hz. Omit for local Nyquist units.

        Returns
        -------
        :class:`~numpy.ndarray`
            Group delay in the supplied frequency order.
        """
        grid = _frequency_grid(frequencies, fs)
        if not grid.size:
            raise ValueError("frequencies must be nonempty")
        if scope not in ("designed", "total"):
            raise ValueError("scope must be 'designed' or 'total'")
        delay = _polynomial_delay(self.get_impulse_response(), grid, self._period)
        if scope == "total" and self._cascade_filter is not None:
            delay += _cascade_delay(self._cascade_filter, grid)
        return delay

    def frequency_response(
        self,
        frequencies: npt.ArrayLike,
        *,
        scope: Literal["designed", "total"] = "total",
        fs: float | None = None,
    ) -> np.ndarray:
        r"""
        Return the gain-normalized complex response on the output clock.

        Parameters
        ----------
        frequencies : 1D :obj:`~numpy.typing.ArrayLike`
            Nonempty finite frequencies in the units of ``fs``; normalized range :math:`\left[-1,1\right]`.
        scope : {"designed", "total"}, optional
            Exclude the known cascade or include it (default).
        fs : :class:`float`, optional
            Local sample rate for frequencies in Hz. Omit for local Nyquist units.
        """
        frequencies = _frequency_grid(frequencies, fs)
        if not frequencies.size:
            raise ValueError("frequencies must be nonempty")
        if scope not in ("designed", "total"):
            raise ValueError("scope must be 'designed' or 'total'")
        response = np.polynomial.polynomial.polyval(
            np.exp(-1j * np.pi * frequencies * self._period),
            self.get_impulse_response(),
        )
        if scope == "total" and self._cascade_filter is not None:
            response *= _cascade_response(self._cascade_filter, frequencies)
        return response / self.gain

    @property
    def problem(self) -> pyo.ConcreteModel:
        """
        Pyomo model, available for additional application-specific constraints.

        Magnitude modes expose normalized ``Autocorrelation`` variables.
        The tap formulation also exposes ``Coefficients`` in physical units
        or integer grid indices; use ``coefficient_components`` for physical taps.
        """
        return self._problem

    def coefficient_components(self, tap: int) -> tuple:
        """
        Return real and imaginary expressions for an actual impulse-response tap.

        Parameters
        ----------
        tap : :class:`int`
            Zero-based tap index before zero insertion through period. Unlike
            internal independent variables, these expressions use causal order
            and include symmetry expansion and fixed-point scaling.
        """
        if self._magnitude is not None:
            if self._magnitude.formulation is MagnitudeFormulation.TAPS:
                if (
                    isinstance(tap, bool)
                    or not isinstance(tap, Integral)
                    or not 0 <= tap < len(self._problem.Coefficients)
                ):
                    raise IndexError("tap index out of range")
                scale = 1 if self._fractional_bits is None else 2**self._fractional_bits
                imag = (
                    self._problem.CoefficientsImag[tap] / scale
                    if self._coefficient_domain is CoefficientDomain.COMPLEX
                    else 0
                )
                return self._problem.Coefficients[tap] / scale, imag
            raise ValueError(
                "tap constraints are unavailable in autocorrelation magnitude modes"
            )
        components = self._problem._fir_response[0]
        if (
            isinstance(tap, bool)
            or not isinstance(tap, Integral)
            or not 0 <= tap < len(components)
        ):
            raise IndexError("tap index out of range")
        return components[tap]

    @property
    def coefficient_domain(self) -> CoefficientDomain:
        """Resolved :class:`~fird.domain.CoefficientDomain` of the designed taps."""
        return self._coefficient_domain

    @property
    def symmetry(self) -> Symmetry:
        """Resolved tap symmetry of the designed filter."""
        return self._symmetry

    @property
    def phase(self) -> Phase | None:
        """Selected :class:`~fird.magnitude.Phase`, or :obj:`None` outside magnitude-only design."""
        return self._magnitude.phase if self._magnitude is not None else None

    @property
    def magnitude_formulation(self) -> MagnitudeFormulation | None:
        """Resolved :class:`~fird.magnitude.MagnitudeFormulation`, or :obj:`None` outside magnitude-only design."""
        return self._magnitude.formulation if self._magnitude is not None else None

    @property
    def gain(self) -> float:
        """Coefficient gain, including the optimized multiplier when enabled."""
        return self._gain * _solution_value(getattr(self._problem, "GainScale", 1))

    @property
    def objective_value(self) -> float:
        """
        The objective value of the optimized problem.

        Frequency objective values use the gain-normalized response.
        """
        if self._magnitude is not None:
            if self._magnitude.value is None:
                raise ValueError(
                    "solve the magnitude design successfully before reading its objective"
                )
            return self._magnitude.value
        return self._objective._reported_value(_solution_value(self._problem.objective))
