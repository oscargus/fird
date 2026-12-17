"""Joint FIR design with shared coefficient banks and tap maps."""

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite
from numbers import Real
from types import MappingProxyType, SimpleNamespace
from typing import TYPE_CHECKING, Literal
from warnings import warn

import numpy as np
import numpy.typing as npt
import pyomo.environ as pyo
from pyomo.contrib.fbbt.fbbt import compute_bounds_on_expr, fbbt
from pyomo.opt import OptSolver, SolverResults

from fird._complexity import _native_interval, _refresh_sparsity_bounds
from fird._convexity import _is_convex
from fird._error import (
    ErrorView,
    _common_fs,
    _default_error_specs,
    _error_data,
    _ErrorData,
    _plot_error,
    _signed_taps,
    _spec_leaves,
)
from fird._frequency import _UNSET, _nyquist, _PlotRate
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
from fird._solver import _checked_result
from fird._solver_log import (
    LogDestination,
    _model_progress,
    _solver_logging,
    _solver_name,
)
from fird._solver_scaling import _solver_scaling
from fird._solver_select import _default_solver
from fird._solver_start import _initialize_epigraphs, _start_solver
from fird.bound import Bound, ComplexBound, _CoefficientBoundSolver
from fird.constraint import (
    Constraint,
    L1CoefficientsConstraint,
    L2CoefficientsConstraint,
    LinearConstraint,
    MaxNonzeroCoefficientsConstraint,
    NyquistConstraint,
    NyquistRippleConstraint,
    PiecewiseQuadraticConstraint,
    SharingConstraint,
    SPTTermConstraint,
    _ObjectiveUpperBound,
)
from fird.designer import FIRDesigner, _constraint_list
from fird.domain import CoefficientDomain, _CoefficientDomain, _parse_coefficient_domain
from fird.expression import FIRDelay, FIRExpression, _FixedFIR, _nodes, _Operation
from fird.objective import (
    CompoundObjective,
    L1CoefficientsObjective,
    L2CoefficientsObjective,
    LinearObjective,
    MaxNonzeroCoefficientsObjective,
    MinimaxObjective,
    Objective,
    PiecewiseQuadraticObjective,
    SharingObjective,
    SPTTermObjective,
)
from fird.symmetry import (
    Symmetry,
    _amplitude_symmetry,
    _fir_symmetry,
    _FIRSymmetry,
    _LinearSymmetry,
)
from fird.util import CoefficientValueStatistics, _integer, coefficient_value_statistics

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.lines import Line2D


class UnusedCoefficientWarning(UserWarning):
    """Bank coefficients absent from every joint filter view were fixed to zero."""


@dataclass(frozen=True)
class _Tap:
    # Each term selects one bank component. Independent weights let a map
    # conjugate a tap without changing its real part or duplicating the bank.
    terms: tuple[tuple["FIRCoefficients", int, bool, float | Fraction], ...] = ()

    def __add__(self, other: object) -> "_Tap":
        if isinstance(other, Real) and other == 0:
            return self
        if not isinstance(other, _Tap):
            return NotImplemented
        weights = {}
        for bank, index, imag, weight in (*self.terms, *other.terms):
            key = bank, index, imag
            weights[key] = weights.get(key, 0) + weight
        if any(not isfinite(weight) for weight in weights.values()):
            raise ValueError("tap weights must be finite")
        return _Tap(
            tuple(
                (b, i, imag, w)
                for (b, i, imag), w in sorted(
                    weights.items(), key=lambda item: (id(item[0][0]), *item[0][1:])
                )
                if w
            )
        )

    def __radd__(self, other: object) -> "_Tap":
        return self + other

    def __neg__(self) -> "_Tap":
        return _Tap(tuple((b, i, imag, -w) for b, i, imag, w in self.terms))

    def __sub__(self, other: object) -> "_Tap":
        if isinstance(other, _Tap):
            return self + -other
        if isinstance(other, Real) and other == 0:
            return self
        return NotImplemented

    def __rsub__(self, other: object) -> "_Tap":
        return -self + other

    def __mul__(self, weight: float) -> "_Tap":
        if not isinstance(weight, Real) or not isfinite(weight):
            raise ValueError("tap weights must be finite real numbers")
        factor = weight if isinstance(weight, (int, Fraction)) else float(weight)
        result = _Tap(
            tuple(
                (b, i, imag, w * factor) for b, i, imag, w in self.terms if w * weight
            )
        )
        if any(not isfinite(w) for _, _, _, w in result.terms):
            raise ValueError("tap weights must be finite")
        return result

    def __rmul__(self, weight: float) -> "_Tap":
        return self * weight

    def _conjugate(self) -> "_Tap":
        return _Tap(
            tuple((bank, i, imag, -w if imag else w) for bank, i, imag, w in self.terms)
        )


class _Frozen:
    def __setattr__(self, name: str, value: object) -> None:
        if getattr(self, "_configured", False):
            raise AttributeError(
                "coefficient banks, tap maps and FIR views are immutable"
            )
        object.__setattr__(self, name, value)


class FIRTapMap(_Frozen, Sequence):
    """
    Fixed linear mapping from coefficient banks to full impulse-response taps.

    Parameters
    ----------
    taps : :class:`~collections.abc.Sequence`
        Tap references, linear combinations of references, or zero. Obtain
        references by indexing an :class:`~fird.joint.FIRCoefficients` bank in full tap order.

    Notes
    -----
    Slices return maps. Addition, subtraction and finite real scaling of tap
    references form linear combinations; multiplication of references is excluded.
    """

    def __init__(self, taps: Sequence) -> None:
        converted = []
        for tap in taps:
            if isinstance(tap, _Tap):
                converted.append(tap)
            elif tap is None or (isinstance(tap, Real) and tap == 0):
                converted.append(_Tap())
            else:
                raise TypeError("taps must be coefficient references or zero")
        if not converted:
            raise ValueError("a tap map must be nonempty")
        self._taps = tuple(converted)
        self._configured = True

    def __len__(self) -> int:
        """Return the number of full impulse-response taps."""
        return len(self._taps)

    def __getitem__(self, index: int | slice) -> "_Tap | FIRTapMap":
        """
        Return a tap reference or a sliced tap map.

        Parameters
        ----------
        index : :class:`int` or :class:`slice`
            Tap position or slice in causal order.
        """
        return (
            FIRTapMap(self._taps[index])
            if isinstance(index, slice)
            else self._taps[index]
        )

    def decimate(self, factor: int, offset: int = 0) -> "FIRTapMap":
        r"""
        Retain every factor-th tap and compact the result.

        Parameters
        ----------
        factor : :class:`int`
            Positive coefficient decimation factor.
        offset : :class:`int`, default: 0
            First retained tap; must be in :math:`\left[0,\mathrm{factor}\right)`.

        Returns
        -------
        :class:`~fird.joint.FIRTapMap`
            The full tap sequence ``taps[offset::factor]``.
        """
        factor = _integer(factor, "factor", 1)
        offset = _integer(offset, "offset")
        if offset >= factor:
            raise ValueError("offset must be smaller than factor")
        return self[offset::factor]

    def mask_every(self, factor: int, offset: int = 0) -> "FIRTapMap":
        r"""
        Retain every factor-th tap and zero the others without compacting.

        Parameters
        ----------
        factor : :class:`int`
            Positive spacing of retained taps.
        offset : :class:`int`, default: 0
            Residue class of retained indices; must be in :math:`\left[0,\mathrm{factor}\right)`.

        Returns
        -------
        :class:`~fird.joint.FIRTapMap`
            A map with the original length and tap positions.
        """
        factor = _integer(factor, "factor", 1)
        offset = _integer(offset, "offset")
        if offset >= factor:
            raise ValueError("offset must be smaller than factor")
        return FIRTapMap(
            [tap if i % factor == offset else 0 for i, tap in enumerate(self)]
        )

    def scaled(self, scale: float) -> "FIRTapMap":
        """
        Multiply all tap references by a fixed scale.

        Parameters
        ----------
        scale : :class:`float`
            Finite real multiplier applied to actual coefficients.

        Returns
        -------
        :class:`~fird.joint.FIRTapMap`
            A scaled map referencing the same banks.
        """
        return FIRTapMap([tap * scale for tap in self])


class FIRCoefficients(FIRTapMap):
    """
    Independent FIR coefficient bank with a shareable prototype tap map.

    Parameters
    ----------
    filter_order : :class:`int`
        Nonnegative prototype order. Indexing uses full left-to-right tap order.
    fractional_bits : :class:`int`, optional
        Nonnegative fractional precision; None selects continuous variables.
    bounds : :class:`~fird.bound.Bound` or :class:`~fird.bound.ComplexBound`, optional
        Physical bounds in independent coefficient order: causal order without
        symmetry, or center out for symmetric and antisymmetric banks.
    coefficient_domain : :class:`~fird.domain.CoefficientDomain` or {"real", "complex"}, default: CoefficientDomain.REAL
        Optimize real taps or both components of complex taps.
    symmetry : :class:`~fird.symmetry.Symmetry` or {"none", "even", "odd", "conjugate"}, optional
        Defaults to even for real banks and none for complex banks. Even and
        odd symmetry apply to both components. Conjugate symmetry negates
        only the mirrored imaginary component and requires a complex bank.

    Notes
    -----
    Bank identity determines sharing. Reusing the same object shares variables;
    separate banks remain independent even if their settings are identical.
    """

    def __init__(
        self,
        filter_order: int,
        *,
        fractional_bits: int | None = None,
        bounds: Bound | ComplexBound | None = None,
        coefficient_domain: _CoefficientDomain = CoefficientDomain.REAL,
        symmetry: _FIRSymmetry | None = None,
    ) -> None:
        self.filter_order = _integer(filter_order, "filter_order")
        self.fractional_bits = (
            None
            if fractional_bits is None
            else _integer(fractional_bits, "fractional_bits")
        )
        coefficient_domain = _parse_coefficient_domain(coefficient_domain)
        self.coefficient_domain = coefficient_domain
        bound_type = (
            ComplexBound if coefficient_domain is CoefficientDomain.COMPLEX else Bound
        )
        if bounds is not None and not isinstance(bounds, bound_type):
            raise TypeError(f"bounds must be a {bound_type.__name__}")
        if symmetry is None:
            symmetry = (
                Symmetry.NONE
                if coefficient_domain is CoefficientDomain.COMPLEX
                else Symmetry.EVEN
            )
        else:
            symmetry = _fir_symmetry(symmetry)
        if (
            symmetry is Symmetry.CONJUGATE
            and coefficient_domain is CoefficientDomain.REAL
        ):
            raise ValueError("invalid joint bank symmetry for this coefficient domain")
        self.symmetry = symmetry
        self.bounds = bounds
        size = filter_order + 1 if symmetry is Symmetry.NONE else filter_order // 2 + 1
        right = []
        for i in range(size):
            terms = [(self, i, False, 1.0)]
            real_center = (
                symmetry is Symmetry.CONJUGATE and filter_order % 2 == 0 and i == 0
            )
            if coefficient_domain is CoefficientDomain.COMPLEX and not real_center:
                terms.append((self, i, True, 1.0))
            right.append(_Tap(tuple(terms)))
        if symmetry is Symmetry.NONE:
            super().__init__(right)
            return
        if symmetry is Symmetry.ODD and filter_order % 2 == 0:
            right[0] = _Tap()
        left = list(reversed(right if filter_order % 2 else right[1:]))
        if symmetry is Symmetry.ODD:
            left = [-tap for tap in left]
        elif symmetry is Symmetry.CONJUGATE:
            left = [tap._conjugate() for tap in left]
        super().__init__([*left, *right])

    def objective(self, objective: Objective) -> Objective:
        """
        Bind a coefficient cost to this bank.

        Parameters
        ----------
        objective : :class:`~fird.objective.Objective`
            L1, squared L2, nonzero, SPT, or sharing cost, or a compound of those costs.
            L1 and squared L2 include symmetry copies of the bank's taps by
            default; set ``whole_filter=False`` on the objective to omit the copies.
            Nonzero and SPT costs count each independent coefficient once.
            Sharing counts multiplier adders for the bank, not structural FIR additions.

        Returns
        -------
        :class:`~fird.objective.Objective`
            A joint objective supporting weighted sums and minimax composition.
        """
        _check_bank_objective(objective)
        return _BoundObjective(self, objective)

    def constraint(self, constraint: Constraint) -> Constraint:
        """
        Bind a coefficient budget to this bank.

        Parameters
        ----------
        constraint : :class:`~fird.constraint.Constraint`
            L1 and L2 limits include symmetry copies of the bank's taps by default;
            set ``whole_filter=False`` on the constraint to omit the copies.
            The L2 limit is a norm radius, not squared energy. Nonzero and SPT
            budgets count each independent coefficient once. Sharing bounds
            multiplier adders for the bank, not structural FIR additions.

        Returns
        -------
        :class:`~fird.constraint.Constraint`
            A constraint on the shared bank.
        """
        if isinstance(constraint, _ObjectiveUpperBound):
            return _ObjectiveUpperBound(
                self.objective(constraint.objective), constraint.bound
            )
        if not isinstance(
            constraint,
            (
                L1CoefficientsConstraint,
                L2CoefficientsConstraint,
                MaxNonzeroCoefficientsConstraint,
                SPTTermConstraint,
                SharingConstraint,
            ),
        ):
            raise TypeError(
                "bank constraints must bound L1, L2, nonzero, SPT, or sharing costs"
            )
        return _BoundConstraint(self, constraint)


def _real_array(values: npt.ArrayLike, name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.dtype.kind == "O" and any(np.iscomplexobj(v) for v in array.flat):
        array = array.astype(complex)
    if np.iscomplexobj(array):
        if np.any(array.imag != 0):
            raise ValueError(f"{name} must be real")
        array = array.real
    return np.asarray(array, dtype=float)


class FIRView(_Frozen, FIRExpression):
    """
    Named-response specification target backed by shared coefficient references.

    Parameters
    ----------
    coefficients : :class:`~fird.joint.FIRTapMap` or :class:`~collections.abc.Sequence`
        Full tap map, including symmetry copies.
    allow_asymmetric : :class:`bool`, default: False
        Accept a real tap map without structural symmetry. Such a view uses
        full-response specifications, not signed linear-phase amplitude.
    required_symmetry : :class:`~fird.symmetry.Symmetry` or {"even", "odd"}, optional
        Enforce the specified reflection with linear tap equalities when
        it does not follow from the map. Enables signed-amplitude
        specifications without assuming the independent bank taps are symmetric.
    name : :class:`str`, optional
        Diagram label. A plain name replaces the numeric subscript; a name
        such as ``G_1`` supplies both the symbol and its subscript. A single
        uppercase letter, such as ``P``, is a symbol without a subscript.
    gain : :class:`float`, default: 1
        Fixed positive gain used to normalize specifications. Returned taps
        retain their actual gain. Does not rescale shared coefficient storage.
    bounds : :class:`~fird.bound.Bound` or :class:`~fird.bound.ComplexBound`, optional
        Additional physical bounds on this view's independent coefficients.
    period : :class:`int`, default: 1
        Positive spacing of the tap positions in response specifications.
    cascade_filter : :obj:`~numpy.typing.ArrayLike`, optional
        Known cascade, with the same restrictions as :class:`~fird.designer.FIRDesigner`.
    """

    def __init__(
        self,
        coefficients: FIRTapMap | Sequence,
        *,
        allow_asymmetric: bool = False,
        required_symmetry: _LinearSymmetry | None = None,
        name: str | None = None,
        gain: float = 1,
        bounds: Bound | ComplexBound | None = None,
        period: int = 1,
        cascade_filter: npt.ArrayLike | None = None,
    ) -> None:
        self.name = name
        self.coefficients = (
            coefficients
            if isinstance(coefficients, FIRTapMap)
            else FIRTapMap(coefficients)
        )
        if not isfinite(gain) or gain <= 0:
            raise ValueError("gain must be finite and positive")
        self.gain = float(gain)
        self.period = _integer(period, "period", 1)
        complex_taps = (
            any(
                bank.coefficient_domain is CoefficientDomain.COMPLEX
                for tap in self.coefficients
                for bank, _, _, _ in tap.terms
            )
            or getattr(self.coefficients, "coefficient_domain", None)
            is CoefficientDomain.COMPLEX
        )
        self.coefficient_domain = (
            CoefficientDomain.COMPLEX if complex_taps else CoefficientDomain.REAL
        )
        bound_type = ComplexBound if complex_taps else Bound
        if bounds is not None and not isinstance(bounds, bound_type):
            raise TypeError(f"bounds must be a {bound_type.__name__}")
        self.bounds = bounds
        self.cascade_filter = (
            None
            if cascade_filter is None
            else np.array(cascade_filter, dtype=complex, copy=True)
            if complex_taps
            else _real_array(cascade_filter, "cascade_filter").copy()
        )
        if self.cascade_filter is not None:
            if (
                self.cascade_filter.ndim != 1
                or not self.cascade_filter.size
                or not np.all(np.isfinite(self.cascade_filter))
            ):
                raise ValueError("cascade_filter must be a finite nonempty 1D array")
            self.cascade_filter.setflags(write=False)
        taps = self.coefficients._taps
        self.symmetry = (
            Symmetry.EVEN
            if taps == tuple(reversed(taps))
            else (
                Symmetry.ODD
                if taps == tuple(-tap for tap in reversed(taps))
                else Symmetry.NONE
            )
        )
        if (
            self.symmetry is Symmetry.NONE
            and complex_taps
            and taps == tuple(tap._conjugate() for tap in reversed(taps))
        ):
            self.symmetry = Symmetry.CONJUGATE
        if required_symmetry is not None:
            required_symmetry = _amplitude_symmetry(required_symmetry)
        self._link_reflections = (
            required_symmetry is not None and required_symmetry != self.symmetry
        )
        if required_symmetry is not None:
            self.symmetry = required_symmetry
        if self.symmetry is Symmetry.NONE and not (complex_taps or allow_asymmetric):
            raise ValueError(
                "FIRView requires a structurally symmetric or antisymmetric tap map"
            )
        self._configured = True

    @property
    def normalization_gain(self) -> float:
        """Positive gain used to normalize this view's response."""
        return self.gain

    def _layout(self) -> tuple[int, int, Symmetry, float]:
        if self.coefficient_domain is CoefficientDomain.COMPLEX:
            raise ValueError("linear-phase interconnections require real FIR views")
        if self.symmetry is Symmetry.NONE:
            raise ValueError(
                "linear-phase interconnections require symmetric FIR views"
            )
        length = (len(self.coefficients) - 1) * self.period + 1
        symmetry = self.symmetry
        if self.cascade_filter is not None:
            taps = self.cascade_filter
            if np.array_equal(taps, taps[::-1]):
                cascade_symmetry = Symmetry.EVEN
            elif np.array_equal(taps, -taps[::-1]):
                cascade_symmetry = Symmetry.ODD
            else:
                raise ValueError("composed views require a linear-phase known cascade")
            length += len(taps) - 1
            symmetry = Symmetry.EVEN if symmetry is cascade_symmetry else Symmetry.ODD
        return length, 0, symmetry, self.gain

    @classmethod
    def from_taps(cls, taps: Sequence, **kwargs: object) -> "FIRView":
        """
        Construct a view from explicit references, combinations, and zeros.

        Parameters
        ----------
        taps : :class:`~collections.abc.Sequence`
            Full left-to-right tap map, including symmetry-related entries.
        **kwargs : :class:`dict`
            Additional :class:`~fird.joint.FIRView` settings.

        Returns
        -------
        :class:`~fird.joint.FIRView`
            A view that can partially share several banks.
        """
        return cls(FIRTapMap(taps), **kwargs)

    def objective(self, objective: Objective) -> Objective:
        """
        Bind an existing FIR objective to this view.

        Parameters
        ----------
        objective : :class:`~fird.objective.Objective`
            Response or per-view coefficient/hardware objective.

        Returns
        -------
        :class:`~fird.objective.Objective`
            A joint objective, composable through weights, sums and minimax.
        """
        if not isinstance(objective, Objective):
            raise TypeError("objective must be an Objective")
        return _BoundObjective(self, objective)

    def constraint(self, constraint: Constraint) -> Constraint:
        """
        Bind an existing FIR constraint to this view.

        Parameters
        ----------
        constraint : :class:`~fird.constraint.Constraint`
            Response or per-view coefficient/hardware constraint.

        Returns
        -------
        :class:`~fird.constraint.Constraint`
            A constraint sharing this view's underlying coefficient variables.
        """
        if not isinstance(constraint, Constraint):
            raise TypeError("constraint must be a Constraint")
        return _BoundConstraint(self, constraint)


def _objective_leaves(objective: Objective) -> Iterator[Objective]:
    if isinstance(objective, CompoundObjective):
        for child, _ in objective._terms:
            yield from _objective_leaves(child)
    elif isinstance(objective, MinimaxObjective):
        for child in objective._objectives:
            yield from _objective_leaves(child)
    else:
        yield objective


def _check_bank_objective(objective: Objective) -> None:
    allowed = (
        L1CoefficientsObjective,
        L2CoefficientsObjective,
        MaxNonzeroCoefficientsObjective,
        SPTTermObjective,
        SharingObjective,
    )
    if any(not isinstance(leaf, allowed) for leaf in _objective_leaves(objective)):
        raise TypeError(
            "bank objectives must be L1, L2, nonzero, SPT, or sharing costs"
        )


class _SetupObjective(Objective):
    def __init__(self, specs: Sequence = ()) -> None:
        self._need_L1 = any(spec._need_L1 for spec in specs)
        self._supports_complex_response = all(
            spec._supports_complex_response for spec in specs
        )

    def expression(
        self, problem: pyo.ConcreteModel, coefficients: pyo.Var, **kwargs: object
    ) -> int:
        return 0


class _BoundObjective(Objective):
    def __init__(
        self, target: FIRExpression | FIRCoefficients, spec: Objective
    ) -> None:
        self.target, self.spec = target, spec

    def expression(
        self, problem: pyo.ConcreteModel, coefficients: pyo.Var, **kwargs: object
    ) -> object:
        return _cost(self.target, self.spec, problem._joint_contexts[self.target])

    def to_constraint(self, bound: float) -> Constraint:
        return self.target.constraint(self.spec.to_constraint(bound))


class _BoundConstraint(Constraint):
    def __init__(
        self, target: FIRExpression | FIRCoefficients, spec: Constraint
    ) -> None:
        self.target, self.spec = target, spec

    def add_to_problem(
        self, problem: pyo.ConcreteModel, coefficients: pyo.Var, **kwargs: object
    ) -> None:
        local = problem._joint_contexts[self.target]
        if isinstance(self.target, FIRCoefficients) and isinstance(
            self.spec, SharingConstraint
        ):
            expression = _cost(self.target, self.spec.to_objective(), local)
            local._problem.constraints.add(expression <= self.spec.bound)
        else:
            self.spec.add_to_problem(
                local._problem, local._coefficients, **_settings(local)
            )

    def to_objective(self) -> Objective:
        return self.target.objective(self.spec.to_objective())


def _component_variables(local: FIRDesigner) -> tuple[pyo.Var, ...]:
    if local._imag_coefficients is None:
        return (local._coefficients,)
    return local._coefficients, local._imag_coefficients


def _apply_bounds(local: FIRDesigner, bounds: Bound | ComplexBound) -> None:
    if isinstance(bounds, ComplexBound):
        bounds.apply_to(
            local._coefficients, local._imag_coefficients, local._fractional_bits
        )
    else:
        bounds.apply_to(local._coefficients, local._fractional_bits)


def _settings(local: FIRDesigner) -> dict:
    return {
        "odd_order": local._odd_order,
        "symmetry": local._symmetry,
        "fractional_bits": local._fractional_bits,
        "gain": local._gain,
        "period": local._period,
        "cascade_filter": local._cascade_filter,
        "L1_coefficients": local._L1_coefficients,
        "Linf_coefficients": local._Linf_coefficients,
    }


def _cost(
    target: FIRExpression | FIRCoefficients, spec: Objective, local: FIRDesigner
) -> object:
    if isinstance(target, FIRCoefficients):
        if isinstance(spec, CompoundObjective):
            return pyo.quicksum(
                weight * _cost(target, child, local) for child, weight in spec._terms
            )
        if isinstance(spec, MinimaxObjective):
            # Bind leaves separately so sharing retains bank-only accounting.
            return MinimaxObjective(
                [_LocalCost(target, child, local) for child in spec._objectives]
            ).expression(local._problem, local._coefficients)
    result = spec.expression(local._problem, local._coefficients, **_settings(local))
    if isinstance(target, FIRCoefficients) and isinstance(spec, SharingObjective):
        return result.parent_block().multiplier_adders
    return result


class _LocalCost(Objective):
    def __init__(
        self, target: FIRCoefficients, spec: Objective, local: FIRDesigner
    ) -> None:
        self.target, self.spec, self.local = target, spec, local

    def expression(
        self, problem: pyo.ConcreteModel, coefficients: pyo.Var, **kwargs: object
    ) -> object:
        return _cost(self.target, self.spec, self.local)


def _precision(taps: FIRTapMap) -> int | None:
    bits = 0
    for tap in taps:
        for bank, _, _, weight in tap.terms:
            if bank.fractional_bits is None:
                return None
            numerator, denominator = abs(weight).as_integer_ratio()
            if denominator & (denominator - 1):
                # The underlying bank is still quantized, but this rational
                # combination cannot be represented on a binary tap grid.
                return None
            trailing = (numerator & -numerator).bit_length() - 1
            bits = max(
                bits, bank.fractional_bits + denominator.bit_length() - 1 - trailing
            )
    return bits


def _center_pad(taps: list, length: int) -> list:
    padding = (length - len(taps)) // 2
    return [0] * padding + taps + [0] * padding


def _convolve(a: list, b: list) -> list:
    return [
        pyo.quicksum(
            a[i] * b[k - i] for i in range(max(0, k - len(b) + 1), min(len(a), k + 1))
        )
        for k in range(len(a) + len(b) - 1)
    ]


def _compile_operation(
    node: FIRExpression, read: Callable[[FIRExpression], list]
) -> list:
    if isinstance(node, (_FixedFIR, FIRDelay)):
        return list(node.taps) if isinstance(node, _FixedFIR) else [node.gain]

    a = read(node.inputs[0])
    if node.kind == "cascade":
        return _convolve(a, read(node.inputs[1]))
    if node.kind in ("add", "subtract"):
        b = read(node.inputs[1])
        size = max(len(a), len(b))
        a = _center_pad(a, size)
        b = _center_pad(b, size)
        sign = 1 if node.kind == "add" else -1
        return [x + sign * y for x, y in zip(a, b, strict=True)]
    if node.kind == "upsample":
        factor = int(node.argument)
        return [
            a[i // factor] if i % factor == 0 else 0
            for i in range((len(a) - 1) * factor + 1)
        ]
    if node.kind == "scale":
        return [node.argument * tap for tap in a]
    return a


def _stage_taps(stage: FIRExpression, designer: "JointFIRDesigner | None") -> list:
    """
    Compile causal physical taps, resolving leaves in their owning model.

    Parameters
    ----------
    stage : :class:`~fird.expression.FIRExpression`
        Stage to compile at its local sample rate.
    designer : :class:`JointFIRDesigner` or None
        Owner of any tunable view leaves.
    """
    cores = {}
    for node in _nodes((stage,)):
        if isinstance(node, FIRView):
            if designer is None or node not in designer.problem._joint_contexts:
                raise ValueError(
                    "A tunable FIRView must belong to the supplied designer."
                )
            cores[node] = designer._core_taps(node)
        else:
            cores[node] = _compile_operation(node, cores.__getitem__)
    _, offset, _, _ = stage._layout()
    return [0] * offset + cores[stage]


def _check_expression_spec(spec: Objective | Constraint) -> None:
    if isinstance(spec, _ObjectiveUpperBound):
        spec = spec.objective
    leaves = _objective_leaves(spec) if isinstance(spec, Objective) else (spec,)
    allowed = (
        LinearObjective,
        L2CoefficientsObjective,
        PiecewiseQuadraticObjective,
        LinearConstraint,
        NyquistConstraint,
        NyquistRippleConstraint,
        L2CoefficientsConstraint,
        PiecewiseQuadraticConstraint,
    )
    if any(not isinstance(leaf, allowed) for leaf in leaves):
        raise TypeError(
            "interconnections accept response specifications; "
            "bind coefficient and hardware costs to banks or FIRView leaves"
        )


class JointFIRDesigner:
    """
    Optimize several FIR views in one shared coefficient model.

    Parameters
    ----------
    filters : :class:`~collections.abc.Mapping` of :class:`str` to :class:`~fird.expression.FIRExpression`
        Nonempty named views or filter interconnections. Reusing an expression
        under two names is allowed. Subexpressions share their model blocks.
    objective : :class:`~fird.objective.Objective`, optional
        Bound view/bank objectives, or their weighted sums and minimax combinations.
        Omit for a feasibility model.
    constraints : :class:`~fird.constraint.Constraint` or :class:`~collections.abc.Sequence` of :class:`~fird.constraint.Constraint`, optional
        Constraints bound through a view or coefficient bank.
    bounds : :class:`~collections.abc.Mapping`, optional
        Additional :class:`~fird.bound.Bound` or :class:`~fird.bound.ComplexBound`
        instances keyed by bank, for example from :meth:`JointFIRBoundSolver.to_bound`.
        Intersect the bank's own bounds without modifying the bank object.
    digit_correlations : :class:`bool`, default: True
        Fix constant CSD sign indicators and link equal or complementary
        indicators within each coefficient component. False skips these
        inferences without changing the feasible designs.
    bigM : :class:`float`, default: 100
        Fallback physical magnitude for sparsity and sharing, as in :class:`~fird.designer.FIRDesigner`.

    Notes
    -----
    Gains and tap mappings are fixed. Real-only views and interconnections
    preserve linear phase structurally unless the view opts into asymmetry.
    Each bank owns its precision; a quantized view uses the common binary
    grid implied by its references when one exists.
    Bank coefficients absent from every supplied view are fixed to zero and
    reported with :class:`~fird.joint.UnusedCoefficientWarning`. Bounds excluding zero raise ValueError.
    """

    def __init__(
        self,
        filters: Mapping[str, FIRExpression],
        objective: Objective | None = None,
        constraints: Constraint | Sequence[Constraint] | None = None,
        *,
        bounds: Mapping[FIRCoefficients, Bound | ComplexBound] | None = None,
        digit_correlations: bool = True,
        bigM: float = 100,
    ) -> None:
        if not isinstance(filters, Mapping) or not filters:
            raise ValueError(
                "filters must be a nonempty mapping of names to FIRView objects"
            )
        if any(
            not isinstance(name, str) or not name or not isinstance(view, FIRExpression)
            for name, view in filters.items()
        ):
            raise TypeError(
                "filters must map nonempty strings to FIRExpression objects"
            )
        if objective is not None and not isinstance(objective, Objective):
            raise TypeError("objective must be an Objective")
        if not isfinite(bigM) or bigM <= 0:
            raise ValueError("bigM must be finite and positive")
        self.filters = MappingProxyType(dict(filters))
        constraints = _constraint_list(constraints)
        bindings = []

        def collect(spec: Objective) -> None:
            for leaf in _objective_leaves(spec):
                if not isinstance(leaf, _BoundObjective):
                    raise TypeError("joint objectives must be bound to a view or bank")
                bindings.append(leaf)

        if objective is not None:
            collect(objective)
        objective_count = len(bindings)
        for spec in constraints:
            if isinstance(spec, _ObjectiveUpperBound):
                collect(spec.objective)
            elif isinstance(spec, _BoundConstraint):
                bindings.append(spec)
            else:
                raise TypeError("joint constraints must be bound to a view or bank")
        self._stage_clocks: dict[FIRExpression, list[tuple[str, float]]] = {}
        for binding in bindings:
            if isinstance(binding.target, FIRExpression):
                for leaf in _spec_leaves([binding.spec]):
                    if leaf._clock_fs is not None:
                        self._stage_clocks.setdefault(binding.target, []).append(
                            (type(leaf).__name__, leaf._clock_fs)
                        )
        self._response_fs = {
            node: _common_fs(b.spec for b in bindings if b.target is node)
            for node in filters.values()
        }
        self._error_specs = {
            node: _default_error_specs(
                (b.spec for b in bindings[:objective_count] if b.target is node),
                (b.spec for b in bindings[objective_count:] if b.target is node),
            )
            for node in filters.values()
        }
        views = _nodes(tuple(filters.values()))
        self._nodes = views
        self._constant_taps: dict[FIRExpression, list] = {}
        if any(
            isinstance(binding.target, FIRExpression) and binding.target not in views
            for binding in bindings
        ):
            raise ValueError("bound view is not present in filters")
        banks = dict.fromkeys(
            bank
            for view in views
            if isinstance(view, FIRView)
            for tap in view.coefficients
            for bank, _, _, _ in tap.terms
        )
        for view in views:
            if isinstance(view, FIRView) and isinstance(
                view.coefficients, FIRCoefficients
            ):
                banks[view.coefficients] = None
        for binding in bindings:
            if isinstance(binding.target, FIRCoefficients):
                banks[binding.target] = None
        self.banks = tuple(banks)
        bounds = {} if bounds is None else dict(bounds)
        if any(
            bank not in banks
            or not isinstance(
                bound,
                ComplexBound
                if bank.coefficient_domain is CoefficientDomain.COMPLEX
                else Bound,
            )
            for bank, bound in bounds.items()
        ):
            raise ValueError("bounds must map participating banks to Bound objects")
        model = self._problem = self.problem = pyo.ConcreteModel(name="JointFIR")
        model._digit_correlations = digit_correlations
        model.constraints = pyo.ConstraintList()
        model.tap_map = pyo.Block()
        model.tap_map.links = pyo.ConstraintList()
        contexts = model._joint_contexts = {}
        for index, bank in enumerate(self.banks):
            specs = [binding.spec for binding in bindings if binding.target is bank]
            local = FIRDesigner(
                bank.filter_order,
                _SetupObjective(specs),
                bounds=bank.bounds,
                digit_correlations=digit_correlations,
                fractional_bits=bank.fractional_bits,
                coefficient_domain=bank.coefficient_domain,
                symmetry=bank.symmetry,
                bigM=bigM,
            )
            if bank in bounds:
                _apply_bounds(local, bounds[bank])
            local._problem.objective.deactivate()
            model.add_component(f"bank_{index}", local._problem)
            contexts[bank] = local
        used = {
            (bank, index, imag)
            for view in views
            if isinstance(view, FIRView)
            for tap in view.coefficients
            for bank, index, imag, _ in tap.terms
        }
        unused = []
        for bank in self.banks:
            local = contexts[bank]
            for component, variables in enumerate(_component_variables(local)):
                for index, var in variables.items():
                    # Symmetry-forced zeros are not unused bank components.
                    if (bank, index, bool(component)) in used or (
                        var.fixed and _solution_value(var) == 0
                    ):
                        continue
                    if (
                        (var.lb is not None and var.lb > 0)
                        or (var.ub is not None and var.ub < 0)
                        or (var.fixed and _solution_value(var) != 0)
                    ):
                        raise ValueError(
                            f"Unused coefficient {var.name} must allow zero in its bounds"
                        )
                    var.fix(0)
                    if (
                        local._L1_coefficients is not None
                        and (bank, index, not bool(component)) not in used
                    ):
                        local._L1_coefficients[index].fix(0)
                    unused.append(var.name)
        if unused:
            warn(
                f"Unused coefficients fixed to zero: {', '.join(unused)}",
                UnusedCoefficientWarning,
                stacklevel=2,
            )
        for index, view in enumerate(views):
            if not isinstance(view, FIRView):
                self._build_expression(view, index, bindings)
                continue
            taps = view.coefficients
            bits = _precision(taps)
            independent = (
                taps._taps
                if view.symmetry is Symmetry.NONE
                else taps._taps[len(taps) // 2 :]
            )

            specs = [binding.spec for binding in bindings if binding.target is view]
            local = FIRDesigner(
                len(taps) - 1,
                _SetupObjective(specs),
                bounds=(
                    ComplexBound(
                        real=self._mapped_bound(independent),
                        imag=self._mapped_bound(independent, imag=True),
                    )
                    if view.coefficient_domain is CoefficientDomain.COMPLEX
                    else self._mapped_bound(independent)
                ),
                fractional_bits=bits,
                coefficient_domain=view.coefficient_domain,
                symmetry=view.symmetry,
                gain=view.gain,
                period=view.period,
                cascade_filter=view.cascade_filter,
                bigM=bigM,
            )
            if view.bounds is not None:
                _apply_bounds(local, view.bounds)
            local._problem.objective.deactivate()
            model.add_component(f"view_{index}", local._problem)
            contexts[view] = local
            for component, variables in enumerate(_component_variables(local)):
                for var, tap in zip(variables.values(), independent, strict=True):
                    model.tap_map.links.add(
                        var
                        == self._tap_expression(tap, imag=bool(component))
                        * 2 ** (bits or 0)
                    )
                if view._link_reflections:
                    # The local FIRDesigner folds the left half implicitly.
                    # Bind the actual left-hand map as well, rather than
                    # discarding it. The right half includes any center tap.
                    full = local.problem._fir_response[0]
                    for j in range(len(taps) // 2):
                        model.tap_map.links.add(
                            full[j][component]
                            == self._tap_expression(taps[j], imag=bool(component))
                        )
        indicator_targets = dict.fromkeys(
            b.target for b in bindings if b.spec._need_Linf
        )
        if indicator_targets and any(
            isinstance(view, FIRView) and view.bounds is not None for view in views
        ):
            # A bound on a mapped tap also applies to its aliases in other blocks.
            fbbt(model.tap_map)
        for target in indicator_targets:
            if contexts[target]._imag_coefficients is None:
                contexts[target]._create_nonzero_indicators()
        mapped = (
            [
                (var, _native_interval(var))
                for target, local in contexts.items()
                if isinstance(target, (FIRCoefficients, FIRView))
                for variables in _component_variables(local)
                for var in variables.values()
            ]
            if indicator_targets
            else []
        )
        # Keep fully fixed feasibility models nonempty for solver interfaces.
        model.FeasibilityZero = pyo.Var(bounds=(0, 0))
        model.objective = pyo.Objective(
            expr=(objective.expression(model, None) if objective is not None else 0)
            + model.FeasibilityZero
        )
        for constraint in constraints:
            constraint.add_to_problem(model, None)
        # Sharing and digit budgets can further bound or fix taps while building
        # their expressions. Use those endpoints before resorting to bigM.
        if any(_native_interval(var) != original for var, original in mapped):
            fbbt(model.tap_map)
        for target in indicator_targets:
            if contexts[target]._imag_coefficients is None:
                contexts[target]._link_nonzero_indicators()
        if hasattr(model, "_fallback_links"):
            model._mapped_intervals = [
                (var, _native_interval(var)) for var, _ in mapped
            ]

    def _core_taps(self, node: FIRExpression) -> list:
        if (
            isinstance(node, FIRView)
            and node.coefficient_domain is CoefficientDomain.COMPLEX
        ):
            raise ValueError(
                "multirate and composite expressions require real FIR views"
            )
        if isinstance(node, FIRView) and node.symmetry is Symmetry.NONE:
            raise ValueError("multirate and composite expressions require linear phase")
        if node in self._constant_taps:
            return self._constant_taps[node]
        local = self.problem._joint_contexts[node]
        right = [
            v / 2 ** (local._fractional_bits or 0) for v in local._coefficients.values()
        ]
        left = list(reversed(right if local._odd_order else right[1:]))
        if local._symmetry is Symmetry.ODD:
            left = [-tap for tap in left]
        taps = left + right
        if isinstance(node, FIRView):
            taps = [
                tap if i % node.period == 0 else 0
                for i in range((len(taps) - 1) * node.period + 1)
                for tap in [taps[i // node.period]]
            ]
            if node.cascade_filter is not None:
                taps = _convolve(taps, list(node.cascade_filter))
        return taps

    def _realized_view(self, node: FIRView) -> list:
        values = [
            _solution_value(self._tap_expression(tap)) for tap in node.coefficients
        ]
        taps = [
            values[i // node.period] if i % node.period == 0 else 0
            for i in range((len(values) - 1) * node.period + 1)
        ]
        if node.cascade_filter is not None:
            taps = _convolve(taps, list(node.cascade_filter))
        return taps

    def _build_expression(
        self, node: FIRExpression, index: int, bindings: list
    ) -> None:
        specs = [binding.spec for binding in bindings if binding.target is node]
        for spec in specs:
            _check_expression_spec(spec)
        length, _, symmetry, gain = node._layout()
        taps = _compile_operation(node, self._core_taps)
        independent = taps[length // 2 :]
        # Keep a known prefix numeric: auxiliary variables here would turn a
        # later cascade with a tunable weight into a bilinear constraint.
        if all(isinstance(tap, Real) for tap in taps):
            self._constant_taps[node] = taps
        if (
            isinstance(node, _Operation)
            and node.kind == "cascade"
            and node not in self._constant_taps
        ):
            intervals = [compute_bounds_on_expr(tap) for tap in independent]
            local = FIRDesigner(
                length - 1,
                _SetupObjective(specs),
                symmetry=symmetry,
                gain=gain,
                bounds=Bound(
                    lower=[lo for lo, _ in intervals], upper=[hi for _, hi in intervals]
                ),
            )
            for var, tap in zip(local._coefficients.values(), independent, strict=True):
                self.problem.constraints.add(var == tap)
        else:
            block = pyo.ConcreteModel()
            block.constraints = pyo.ConstraintList()
            block.FilterTap = pyo.Expression(
                range(len(independent)), initialize=dict(enumerate(independent))
            )
            local = SimpleNamespace(
                _problem=block,
                _coefficients=block.FilterTap,
                _odd_order=bool((length - 1) % 2),
                _symmetry=symmetry,
                _fractional_bits=None,
                _gain=gain,
                _period=1,
                _cascade_filter=None,
                _L1_coefficients=None,
                _Linf_coefficients=None,
            )
        if hasattr(local._problem, "objective"):
            local._problem.objective.deactivate()
        self.problem.add_component(f"view_{index}", local._problem)
        self.problem._joint_contexts[node] = local

    def _tap_expression(self, tap: _Tap, *, imag: bool = False) -> object:
        return pyo.quicksum(
            float(weight)
            * self._bank_component(bank, imag)[index]
            / 2 ** (bank.fractional_bits or 0)
            for bank, index, imaginary, weight in tap.terms
            if imaginary == imag
        )

    def _bank_component(self, bank: FIRCoefficients, imag: bool) -> pyo.Var:
        local = self.problem._joint_contexts[bank]
        return local._imag_coefficients if imag else local._coefficients

    def _mapped_bound(self, taps: Sequence[_Tap], *, imag: bool = False) -> Bound:
        intervals = [self._interval(tap, imag=imag) for tap in taps]
        return Bound(
            lower=[lo for lo, _ in intervals], upper=[hi for _, hi in intervals]
        )

    def _interval(self, tap: _Tap, *, imag: bool = False) -> tuple[float, float]:
        low = high = 0.0
        for bank, index, imaginary, weight in tap.terms:
            if imag != imaginary:
                continue
            var = self._bank_component(bank, imag)[index]
            lb, ub = _native_interval(var)
            a, b = sorted((weight * lb, weight * ub))
            low += a / 2 ** (bank.fractional_bits or 0)
            high += b / 2 ** (bank.fractional_bits or 0)
        return low, high

    def is_convex(self) -> bool:
        """
        Return whether the current continuous joint model is recognized as convex.

        Returns
        -------
        :class:`bool`
            True for recognized convex linear/quadratic objectives and
            constraints, including active user additions. Unfixed discrete
            variables and unrecognized nonlinear expressions return False.
            Fixed variables are substituted; quadratic curvature uses numerical
            eigenvalue tolerances. This does not test feasibility.
        """
        return _is_convex(self._problem)

    def solve(
        self,
        solver: str | OptSolver | None = None,
        *,
        assert_optimal: bool = False,
        solver_options: dict[str, object] | None = None,
        max_time: float | None = None,
        initial_coefficients: Mapping[FIRCoefficients, npt.ArrayLike] | None = None,
        warm_start: bool = False,
        objective_scale: float = 1,
        constraint_scale: float = 1,
        log: LogDestination = False,
        verbose: bool = False,
    ) -> SolverResults:
        """
        Solve the joint model with the standard solver and logging interface.

        Parameters
        ----------
        solver : :class:`str` or :class:`~pyomo.opt.base.solvers.OptSolver`, optional
            Solver name or configured instance; HiGHS/SCIP selected automatically.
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
        initial_coefficients : :class:`~collections.abc.Mapping` of :class:`~fird.joint.FIRCoefficients` to :obj:`~numpy.typing.ArrayLike`, optional
            Physical independent coefficients in bank order. Partial mappings
            are allowed. Values must satisfy bounds, fixed values and bank grids.
            Derived coefficients and response-error variables are initialized too.
        warm_start : :class:`bool`, default: False
            Reuse current coefficient values. Supplying initial_coefficients also
            requests a warm start. SCIP receives continuous and integer values;
            NL solvers receive initial values through their model file.
        objective_scale : :class:`float`, default: 1
            Finite positive multiplier on the complete objective during this solve.
            Reported objective values retain their original units. Raw solver
            results, including objective bounds, use the scaled objective units.
        constraint_scale : :class:`float`, default: 1
            Finite positive multiplier on every active constraint body and its
            endpoints, including constraints in view and bank blocks. Variable
            bounds and domains are unchanged. Both scales are temporary and the
            original expressions are restored even if the solver fails.
            See :ref:`solver-scaling` for numerical tolerance considerations.
        log : :class:`bool`, :class:`~io.TextIOBase`, or :class:`~logging.Logger`, default: False
            Quiet, stdout, text stream, or logger output, respectively.
        verbose : :class:`bool`, default: False
            Include local DEBUG details such as fixed variables.

        Returns
        -------
        :class:`~pyomo.opt.results.results_.SolverResults`
            Solver result; check termination before reading coefficients.
        """
        _refresh_sparsity_bounds(self.problem)
        if solver is None:
            solver = _default_solver(self.problem)
        if isinstance(solver, str):
            solver = pyo.SolverFactory(solver)
        use_start = initial_coefficients is not None or warm_start
        solve_options = {}
        if use_start:
            self._initialize(initial_coefficients or {})
            solver, solve_options = _start_solver(solver)
        with _solver_logging(
            solver, log, verbose, solver_options, max_time
        ) as progress:
            _model_progress(self.problem, progress)
            progress.info(
                "Solving %d FIR views with %s", len(self.filters), _solver_name(solver)
            )
            if use_start:
                progress.info("Warm start: coefficient and derived values initialized")
            with (
                _factored_objective(
                    self.problem,
                    any(
                        bank.coefficient_domain is CoefficientDomain.COMPLEX
                        for bank in self.banks
                    )
                    or any(
                        view.symmetry is Symmetry.NONE
                        for view in self._nodes
                        if isinstance(view, FIRView)
                    ),
                ),
                _solver_scaling(self.problem, objective_scale, constraint_scale),
            ):
                result = solver.solve(self.problem, tee=progress.tee, **solve_options)
            progress.info(
                "Joint FIR solve finished: %s", result.solver.termination_condition
            )
            return _checked_result(result, assert_optimal)

    def _initialize(self, initial: Mapping[FIRCoefficients, npt.ArrayLike]) -> None:
        if any(bank not in self.banks for bank in initial):
            raise ValueError("initial_coefficients contains an unknown bank")
        updates = []
        for bank, supplied in initial.items():
            local = self.problem._joint_contexts[bank]
            values = (
                np.asarray(supplied, dtype=complex)
                if bank.coefficient_domain is CoefficientDomain.COMPLEX
                else _real_array(supplied, "initial coefficients")
            )
            if values.shape != (len(local._coefficients),) or not np.all(
                np.isfinite(values)
            ):
                raise ValueError(
                    "initial coefficients must be finite arrays in independent bank order"
                )
            for variables, part in zip(
                _component_variables(local), (values.real, values.imag), strict=False
            ):
                for var, value in zip(variables.values(), part, strict=True):
                    native = float(value * 2 ** (bank.fractional_bits or 0))
                    if bank.fractional_bits is not None:
                        if not np.isclose(native, round(native), rtol=0, atol=1e-9):
                            raise ValueError(
                                f"initial coefficient {var.name} is off its grid"
                            )
                        native = round(native)
                    if (
                        (var.lb is not None and native < var.lb - 1e-9)
                        or (var.ub is not None and native > var.ub + 1e-9)
                        or (
                            var.fixed
                            and not np.isclose(
                                native, _solution_value(var), rtol=0, atol=1e-9
                            )
                        )
                    ):
                        raise ValueError(
                            f"initial coefficient {var.name} violates bounds or fixed value"
                        )
                    if var.fixed:
                        continue
                    # Tolerance accepts roundoff, not an out-of-bounds starting value.
                    low, high = _native_interval(var)
                    updates.append((var, min(max(native, low), high)))
        for var, value in updates:
            var.set_value(value)
        for bank in self.banks:
            local = self.problem._joint_contexts[bank]
            for component, variables in enumerate(_component_variables(local)):
                for index, var in variables.items():
                    if var.value is None and not var.fixed:
                        value = (
                            (1 if bank.filter_order % 2 == 0 else 0.5)
                            if index == 0 and not component
                            else 0
                        )
                        value *= 2 ** (bank.fractional_bits or 0)
                        value = max(value, var.lb) if var.lb is not None else value
                        value = min(value, var.ub) if var.ub is not None else value
                        var.set_value(
                            round(value) if bank.fractional_bits is not None else value
                        )
        for node in self._nodes:
            local = self.problem._joint_contexts[node]
            if isinstance(node, FIRView):
                independent = (
                    node.coefficients
                    if node.symmetry is Symmetry.NONE
                    else node.coefficients[len(node.coefficients) // 2 :]
                )
                for component, variables in enumerate(_component_variables(local)):
                    for var, ref in zip(variables.values(), independent, strict=True):
                        if not var.fixed:
                            expr = self._tap_expression(ref, imag=bool(component))
                            var.set_value(
                                _solution_value(expr)
                                * 2 ** (local._fractional_bits or 0),
                                skip_validation=True,
                            )
                continue
            taps = _compile_operation(node, self._core_taps)
            for var, tap in zip(
                local._coefficients.values(), taps[len(taps) // 2 :], strict=True
            ):
                if var.is_variable_type() and not var.fixed:
                    var.set_value(_solution_value(tap), skip_validation=True)
        for local in self.problem._joint_contexts.values():
            if local._L1_coefficients is not None:
                for index, var in local._L1_coefficients.items():
                    if not var.fixed:
                        imag = getattr(local, "_imag_coefficients", None)
                        var.set_value(
                            abs(
                                complex(
                                    _solution_value(local._coefficients[index]),
                                    _solution_value(imag[index])
                                    if imag is not None
                                    else 0,
                                )
                            )
                        )
            if local._Linf_coefficients is not None:
                for index, var in local._Linf_coefficients.items():
                    if not var.fixed:
                        var.set_value(
                            int(_solution_value(local._coefficients[index]) != 0)
                        )
        self.problem.FeasibilityZero.set_value(0)
        _initialize_epigraphs(self.problem)

    def get_impulse_response(
        self, name: str
    ) -> npt.NDArray[np.float64] | npt.NDArray[np.complex128]:
        """
        Return physical taps for a named view or complete interconnection.

        Parameters
        ----------
        name : :class:`str`
            Registered filter name. Composite expressions include all operations
            and delays. :class:`~fird.joint.FIRView` leaves return mapped taps without expanding
            period and a known cascade.

        Returns
        -------
        :class:`~numpy.ndarray`
            Full impulse response in physical coefficient units.
        """
        node = self.filters[name]
        if not isinstance(node, FIRView):
            _, offset, _, _ = node._layout()
            cores = {}
            for stage in _nodes((node,)):
                if stage in self._constant_taps:
                    cores[stage] = self._constant_taps[stage]
                elif isinstance(stage, FIRView):
                    cores[stage] = self._realized_view(stage)
                else:
                    cores[stage] = _compile_operation(stage, cores.__getitem__)
            return np.asarray(
                [0.0] * offset + [_solution_value(t) for t in cores[node]]
            )
        values = np.asarray(
            [_solution_value(self._tap_expression(tap)) for tap in node.coefficients],
            dtype=float,
        )
        if node.coefficient_domain is CoefficientDomain.COMPLEX:
            values = values + 1j * np.asarray(
                [
                    _solution_value(self._tap_expression(tap, imag=True))
                    for tap in node.coefficients
                ]
            )
        return values

    def _response_error_data(
        self,
        *,
        name: str,
        frequencies: npt.ArrayLike | None,
        target: npt.ArrayLike | Callable | None,
        spec: object,
        nyquist: float,
        weighted: bool,
    ) -> _ErrorData:
        node = self.filters[name]
        taps = self.get_impulse_response(name)
        if isinstance(node, FIRView):
            period, even, gain, cascade = (
                node.period,
                node.symmetry is Symmetry.EVEN,
                node.gain,
                node.cascade_filter,
            )
        else:
            _, offset, symmetry, gain = node._layout()
            even = symmetry is Symmetry.EVEN
            taps = taps[offset:]
            period, cascade = 1, None
        return _error_data(
            self._error_specs[node],
            spec,
            frequencies,
            target,
            nyquist=nyquist,
            weighted=weighted,
            response=lambda f: self.frequency_response(name, f, normalized=True),
            signed=lambda f: _signed_taps(
                f, taps, period=period, even=even, gain=gain, cascade=cascade
            ),
            physical_order=(len(taps) - 1) * period,
        )

    def response_error(
        self,
        name: str,
        frequencies: npt.ArrayLike | None = None,
        target: npt.ArrayLike | Callable | None = None,
        *,
        spec: Objective | Constraint | None = None,
        weighted: bool = False,
        fs: float | None = None,
    ) -> np.ndarray:
        """
        Return the gain-normalized designed response minus the target in its native units.

        Parameters
        ----------
        name : :class:`str`
            Named filter output.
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
        fs : :class:`float`, optional
            Local sample rate for frequencies in Hz. Omit for local Nyquist units.

        Returns
        -------
        :class:`~numpy.ndarray`
            Residuals in frequency order.
        """
        data = self._response_error_data(
            name=name,
            frequencies=frequencies,
            target=target,
            spec=spec,
            nyquist=_nyquist(fs),
            weighted=weighted,
        )
        return data.residual

    def plot_response_error(
        self,
        name: str,
        frequencies: npt.ArrayLike | None = None,
        target: npt.ArrayLike | Callable | None = None,
        *,
        ax: "Axes | None" = None,
        fs: _PlotRate = _UNSET,
        spec: Objective | Constraint | None = None,
        weighted: bool = False,
        view: ErrorView = "absolute",
        **kwargs: object,
    ) -> list["Line2D"]:
        """
        Plot the response residual without connecting disjoint specification bands.

        Parameters
        ----------
        name : :class:`str`
            Named filter output.
        frequencies : :obj:`~numpy.typing.ArrayLike`, optional
            Frequencies in the units selected by ``fs``.
            Defaults to the design samples
            or a grid within each specified band.
        target : :obj:`~numpy.typing.ArrayLike` or :class:`~collections.abc.Callable`, optional
            Override target values on the evaluation grid. A callable receives frequencies
            in the same units as that grid. By default use
            the selected specification; sampled targets are not interpolated.
        ax : :class:`~matplotlib.axes.Axes`, optional
            Destination axes. Defaults to the current axes.
        fs : :class:`float`, optional
            Sample rate for the axis and supplied grid. Defaults to the common rate
            of the selected response specifications, or normalized if not unique.
            Explicit None always selects normalized frequencies.
        spec : :class:`~fird.objective.Objective` or :class:`~fird.constraint.Constraint`, optional
            Override the response objective or resolve ambiguity. If no objective
            defines a target, use the target-bearing constraints.
        weighted : :class:`bool`, optional
            Multiply the residual by the specification weight, without squaring or summing.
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
            else self._response_fs[self.filters[name]],
        )
        data = self._response_error_data(
            name=name,
            frequencies=frequencies,
            target=target,
            spec=spec,
            nyquist=scale,
            weighted=weighted,
        )
        return _plot_error(ax, data, view, False, scale, **kwargs)

    def plot_frequency_response(
        self,
        name: str,
        frequencies: npt.ArrayLike | None = None,
        *,
        ax: "Axes | None" = None,
        fs: _PlotRate = _UNSET,
        normalized: bool = False,
        mode: ResponseMode = "magnitude",
        reference_delay: float | None = None,
        **plot_kwargs: object,
    ) -> list["Line2D"]:
        """
        Plot the solved frequency response on the supplied grid.

        Parameters
        ----------
        name : :class:`str`
            Registered filter name.
        frequencies : :obj:`~numpy.typing.ArrayLike`, optional
            Defaults to 1025 points up to Nyquist, starting at negative Nyquist
            for complex taps or DC for real taps. Grid in the frequency units selected by ``fs``. For phase, pass one
            contiguous band per call to unwrap each band independently.
        ax : :class:`~matplotlib.axes.Axes`, optional
            Destination axes. Defaults to the current axes.
        fs : :class:`float`, optional
            Sample rate for the axis and supplied grid. Defaults to the common rate
            of the selected response specifications, or normalized if not unique.
            Explicit None always selects normalized frequencies.
        normalized : :class:`bool`, default: False
            Divide by the named output's fixed gain.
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
        scale = _plot_nyquist(ax, fs, self._response_fs[self.filters[name]])
        frequencies = _plot_frequency_grid(
            frequencies,
            scale,
            two_sided=getattr(
                self.filters[name], "coefficient_domain", CoefficientDomain.REAL
            )
            is CoefficientDomain.COMPLEX,
        )
        response = self.frequency_response(name, frequencies, normalized=normalized)
        return _plot_response(
            ax, frequencies, response, mode, reference_delay, scale, **plot_kwargs
        )

    def plot_impulse_response(
        self,
        name: str,
        *,
        ax: "Axes | None" = None,
        x_shift: float = 0.0,
        label: str | None = None,
        **stem_kwargs: object,
    ) -> None:
        """
        Plot the taps of a named filter view or its realized interconnection.

        Stem heights retain the physical coefficient gain.

        Parameters
        ----------
        name : :class:`str`
            Registered filter name. A view shows mapped taps at their sample
            positions before its known cascade; a composite includes all operations.
        ax : :class:`~matplotlib.axes.Axes`, optional
            Destination axes. Defaults to the current axes.
        x_shift : :class:`float`, default: 0.0
            Shift all stems horizontally in samples. Negative values shift left.
        label : :class:`str`, optional
            Legend label.
        **stem_kwargs
            Style arguments for :meth:`~matplotlib.axes.Axes.stem`, such as
            ``linefmt``, ``markerfmt``, and ``basefmt``.
        """
        ax = _plot_axes(ax)
        taps = self.get_impulse_response(name)
        node = self.filters[name]
        period = node.period if isinstance(node, FIRView) else 1
        _plot_taps(
            ax,
            [(np.arange(len(taps)) * period, taps, label)],
            x_shift=x_shift,
            **stem_kwargs,
        )

    def get_coefficients(
        self, bank: FIRCoefficients
    ) -> npt.NDArray[np.float64] | npt.NDArray[np.complex128]:
        """
        Return independent bank taps in causal order, or center out for symmetry.

        Parameters
        ----------
        bank : :class:`~fird.joint.FIRCoefficients`
            Participating coefficient bank.

        Returns
        -------
        :class:`~numpy.ndarray`
            Independent physical coefficient values, each stored once.
        """
        local = self.problem._joint_contexts[bank]
        parts = [
            np.asarray([_solution_value(var) for var in variables.values()])
            for variables in _component_variables(local)
        ]
        values = parts[0] if len(parts) == 1 else parts[0] + 1j * parts[1]
        return values / 2 ** (bank.fractional_bits or 0)

    def get_coefficient_statistics(
        self, bank: FIRCoefficients, *, max_spt_terms: int | None = None
    ) -> tuple[CoefficientValueStatistics, ...]:
        """
        Count candidates in each independent bank interval without alias copies.

        Parameters
        ----------
        bank : :class:`~fird.joint.FIRCoefficients`
            Participating fixed-point bank with finite coefficient bounds.
        max_spt_terms : :class:`int`, optional
            Optional CSD-weight limit when counting candidate grid values.

        Returns
        -------
        :class:`tuple` of :class:`~fird.util.CoefficientValueStatistics`
            Per-coefficient interval statistics in independent center-out order.
            Joint response correlations are excluded; tighten intervals with
            :class:`~fird.joint.JointFIRBoundSolver` when useful.
        """
        if bank.coefficient_domain is CoefficientDomain.COMPLEX:
            raise ValueError("candidate statistics require a real coefficient bank")
        if bank.fractional_bits is None:
            raise ValueError("coefficient statistics require fixed-point coefficients")
        scale = 2**bank.fractional_bits
        result = []
        for var in self.problem._joint_contexts[bank]._coefficients.values():
            low, high = (
                (_solution_value(var), _solution_value(var))
                if var.fixed
                else var.bounds
            )
            if low is None or high is None:
                raise ValueError("coefficient statistics require finite bank bounds")
            result.append(
                coefficient_value_statistics(
                    low / scale,
                    high / scale,
                    bank.fractional_bits,
                    max_spt_terms=max_spt_terms,
                )
            )
        return tuple(result)

    def frequency_response(
        self,
        name: str,
        frequencies: npt.ArrayLike,
        *,
        normalized: bool = False,
        fs: float | None = None,
    ) -> npt.NDArray[np.complex128]:
        """
        Evaluate a named view's complex response, including period and cascade.

        Parameters
        ----------
        name : :class:`str`
            Registered filter name.
        frequencies : :obj:`~numpy.typing.ArrayLike`
            Frequencies in Hz or, by default, normalized to Nyquist.
        normalized : :class:`bool`, default: False
            Divide the response by the view's fixed gain.
        fs : :class:`float`, optional
            Local sample rate for frequencies in Hz. Omit for local Nyquist units.

        Returns
        -------
        :class:`~numpy.ndarray`
            Complex frequency response with the frequencies' shape.
        """
        view = self.filters[name]
        z = np.exp(-1j * np.pi * (np.asarray(frequencies) / _nyquist(fs)))
        if not isinstance(view, FIRView):
            response = np.polynomial.polynomial.polyval(
                z, self.get_impulse_response(name)
            )
            return response / view._layout()[3] if normalized else response
        response = np.polynomial.polynomial.polyval(
            z**view.period, self.get_impulse_response(name)
        )
        if view.cascade_filter is not None:
            response *= np.polynomial.polynomial.polyval(z, view.cascade_filter)
        return response / view.gain if normalized else response

    @property
    def objective_value(self) -> float:
        """Value of the complete weighted or minimax joint objective."""
        return _solution_value(self.problem.objective)


class JointFIRBoundSolver(_CoefficientBoundSolver):
    """
    Bound every independent bank coefficient under all view constraints.

    Parameters
    ----------
    filters : :class:`~collections.abc.Mapping` of :class:`str` to :class:`~fird.expression.FIRExpression`
        Named FIR views or real linear-phase interconnections.
    constraints : :class:`~fird.constraint.Constraint` or :class:`~collections.abc.Sequence` of :class:`~fird.constraint.Constraint`, optional
        Bound view/bank constraints defining the joint feasible set.
    bounds : :class:`~collections.abc.Mapping` of :class:`~fird.joint.FIRCoefficients` to :class:`~fird.bound.Bound`, optional
        Additional physical bank bounds, as in :class:`~fird.joint.JointFIRDesigner`.
    digit_correlations : :class:`bool`, default: True
        Fix constant CSD sign indicators and link equal or complementary
        indicators within each coefficient component. False skips these
        inferences without changing the feasible designs.
    bigM : :class:`float`, default: 100
        Fallback physical magnitude for sparsity and sharing links.
    """

    def __init__(
        self,
        filters: Mapping[str, FIRExpression],
        constraints: Constraint | Sequence[Constraint] | None = None,
        *,
        bounds: Mapping[FIRCoefficients, Bound | ComplexBound] | None = None,
        digit_correlations: bool = True,
        bigM: float = 100,
    ) -> None:
        self.designer = JointFIRDesigner(
            filters,
            CompoundObjective([]),
            constraints,
            bounds=bounds,
            bigM=bigM,
            digit_correlations=digit_correlations,
        )
        self.banks = self.designer.banks
        if not self.banks:
            raise ValueError(
                "a joint bound solver requires at least one coefficient bank"
            )
        variables, scales = [], []
        self._bank_slices = {}
        for bank in self.banks:
            local = self.designer.problem._joint_contexts[bank]
            for name, part in zip(
                ("real", "imag"), _component_variables(local), strict=False
            ):
                self._bank_slices[bank, name] = slice(
                    len(variables), len(variables) + len(part)
                )
                variables.extend(part.values())
                scales.extend([2 ** (bank.fractional_bits or 0)] * len(part))
        super().__init__(self.designer.problem, variables, scales)

    def get_bounds(
        self, *, component: Literal["real", "imag"] | None = None
    ) -> dict[FIRCoefficients, tuple[np.ndarray, np.ndarray]]:
        """
        Return physical intervals in each bank's independent coefficient order.

        Parameters
        ----------
        component : {"real", "imag"}, optional
            Required if any bank is complex. Imaginary endpoints are returned
            only for banks that have imaginary variables.

        Returns
        -------
        :class:`dict`
            Bank keys with independent lower/upper arrays as values.
        """
        lower, upper = self._bounds()
        if component is None and any(
            bank.coefficient_domain is CoefficientDomain.COMPLEX for bank in self.banks
        ):
            raise ValueError(
                "Select component='real' or 'imag' for complex bank bounds"
            )
        if component not in (None, "real", "imag"):
            raise ValueError("component must be 'real' or 'imag'")
        return {
            bank: (lower[indices].copy(), upper[indices].copy())
            for (bank, part), indices in self._bank_slices.items()
            if part == (component or "real")
        }

    def to_bound(self) -> dict[FIRCoefficients, Bound | ComplexBound]:
        """
        Export bounds for a :class:`~fird.joint.JointFIRDesigner` using the same bank objects.

        Returns
        -------
        :class:`dict`
            Physical Bound objects keyed by bank identity.
        """
        real = {
            bank: Bound(lower=lo, upper=hi)
            for bank, (lo, hi) in self.get_bounds(component="real").items()
        }
        imag = self.get_bounds(component="imag")
        return {
            bank: ComplexBound(
                real=bound, imag=Bound(lower=imag[bank][0], upper=imag[bank][1])
            )
            if bank in imag
            else bound
            for bank, bound in real.items()
        }
