"""Feed-forward FIR signal paths on rationally related sample clocks."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import ceil, floor, gcd, isclose, isfinite, lcm
from numbers import Integral, Real
from typing import TYPE_CHECKING, Literal

import numpy as np
import pyomo.environ as pyo
from pyomo.common.modeling import unique_component_name
from pyomo.core.expr.numvalue import NumericValue
from pyomo.core.expr.relational_expr import EqualityExpression
from pyomo.core.expr.visitor import identify_variables

from fird._frequency import _nyquist
from fird._response import _response_method, _sampled_error_bounds
from fird._solver import _checked_result
from fird._solver_log import _time_limit_options, _validate_time_limit
from fird._solver_select import _default_solver
from fird.constraint import Constraint
from fird.expression import FIRExpression, _GraphDisplay, _Operation
from fird.joint import JointFIRDesigner, _real_array, _stage_taps
from fird.objective import Objective

if TYPE_CHECKING:
    from graphviz import Digraph

Tap = float | NumericValue


def _integer(value: int, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"Expected an integer of at least {minimum}.")
    return int(value)


def _tap(value: Tap) -> Tap:
    if isinstance(value, Real) and isfinite(value):
        return float(value)
    if isinstance(value, NumericValue) and value.polynomial_degree() in (0, 1):
        return value
    raise ValueError("Expected a finite real tap or an affine Pyomo expression.")


@dataclass(frozen=True, eq=False)
class _Flow:
    operation: str | FIRExpression
    rate: Fraction
    inputs: tuple[_Flow, ...] = ()


_INPUT = _Flow("Input", Fraction(1))


class MultirateSignal(_GraphDisplay):
    """
    Build a signal path starting from one full-rate input.

    Operations return new signals, so an intermediate signal can feed several
    branches. Each row internally represents the response to an input impulse
    at one phase, indexed by absolute output sample number.

    Parameters
    ----------
    allow_bilinear : :class:`bool`, optional
        Allow cascaded variable stages to produce degree-two response
        expressions. The default admits only affine responses.
    designer : :class:`~fird.joint.JointFIRDesigner`, optional
        Owner of tunable FIR views used as stages. Repeated views share the
        owner's existing variables; fixed expressions require no designer.
    """

    def __init__(
        self, *, allow_bilinear: bool = False, designer: JointFIRDesigner | None = None
    ) -> None:
        self._allow_bilinear = allow_bilinear
        self._designer = designer
        self._flow = _INPUT
        self._rows: tuple[dict[int, Tap], ...] = ({0: 1.0},)
        self._rate = Fraction(1)

    def _from_rows(
        self,
        rate: Fraction,
        rows: Iterable[dict[int, Tap]],
        operation: str | FIRExpression,
        *other_inputs: _Flow,
    ) -> MultirateSignal:
        result = MultirateSignal(
            allow_bilinear=self._allow_bilinear, designer=self._designer
        )
        result._flow = _Flow(operation, rate, (self._flow, *other_inputs))
        result._rows = tuple(rows)
        result._rate = rate
        return result

    @property
    def rate(self) -> Fraction:
        """Output sample rate relative to the input sample rate."""
        return self._rate

    def _expanded(self, period: int) -> Iterator[dict[int, Tap]]:
        for phase in range(period):
            blocks, index = divmod(phase, len(self._rows))
            shift = blocks * int(len(self._rows) * self.rate)
            yield {n + shift: v for n, v in self._rows[index].items()}

    def to_graphviz(self, *, fanout_nodes: bool = True) -> Digraph:
        """
        Draw the signal flow on its local sample clocks before or after solving.

        Parameters
        ----------
        fanout_nodes : :class:`bool`, optional
            Draw a point where a signal feeds multiple inputs (default).

        Returns
        -------
        :class:`~graphviz.Digraph`
            Editable diagram. Rate labels are relative to the input sample rate.
        """
        from fird._expression_graph import multirate_graph  # noqa: PLC0415

        return multirate_graph(self._flow, fanout_nodes)

    def fir(self, taps: Iterable[Tap] | FIRExpression) -> MultirateSignal:
        """
        Filter at the current clock using causal taps.

        Parameters
        ----------
        taps : :class:`~fird.expression.FIRExpression` or iterable of taps
            A single-rate stage applied on the local clock, or physical affine
            tap expressions in causal order. Stage delays are local samples.
        """
        if isinstance(taps, FIRExpression):
            return self._filter(_stage_taps(taps, self._designer), taps)
        coefficients = tuple(_tap(tap) for tap in taps)
        return self._filter(coefficients, f"FIR ({len(coefficients)} taps)")

    def _filter(
        self, coefficients: Sequence[Tap], operation: str | FIRExpression
    ) -> MultirateSignal:
        if not coefficients:
            raise ValueError("An FIR needs at least one tap.")
        rows = []
        for row in self._rows:
            filtered = {}
            for n, value in row.items():
                for lag, tap in enumerate(coefficients):
                    product = value * tap
                    degree = pyo.polynomial_degree(product)
                    if degree not in (0, 1, 2):
                        raise ValueError(
                            "Multirate responses support at most degree two."
                        )
                    if degree == 2 and not self._allow_bilinear:
                        raise ValueError("Cascaded variable taps are not affine.")
                    k = n + lag
                    filtered[k] = filtered.get(k, 0) + product
            rows.append(filtered)
        return self._from_rows(self.rate, rows, operation)

    def filter_bank(
        self,
        analysis: Iterable[Iterable[Tap] | FIRExpression],
        synthesis: Iterable[Iterable[Tap] | FIRExpression],
        factor: int,
    ) -> MultirateSignal:
        """
        Apply a uniform analysis/synthesis bank with phase-zero rate changers.

        Parameters
        ----------
        analysis, synthesis : iterables of FIR stages
            Nonempty sequences paired in channel order. Each stage accepts
            the same taps or :class:`~fird.expression.FIRExpression` as
            :meth:`fir`. Channel count need not equal the decimation factor.
        factor : :class:`int`
            Positive downsampling and upsampling factor in every channel.
        """
        channels = zip(analysis, synthesis, strict=True)
        total = None
        for analysis_stage, synthesis_stage in channels:
            slow = self.fir(analysis_stage).downsample(factor)
            channel = slow.upsample(factor).fir(synthesis_stage)
            total = channel if total is None else total + channel
        if total is None:
            raise ValueError("A filter bank needs at least one channel.")
        return total

    def farrow(
        self,
        subfilters: Iterable[Iterable[Tap]],
        mu: float,
        *,
        tap_offsets: Iterable[int] | None = None,
    ) -> MultirateSignal:
        r"""
        Apply a Farrow FIR at a fixed setting on the local clock.

        Parameters
        ----------
        subfilters : :class:`~collections.abc.Iterable` of tap iterables
            Real causal taps in increasing polynomial order. Reuse the same
            Pyomo variables across settings to design adjustable coefficients.
        mu : :class:`float`
            Finite numeric setting. Branch :math:`p` is weighted by
            :math:`\mu^p`. For a delay target, express the setting in local
            samples; no clock conversion is applied automatically.
        tap_offsets : :class:`~collections.abc.Iterable` of :class:`int`, optional
            Nonnegative local start index per branch. By default center each
            branch in the longest support, rounding its offset down, as in
            :class:`~fird.farrow.FarrowDesigner`.
        """
        if not isinstance(mu, Real) or not isfinite(mu):
            raise ValueError("The Farrow setting must be a finite real number.")
        branches = [tuple(_tap(tap) for tap in branch) for branch in subfilters]
        if not branches or not all(branches):
            raise ValueError("Expected one or more nonempty Farrow subfilters.")
        if tap_offsets is None:
            length = max(map(len, branches))
            offsets = [(length - len(branch)) // 2 for branch in branches]
        else:
            offsets = [_integer(offset, 0) for offset in tap_offsets]
            if len(offsets) != len(branches):
                raise ValueError("tap_offsets must have one entry per subfilter.")
        aligned = list(zip(branches, offsets, strict=True))
        taps: list[Tap] = [0.0] * max(
            offset + len(branch) for branch, offset in aligned
        )
        for power, (branch, offset) in enumerate(aligned):
            weight = float(mu) ** power
            for index, coefficient in enumerate(branch, offset):
                taps[index] += weight * coefficient
        return self._filter(
            tuple(_tap(tap) for tap in taps),
            f"Farrow (order {len(branches) - 1}, mu={mu:g})",
        )

    def delay(self, samples: int) -> MultirateSignal:
        """
        Delay on the local output clock.

        Parameters
        ----------
        samples : :class:`int`
            Nonnegative number of local samples.
        """
        lag = _integer(samples, 0)
        return self._from_rows(
            self.rate,
            ({n + lag: v for n, v in row.items()} for row in self._rows),
            f"Delay {lag}",
        )

    def upsample(self, factor: int, phase: int = 0) -> MultirateSignal:
        """
        Insert zeros on a faster output clock.

        Parameters
        ----------
        factor : :class:`int`
            Positive interpolation factor.
        phase : :class:`int`
            Fast-clock offset of the first input sample, smaller than the factor.
        """
        factor, phase = _sampling(factor, phase)
        return self._from_rows(
            self.rate * factor,
            ({factor * n + phase: v for n, v in row.items()} for row in self._rows),
            f"Upsample {factor} (phase {phase})",
        )

    def downsample(self, factor: int, phase: int = 0) -> MultirateSignal:
        """
        Keep one phase of the current clock.

        Parameters
        ----------
        factor : :class:`int`
            Positive decimation factor.
        phase : :class:`int`
            Input index retained at output index zero, smaller than the factor.
        """
        factor, phase = _sampling(factor, phase)
        period = len(self._rows)
        stride = int(period * self.rate)
        rows = self._expanded(period * (factor // gcd(factor, stride)))
        return self._from_rows(
            self.rate / factor,
            (
                {n // factor: v for n, v in row.items() if n % factor == phase}
                for row in rows
            ),
            f"Downsample {factor} (phase {phase})",
        )

    def __add__(self, other: MultirateSignal) -> MultirateSignal:
        """
        Sum two signal paths at matching output indices.

        Parameters
        ----------
        other : :class:`MultirateSignal`
            Signal to add at the same sample rate.
        """
        if not isinstance(other, MultirateSignal):
            return NotImplemented
        if self._designer and other._designer and self._designer is not other._designer:
            raise ValueError("Parallel paths must use the same designer.")
        if self._allow_bilinear != other._allow_bilinear:
            raise ValueError("Parallel paths must use the same allow_bilinear setting.")
        if self.rate != other.rate:
            raise ValueError("Parallel outputs must have equal sample rates.")
        period = lcm(len(self._rows), len(other._rows))
        rows = []
        for left, right in zip(
            self._expanded(period), other._expanded(period), strict=True
        ):
            for n, value in right.items():
                left[n] = left.get(n, 0) + value
            rows.append(left)
        result = self._from_rows(self.rate, rows, "+", other._flow)
        result._designer = self._designer or other._designer
        return result

    def phase_responses(self) -> tuple[dict[int | Fraction, Tap], ...]:
        """
        Return impulse responses by input phase, keyed by relative output lag.

        Lags are in output samples relative to the input impulse time. They
        can be fractional when the input instant falls between output samples.
        """
        rate = 1 if self.rate == 1 else self.rate
        return tuple(
            {n - phase * rate: v for n, v in row.items()}
            for phase, row in enumerate(self._rows)
        )

    def polyphase_response(
        self, frequencies: Iterable[float], *, fs: float | None = None
    ) -> np.ndarray:
        r"""
        Evaluate the lifted transfer matrix on the common block clock.

        Parameters
        ----------
        frequencies : iterable of :class:`float`
            Frequencies in Hz or, by default, normalized to **block-clock** Nyquist.
        fs : :class:`float`, optional
            Sample rate of the block clock for frequencies in Hz.

        Returns
        -------
        :class:`numpy.ndarray`
            Complex array indexed by output phase, input phase, and frequency.
            For :math:`P` input and :math:`Q` output samples per block, input
            column :math:`p` uses samples :math:`x[kP+p]` and output row
            :math:`q` uses :math:`y[kQ+q]`.
        """
        f = _frequency_vector(frequencies, fs)
        inputs = len(self._rows)
        outputs = int(inputs * self.rate)
        matrix = np.zeros((outputs, inputs, len(f)), dtype=complex)
        for p, row in enumerate(self._rows):
            for n, tap in row.items():
                lag, q = divmod(n, outputs)
                matrix[q, p] += pyo.value(tap) * np.exp(-1j * np.pi * f * float(lag))
        return matrix

    def image_responses(
        self, frequencies: Iterable[float], *, fs: float | None = None
    ) -> np.ndarray:
        r"""
        Evaluate all output tone amplitudes for unit-amplitude input tones.

        Parameters
        ----------
        frequencies : iterable of :class:`float`
            Tone frequencies in Hz or, by default, normalized to **input** Nyquist.
        fs : :class:`float`, optional
            Sample rate of the input clock for frequencies in Hz.

        Returns
        -------
        :class:`numpy.ndarray`
            Complex amplitudes indexed by output image and input frequency.
            For a rate :math:`R=Q/P`, row :math:`s` is at output frequency
            :math:`\frac{f}{R}+\frac{2s}{Q}` modulo two (output Nyquist units).
        """
        f = _frequency_vector(frequencies, fs)
        inputs = len(self._rows)
        matrix = self.polyphase_response(inputs * f)
        outputs = matrix.shape[0]
        input_phases = np.exp(1j * np.pi * np.arange(inputs)[:, None] * f)
        phases = np.einsum("qpf,pf->qf", matrix, input_phases)
        phases *= np.exp(
            -1j * np.pi * np.arange(outputs)[:, None] * f / float(self.rate)
        )
        return np.fft.fft(phases, axis=0) / outputs

    def alias_components(
        self, frequency: float, alias: int = 0, *, fs: float | None = None
    ) -> tuple[Tap, Tap]:
        """
        Build real and imaginary expressions for one transfer sample.

        Parameters
        ----------
        frequency : :class:`float`
            Output frequency in Hz or normalized to output Nyquist.
        alias : :class:`int`
            Input spectral copy; zero selects the desired transfer.
        fs : :class:`float`, optional
            Local output sample rate for frequencies in Hz. Omit for output Nyquist units.

        Returns
        -------
        :class:`tuple`
            Real and imaginary components suitable for Pyomo objectives or bounds.
        """
        (frequency,) = _frequency_vector((frequency,), fs)
        return _alias_components(self.phase_responses(), frequency, alias)

    def alias_responses(
        self, frequencies: Iterable[float], *, fs: float | None = None
    ) -> np.ndarray:
        """
        Evaluate input alias transfers after assigning any variable taps.

        Parameters
        ----------
        frequencies : iterable of :class:`float`
            Output frequencies in Hz or normalized to output Nyquist. For output/input
            rate :math:`R`, row :math:`r` multiplies the input DTFT at
            :math:`Rf+2r/P` in input Nyquist units, modulo two.
        fs : :class:`float`, optional
            Local output sample rate for frequencies in Hz. Omit for output Nyquist units.
        """
        f = _frequency_vector(frequencies, fs)
        responses = self.phase_responses()
        spectra = np.zeros((len(responses), len(f)), dtype=complex)
        for phase, row in enumerate(responses):
            for lag, tap in row.items():
                spectra[phase] += pyo.value(tap) * np.exp(-1j * np.pi * f * float(lag))
        return np.fft.ifft(spectra, axis=0)

    def alias_cancellation(self) -> pyo.ConstraintList:
        """Return Pyomo equalities making all relative phase responses identical."""
        if self.rate != 1:
            raise ValueError(
                "Exact alias cancellation requires equal input and output rates."
            )
        first, *others = self.phase_responses()
        return _equalities((row, first) for row in others)

    def perfect_reconstruction(
        self, delay: int, gain: float = 1.0
    ) -> pyo.ConstraintList:
        """
        Return Pyomo equalities for exact delayed and scaled reconstruction.

        Parameters
        ----------
        delay : :class:`int`
            Nonnegative delay in full-rate samples.
        gain : :class:`float`
            Finite nonzero reconstruction gain.
        """
        if self.rate != 1:
            raise ValueError(
                "Perfect reconstruction requires equal input and output rates."
            )
        delay = _integer(delay, 0)
        if not isinstance(gain, Real) or not isfinite(gain) or gain == 0:
            raise ValueError("Reconstruction gain must be finite and nonzero.")
        return _equalities(
            (row, {delay: float(gain)}) for row in self.phase_responses()
        )


def _frequency_vector(
    frequencies: Iterable[float], fs: float | None = None
) -> np.ndarray:
    f = _real_array(tuple(frequencies), "frequencies") / _nyquist(fs)
    if f.ndim != 1 or not np.all(np.isfinite(f)):
        raise ValueError("Expected a finite frequency vector.")
    return f


def _sampling(factor: int, phase: int) -> tuple[int, int]:
    factor, phase = _integer(factor, 1), _integer(phase, 0)
    if phase >= factor:
        raise ValueError("Sampling phase must be smaller than the factor.")
    return factor, phase


def _equalities(
    pairs: Iterable[tuple[dict[int | Fraction, Tap], dict[int | Fraction, Tap]]],
) -> pyo.ConstraintList:
    constraints = pyo.ConstraintList()
    constraints.construct()
    for row, target in pairs:
        for lag in sorted(row.keys() | target.keys()):
            difference = row.get(lag, 0) - target.get(lag, 0)
            # Even a fully numeric residual must remain a solver constraint.
            constraints.add(EqualityExpression((difference, 0)))
    return constraints


def _alias_components(
    rows: Sequence[dict[int | Fraction, Tap]], frequency: float, alias: int
) -> tuple[Tap, Tap]:
    period = len(rows)
    alias = _integer(alias, 0)
    if alias >= period or not isfinite(frequency):
        raise ValueError("Expected a valid alias index and finite frequency.")
    real = imag = 0.0
    for phase, row in enumerate(rows):
        for lag, tap in row.items():
            angle = np.pi * (2 * alias * phase / period - frequency * float(lag))
            real += float(np.cos(angle)) * tap
            imag += float(np.sin(angle)) * tap
    return real / period, imag / period


def _stage_clocks(
    stage: FIRExpression, ratio: Fraction
) -> Iterator[tuple[FIRExpression, Fraction]]:
    yield stage, ratio
    if isinstance(stage, _Operation):
        if stage.kind == "upsample":
            ratio /= int(stage.argument)
        for child in stage.inputs:
            yield from _stage_clocks(child, ratio)


class _ComponentDesigner:
    def __init__(
        self,
        *,
        fractional_bits: int | None = None,
        stages: Mapping[str, FIRExpression] | None = None,
        stage_constraints: Constraint | Sequence[Constraint] | None = None,
        stage_objective: Objective | None = None,
    ) -> None:
        self._fractional_bits = (
            None if fractional_bits is None else _integer(fractional_bits, 0)
        )
        self._joint = None
        if stages is None:
            if stage_constraints is not None or stage_objective is not None:
                raise ValueError("Register stages when binding stage specifications.")
            model = pyo.ConcreteModel()
            model.objective = pyo.Objective(expr=0)
        else:
            self._joint = JointFIRDesigner(stages, stage_objective, stage_constraints)
            model = self._joint.problem
        self._model = model
        model.coefficients = pyo.VarList()
        self._stage_specs = stage_objective is not None or bool(stage_constraints)
        self._path_rates: list[tuple[_Flow, float | None]] = []
        self._responses = 0
        self._requirements = 0
        self._needs_nonlinear_solver = False
        self._solved = False

    def _record_path(
        self, path: MultirateSignal | FIRExpression, fs: float | None
    ) -> None:
        flow = (
            path._flow
            if isinstance(path, MultirateSignal)
            else _Flow(path, Fraction(1))
        )
        self._path_rates.append((flow, fs))

    def check_fs(self, input_fs: float | None = None) -> None:
        """
        Check explicit sample rates on registered response paths and their stages.

        Parameters
        ----------
        input_fs : :class:`float`, optional
            Physical system input rate. If omitted, infer it from the first
            explicit rate. Normalized specifications do not assert a clock.

        Raises
        ------
        ValueError
            A specified local rate disagrees with the reference input rate
            and the path's rate ratio.
        """
        _nyquist(input_fs)

        for label, fs, ratio in self._specified_rates():
            if input_fs is None:
                input_fs = fs / float(ratio)
            expected = input_fs * float(ratio)
            if not isclose(fs, expected):
                raise ValueError(
                    f"{label}: fs={fs:g}, expected {expected:g} at rate ratio {ratio}"
                )

    def _specified_rates(self) -> Iterator[tuple[str, float, Fraction]]:
        seen: set[_Flow] = set()
        for flow, fs in self._path_rates:
            if fs is not None:
                yield "Output response", fs, flow.rate
            if self._joint is None:
                continue
            pending = [flow]
            while pending:
                node = pending.pop()
                if node in seen:
                    continue
                seen.add(node)
                pending.extend(node.inputs)
                if isinstance(node.operation, FIRExpression):
                    for stage, ratio in _stage_clocks(node.operation, node.rate):
                        for label, local_fs in self._joint._stage_clocks.get(stage, ()):
                            yield label, local_fs, ratio

    def input_signal(self, *, allow_bilinear: bool = False) -> MultirateSignal:
        """
        Return a full-rate input bound to this design's registered FIR stages.

        Parameters
        ----------
        allow_bilinear : :class:`bool`, optional
            Permit products of two variable stage taps in a path.
        """
        return MultirateSignal(allow_bilinear=allow_bilinear, designer=self._joint)

    def coefficient(
        self,
        lower: float | None = None,
        upper: float | None = None,
        *,
        initial: float | None = None,
        fractional_bits: int | None = None,
    ) -> NumericValue:
        """
        Allocate a real coefficient for use in tap expressions.

        Parameters
        ----------
        lower, upper : :class:`float`, optional
            Finite inclusive bounds in physical tap units. Omit an endpoint to leave it unbounded.
        initial : :class:`float`, optional
            Physical initial value within the bounds and on the selected grid.
        fractional_bits : :class:`int`, optional
            Override the designer default for this coefficient. Zero selects
            integers. Precision specifies spacing, not a finite word length.
        """
        if any(not isfinite(v) for v in (lower, upper) if v is not None) or (
            lower is not None and upper is not None and lower > upper
        ):
            raise ValueError("Coefficient bounds must be finite and ordered.")
        if initial is not None and (
            not isfinite(initial)
            or (lower is not None and initial < lower)
            or (upper is not None and initial > upper)
        ):
            raise ValueError("Initial coefficient must lie within its bounds.")
        bits = (
            self._fractional_bits
            if fractional_bits is None
            else _integer(fractional_bits, 0)
        )
        scale = 1
        if bits is not None:
            scale = 2**bits
            lower = None if lower is None else ceil(lower * scale)
            upper = None if upper is None else floor(upper * scale)
            if lower is not None and upper is not None and lower > upper:
                raise ValueError(
                    "Coefficient bounds contain no point on the fixed-point grid."
                )
            if initial is not None:
                initial = initial * scale
                if initial != round(initial):
                    raise ValueError(
                        "Initial coefficient must lie on the fixed-point grid."
                    )
        coefficient = self._model.coefficients.add()
        if bits is not None:
            coefficient.domain = pyo.Integers
        coefficient.setlb(lower)
        coefficient.setub(upper)
        coefficient.set_value(initial)
        self._solved = False
        return coefficient if scale == 1 else coefficient / scale

    def _lift_taps(self, taps: Iterable[Tap], block: pyo.Block) -> tuple[Tap, ...]:
        result = []
        for tap in taps:
            degree = pyo.polynomial_degree(tap)
            if degree not in (0, 1, 2):
                raise ValueError("Intermediate taps support at most degree two.")
            if any(var.model() is not self._model for var in identify_variables(tap)):
                raise ValueError("Path contains a coefficient from another model.")
            if degree == 2:
                variable = block.taps.add()
                variable.set_value(pyo.value(tap, exception=False))
                block.definition.add(variable == tap)
                result.append(variable)
            else:
                result.append(tap)
        return tuple(result)

    def materialize_taps(self, taps: Iterable[Tap]) -> tuple[Tap, ...]:
        """
        Return reusable affine taps tied to intermediate design expressions.

        Parameters
        ----------
        taps : :class:`~collections.abc.Iterable` of real taps
            Ordered physical taps containing constants or affine or quadratic
            expressions in coefficients owned by this designer. Supply zeros
            explicitly for missing lags when assembling a dense FIR stage.

        Returns
        -------
        :class:`tuple`
            Constants and affine taps pass through. Each quadratic tap becomes
            a continuous auxiliary variable with a defining equality in the
            same model. Reuse the returned tuple across paths and objectives;
            calling this method again creates new definitions.
        """
        block = pyo.Block(concrete=True)
        block.taps = pyo.VarList()
        block.definition = pyo.ConstraintList()
        result = self._lift_taps(taps, block)
        if len(block.taps):
            self._model.add_component(
                unique_component_name(self._model, "intermediate"), block
            )
            self._needs_nonlinear_solver = True
            self._solved = False
        return result

    def _prepare_response(
        self,
        path: MultirateSignal | FIRExpression,
        frequencies: Iterable[float],
        desired: Iterable[complex],
        *,
        alias: int = 0,
        fs: float | None = None,
    ) -> tuple[pyo.Block, list[tuple[Tap, Tap]]]:
        frequencies = _frequency_vector(frequencies, fs)
        targets = np.asarray(tuple(desired), dtype=complex)
        if (
            not len(frequencies)
            or targets.shape != (len(frequencies),)
            or not np.all(np.isfinite(targets))
        ):
            raise ValueError(
                "Supply one finite target per frequency on a nonempty grid."
            )
        if isinstance(path, FIRExpression):
            path = self.input_signal(allow_bilinear=True).fir(path)
        rows = path.phase_responses()
        block = pyo.Block(concrete=True)
        block.taps = pyo.VarList()
        block.definition = pyo.ConstraintList()
        errors = []
        for row in rows:
            row.update(zip(row, self._lift_taps(row.values(), block), strict=True))
        for frequency, target in zip(frequencies, targets, strict=True):
            real, imag = _alias_components(rows, frequency, alias)
            errors.append((real - float(target.real), imag - float(target.imag)))
        return block, errors

    def _attach(self, block: pyo.Block) -> None:
        self._model.add_component(f"response_{self._responses}", block)
        self._responses += 1
        self._needs_nonlinear_solver |= bool(len(block.taps))
        self._solved = False

    def add_response_bound(
        self,
        path: MultirateSignal | FIRExpression,
        frequencies: Iterable[float],
        desired: Iterable[complex],
        limit: float | Iterable[float],
        *,
        alias: int = 0,
        fs: float | None = None,
        method: Literal["quadratic", "linear", "box"] = "quadratic",
        projection_count: int = 16,
    ) -> None:
        r"""
        Bound sampled transfer errors independently of the objective.

        Parameters
        ----------
        path : :class:`MultirateSignal` or :class:`~fird.expression.FIRExpression`
            Output path or physical single-rate stage using this designer's coefficients.
        frequencies : iterable of :class:`float`
            Frequencies in Hz or, by default, normalized to output Nyquist.
        desired : iterable of :class:`complex`
            One target per sample. Use zeros for an alias leakage ceiling.
        limit : :class:`float` or iterable of :class:`float`
            Nonnegative finite amplitude limit in DTFT transfer units, shared
            or per sample. Multiply a tone-gain ceiling by the output/input
            rate before supplying it here.
        alias : :class:`int`, optional
            Input spectral copy; zero selects the direct transfer.
        fs : :class:`float`, optional
            Local output sample rate for frequencies in Hz. Omit for output Nyquist units.
        method : {"quadratic", "linear", "box"}, optional
            Exact complex-error disk, conservative inscribed polygon, or
            independent bounds on the absolute real and imaginary errors.
            A box permits a complex magnitude up to :math:`\sqrt{2}` times
            the specified limit.
        projection_count : :class:`int`, optional
            Number of polygon sides for the linear method (at least four).
        """
        if method != "box":
            _response_method(method, projection_count)
        block, errors = self._prepare_response(
            path, frequencies, desired, alias=alias, fs=fs
        )
        limits = (limit,) * len(errors) if isinstance(limit, Real) else tuple(limit)
        if len(limits) != len(errors) or not all(
            isinstance(v, Real) and isfinite(v) and v >= 0 for v in limits
        ):
            raise ValueError(
                "Supply finite nonnegative limits matching the sample grid."
            )
        # Named expressions also keep fully numeric constraints symbolic.
        block.real = pyo.Expression(
            range(len(errors)), initialize={i: e[0] for i, e in enumerate(errors)}
        )
        block.imag = pyo.Expression(
            range(len(errors)), initialize={i: e[1] for i, e in enumerate(errors)}
        )
        block.constraints = pyo.ConstraintList()
        if method == "box":
            for i, radius in enumerate(limits):
                for part in (block.real[i], block.imag[i]):
                    block.constraints.add((-float(radius), part, float(radius)))
        else:
            _sampled_error_bounds(
                block,
                [(block.real[i], block.imag[i], 1) for i in range(len(errors))],
                [float(v) for v in limits],
                method,
                projection_count,
            )
        # SCIP needs a solver expression even for entirely fixed transfers.
        for constraint in block.constraints.values():
            if pyo.is_fixed(constraint.body):
                if not hasattr(block, "zero"):
                    block.zero = pyo.Var(bounds=(0, 0))
                lower, body, upper = constraint.to_bounded_expression()
                constraint.set_value((lower, body + block.zero, upper))
        self._model.add_component(f"requirement_{self._requirements}", block)
        self._record_path(path, fs)
        self._requirements += 1
        self._needs_nonlinear_solver |= method == "quadratic" or bool(len(block.taps))
        self._solved = False

    def add_alias_cancellation(self, path: MultirateSignal) -> None:
        """
        Require an identical relative impulse response at every input phase.

        Parameters
        ----------
        path : :class:`MultirateSignal`
            Full-rate output path. Its common transfer is not prescribed.
        """
        self._add_exact(path.alias_cancellation())
        self._record_path(path, None)

    def add_perfect_reconstruction(
        self, path: MultirateSignal, delay: int, gain: float = 1.0
    ) -> None:
        """
        Require reconstruction at every lag and input phase, without sampling.

        Parameters
        ----------
        path : :class:`MultirateSignal`
            Full-rate output path using this designer's coefficients.
        delay : :class:`int`
            Nonnegative delay in input samples.
        gain : :class:`float`, optional
            Finite nonzero gain of the reconstructed signal.
        """
        self._add_exact(path.perfect_reconstruction(delay, gain))
        self._record_path(path, None)

    def _add_exact(self, constraints: pyo.ConstraintList) -> None:
        nonlinear = False
        for equality in constraints.values():
            if any(
                var.model() is not self._model
                for var in identify_variables(equality.body)
            ):
                raise ValueError("Path contains a coefficient from another model.")
            nonlinear |= pyo.polynomial_degree(equality.body) == 2
        self._model.add_component(f"requirement_{self._requirements}", constraints)
        self._requirements += 1
        self._needs_nonlinear_solver |= nonlinear
        self._solved = False

    def solve(
        self,
        *,
        assert_optimal: bool = False,
        solver_options: dict[str, object] | None = None,
        max_time: float | None = None,
    ) -> float:
        """
        Solve the fit and return the combined objective value.

        Uses SCIP for bilinear responses, quadratic bounds, or mixed-integer
        quadratic objectives. Linear fixed-point fits use HiGHS.
        Raises if the solver does not report optimal termination.

        Parameters
        ----------
        assert_optimal : :class:`bool`, default: False
            Use Pyomo's optimal termination assertion for the fit. Nonoptimal
            results raise :class:`RuntimeError` in either mode.

            .. versionadded:: 0.2

        solver_options : :class:`dict`, optional
            Solver-native options for this call, for example a relative
            optimality gap for a nonconvex SCIP solve.
        max_time : :class:`float`, optional
            Positive time limit in seconds per solver invocation. Overrides the
            corresponding native solver option when supplied.
        """
        _validate_time_limit(max_time)
        if not (self._responses or self._requirements or self._stage_specs):
            raise ValueError(
                "At least one sampled response or exact requirement is required."
            )
        self._solved = False
        if self._joint is not None:
            # The joint selector inspects all stage blocks as well as path
            # constraints, including integer domains and auxiliary variables.
            result = self._joint.solve(solver_options=solver_options, max_time=max_time)
            _checked_result(result, assert_optimal, require_optimal=True)
        elif (
            self._needs_nonlinear_solver
            or self._requirements
            or pyo.polynomial_degree(self._model.objective.expr) != 0
        ):
            solver = pyo.SolverFactory(_default_solver(self._model))
            # A fixed bank can have only constant equalities and no solver
            # columns. Give feasibility a zero-valued objective column so
            # HiGHS still checks those rows with its feasibility tolerance.
            if (
                self._requirements
                and not pyo.polynomial_degree(self._model.objective.expr)
                and not hasattr(self._model, "feasibility_zero")
            ):
                self._model.feasibility_zero = pyo.Var(bounds=(0, 0))
                self._model.objective.set_value(
                    self._model.objective.expr + self._model.feasibility_zero
                )
            result = solver.solve(
                self._model,
                options={
                    **(solver_options or {}),
                    **_time_limit_options(solver, max_time),
                },
                load_solutions=False,
            )
            _checked_result(result, assert_optimal, require_optimal=True)
            self._model.solutions.load_from(result)
        # Unused coefficients may have no solver column, even in a nonconstant fit.
        for var in self._model.coefficients.values():
            if var.value is None:
                var.set_value(
                    min(
                        var.ub if var.has_ub() else np.inf,
                        max(var.lb if var.has_lb() else -np.inf, 0.0),
                    )
                )
        self._solved = True
        return float(pyo.value(self._model.objective))

    def tap_values(self, taps: Iterable[Tap] | FIRExpression) -> np.ndarray:
        """
        Evaluate a sequence of physical tap expressions after a successful fit.

        Parameters
        ----------
        taps : iterable of tap expressions or :class:`~fird.expression.FIRExpression`
            Physical taps or a registered stage, including its tap spacing,
            known cascade and any leading delay.
        """
        if not self._solved:
            raise ValueError("Solve the current fit before reading tap values.")
        if isinstance(taps, FIRExpression):
            taps = _stage_taps(taps, self._joint)
        return np.asarray([pyo.value(tap) for tap in taps], dtype=float)


class MultirateComponentMinimaxDesigner(_ComponentDesigner):
    """
    Fit real multirate coefficients by minimizing peak sampled component error.

    Each added response contributes to the same maximum over real and imaginary
    error components, not complex magnitude. Coefficients may be reused across
    paths and Farrow settings.

    Parameters
    ----------
    fractional_bits : :class:`int`, optional
        Default fractional precision for new scalar coefficients. Omit for
        continuous taps. Registered coefficient banks retain their own grids.
    stages : :class:`~collections.abc.Mapping` of :class:`str` to :class:`~fird.expression.FIRExpression`, optional
        Named FIR stages. Repeated coefficient banks share variables, bounds
        and precision across views, signal clocks and specifications.
    stage_constraints : :class:`~fird.constraint.Constraint` or sequence, optional
        Constraints bound to a registered stage or its bank.
    stage_objective : :class:`~fird.objective.Objective`, optional
        Bound joint-design objective added to the sampled path objective.
        The solve returns their combined value.
    """

    def __init__(
        self,
        *,
        fractional_bits: int | None = None,
        stages: Mapping[str, FIRExpression] | None = None,
        stage_constraints: Constraint | Sequence[Constraint] | None = None,
        stage_objective: Objective | None = None,
    ) -> None:
        super().__init__(
            fractional_bits=fractional_bits,
            stages=stages,
            stage_constraints=stage_constraints,
            stage_objective=stage_objective,
        )
        self._model.peak = pyo.Var(domain=pyo.NonNegativeReals)
        self._model.objective.set_value(self._model.objective.expr + self._model.peak)

    def add_response(
        self,
        path: MultirateSignal | FIRExpression,
        frequencies: Iterable[float],
        desired: Iterable[complex],
        *,
        alias: int = 0,
        fs: float | None = None,
    ) -> None:
        """
        Include one sampled transfer in the common peak-error objective.

        Parameters
        ----------
        path : :class:`MultirateSignal` or :class:`~fird.expression.FIRExpression`
            Output path or physical single-rate stage at any rate using coefficients owned by this designer.
        frequencies : iterable of :class:`float`
            Nonempty finite frequency grid in Hz or normalized to output Nyquist.
        desired : iterable of :class:`complex`
            Finite complex target at each frequency.
        alias : :class:`int`, optional
            Input spectral copy; zero selects the desired path. Other copies
            are not penalized unless explicitly added.
        fs : :class:`float`, optional
            Local output sample rate for frequencies in Hz. Omit for output Nyquist units.
        """
        block, errors = self._prepare_response(
            path, frequencies, desired, alias=alias, fs=fs
        )
        block.limits = pyo.ConstraintList()
        for components in errors:
            for error in components:
                block.limits.add(error <= self._model.peak)
                block.limits.add(-error <= self._model.peak)
        self._attach(block)
        self._record_path(path, fs)


class MultirateComponentQuadraticDesigner(_ComponentDesigner):
    r"""
    Minimize summed squared complex response error across all added samples.

    The reported objective is :math:`\sum_i W_i\left|H_i-D_i\right|^2`,
    without normalization or a square root. A nonnegative sample weight
    multiplies squared error once. Affine responses give a convex QP;
    bilinear taps introduce nonconvex equality constraints.

    Parameters
    ----------
    fractional_bits : :class:`int`, optional
        Default fractional precision for new scalar coefficients. Omit for
        continuous taps. Registered coefficient banks retain their own grids.
    stages : :class:`~collections.abc.Mapping` of :class:`str` to :class:`~fird.expression.FIRExpression`, optional
        Named FIR stages. Repeated coefficient banks share variables, bounds
        and precision across views, signal clocks and specifications.
    stage_constraints : :class:`~fird.constraint.Constraint` or sequence, optional
        Constraints bound to a registered stage or its bank.
    stage_objective : :class:`~fird.objective.Objective`, optional
        Bound joint-design objective added to the sampled path objective.
        The solve returns their combined value.
    """

    def __init__(
        self,
        *,
        fractional_bits: int | None = None,
        stages: Mapping[str, FIRExpression] | None = None,
        stage_constraints: Constraint | Sequence[Constraint] | None = None,
        stage_objective: Objective | None = None,
    ) -> None:
        super().__init__(
            fractional_bits=fractional_bits,
            stages=stages,
            stage_constraints=stage_constraints,
            stage_objective=stage_objective,
        )

    def add_response(
        self,
        path: MultirateSignal | FIRExpression,
        frequencies: Iterable[float],
        desired: Iterable[complex],
        *,
        alias: int = 0,
        fs: float | None = None,
        weights: Iterable[float] | float = 1.0,
    ) -> None:
        """
        Add weighted squared real and imaginary errors to the objective.

        Parameters
        ----------
        path : :class:`MultirateSignal` or :class:`~fird.expression.FIRExpression`
            Output path or physical single-rate stage at any rate using this designer's coefficients.
        frequencies : iterable of :class:`float`
            Frequencies in Hz or, by default, normalized to output Nyquist.
        desired : iterable of :class:`complex`
            One finite complex target per frequency.
        alias : :class:`int`, optional
            Input spectral copy; zero selects the desired transfer.
        fs : :class:`float`, optional
            Local output sample rate for frequencies in Hz. Omit for output Nyquist units.
        weights : :class:`float` or iterable of :class:`float`, optional
            Nonnegative finite weight shared by all samples, or one per sample.
        """
        block, errors = self._prepare_response(
            path, frequencies, desired, alias=alias, fs=fs
        )
        values = (
            (weights,) * len(errors) if isinstance(weights, Real) else tuple(weights)
        )
        if len(values) != len(errors) or not all(
            isinstance(w, Real) and isfinite(w) and w >= 0 for w in values
        ):
            raise ValueError(
                "Supply finite nonnegative weights matching the sample grid."
            )
        cost = pyo.quicksum(
            float(w) * (real**2 + imag**2)
            for w, (real, imag) in zip(values, errors, strict=True)
        )
        self._attach(block)
        self._record_path(path, fs)
        self._model.objective.set_value(self._model.objective.expr + cost)
