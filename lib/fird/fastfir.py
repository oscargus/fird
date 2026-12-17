"""Verified parallel FIR algorithms and implementation-coefficient objectives."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import KW_ONLY, dataclass, replace
from enum import Enum, auto
from fractions import Fraction
from functools import cache
from math import ceil, floor, isfinite, lcm
from operator import index
from typing import TYPE_CHECKING, Literal

import pyomo.environ as pyo
from pyomo.common.modeling import unique_component_name
from pyomo.core.expr.numeric_expr import NumericValue

from fird._spt import _spt_terms
from fird.bound import BoundSolver, _CoefficientBoundSolver
from fird.constraint import Constraint
from fird.domain import CoefficientDomain
from fird.expression import _GraphDisplay
from fird.joint import FIRCoefficients, FIRTapMap, FIRView, JointFIRDesigner, _Tap
from fird.multirate import _sampling
from fird.objective import Objective
from fird.symmetry import Symmetry, _LinearSymmetry, _real_symmetry, _RealSymmetry

if TYPE_CHECKING:
    from graphviz import Digraph

__all__ = [
    "FastFIR",
    "FastFIRAnalysis",
    "FastFIRBoundSolver",
    "FastFIRDesign",
    "FastFIRObjective",
    "cook_toom3",
    "ffa2",
    "ffa3",
    "phases",
]


class _NodeOp(Enum):
    SOURCE = auto()
    ZERO = auto()
    ADD = auto()
    SUBTRACT = auto()
    DELAY = auto()
    SCALE = auto()


@dataclass(frozen=True)
class _Node:
    op: _NodeOp
    args: tuple
    factor: int | Fraction = 1

    def __add__(self, other: _Node) -> _Node:
        return _Node(_NodeOp.ADD, (self, other))

    def __sub__(self, other: _Node) -> _Node:
        return _Node(_NodeOp.SUBTRACT, (self, other))

    def __mul__(self, other: int) -> _Node:
        """
        Multiply this expression by an integer.

        Parameters
        ----------
        other : :class:`int`
            Scale factor.
        """
        return self._scaled(index(other))

    __rmul__ = __mul__

    def __truediv__(self, other: int) -> _Node:
        """
        Divide this expression exactly by an integer.

        Parameters
        ----------
        other : :class:`int`
            Nonzero divisor.
        """
        return self._scaled(Fraction(1, index(other)))

    def _scaled(self, factor: int | Fraction) -> _Node:
        if self.op == _NodeOp.SCALE:
            return self.args[0]._scaled(self.factor * factor)
        if not factor or self.op == _NodeOp.ZERO:
            return _ZERO
        if factor == 1:
            return self
        return _Node(_NodeOp.SCALE, (self,), factor)

    def delay(self) -> _Node:
        """Delay this stream by one block."""
        return _Node(_NodeOp.DELAY, (self,))


def phases(count: int) -> tuple[_Node, ...]:
    """
    Create numbered sources for a phase or branch-output expression.

    Parameters
    ----------
    count : :class:`int`
        Number of sources, in causal phase order.

    Returns
    -------
    :class:`tuple`
        Sources supporting addition, subtraction, integer scaling and
        division, and one-block delay.
    """
    if count < 1:
        raise ValueError("count must be positive")
    return tuple(_Node(_NodeOp.SOURCE, (i,)) for i in range(count))


_ZERO = _Node(_NodeOp.ZERO, ())


def _prune_network(
    roots: Sequence[_Node], sources: Sequence[_Node]
) -> tuple[_Node, ...]:
    # Substitute compact ports without expanding shared adders or moving delays.
    @cache
    def prune(node: _Node) -> _Node:
        if node.op == _NodeOp.SOURCE:
            (index,) = node.args
            if not 0 <= index < len(sources):
                raise ValueError(f"source {index} outside range of size {len(sources)}")
            return sources[index]
        if node.op == _NodeOp.ZERO:
            return _ZERO
        left = prune(node.args[0])
        if node.op in (_NodeOp.SCALE, _NodeOp.DELAY):
            return _ZERO if left == _ZERO else replace(node, args=(left,))
        right = prune(node.args[1])
        if right == _ZERO:
            return left
        if node.op == _NodeOp.ADD:
            return right if left == _ZERO else left + right
        return _ZERO if left == right else left - right

    return tuple(prune(root) for root in roots)


def _expand(node: _Node, size: int) -> dict[tuple[int, int], int | Fraction]:
    """
    Collect exact weights indexed by source and block delay.

    Parameters
    ----------
    node : :class:`_Node`
        Root of a linear expression.
    size : :class:`int`
        Number of available sources.

    Returns
    -------
    :class:`dict`
        Nonzero polynomial coefficients.
    """
    if node.op == _NodeOp.ZERO:
        return {}
    if node.op == _NodeOp.SOURCE:
        (index,) = node.args
        if not 0 <= index < size:
            raise ValueError(f"source {index} outside range of size {size}")
        return {(index, 0): 1}
    left = _expand(node.args[0], size)
    if node.op == _NodeOp.SCALE:
        return {key: w * node.factor for key, w in left.items()}
    if node.op == _NodeOp.DELAY:
        return {(i, d + 1): w for (i, d), w in left.items()}
    for key, weight in _expand(node.args[1], size).items():
        left[key] = left.get(key, 0) + (weight if node.op == _NodeOp.ADD else -weight)
    return {key: w for key, w in left.items() if w}


def _wire(
    node: _Node, sources: Sequence[_Node], width: int = 1, lane: int = 0
) -> _Node:
    # Sources are in time order: all channels at lane 0, then at lane 1, etc.
    channels = len(sources) // width
    if node.op == _NodeOp.SOURCE:
        (channel,) = node.args
        if not 0 <= channel < channels:
            raise ValueError(f"source {channel} outside range of size {channels}")
        return sources[lane * channels + channel]
    if node.op == _NodeOp.DELAY:
        previous = _wire(node.args[0], sources, width, (lane - 1) % width)
        return previous.delay() if lane == 0 else previous
    return replace(
        node, args=tuple(_wire(arg, sources, width, lane) for arg in node.args)
    )


def _transpose_network(
    roots: Sequence[_Node],
    drives: Sequence[tuple[_Node, int]],
    sources: Sequence[_Node],
) -> list[tuple[_Node, int]]:
    # Visit a shared operation once, but propagate both edges of x + x.
    postorder: dict[_Node, None] = {}

    def visit(node: _Node) -> None:
        if node in postorder:
            return
        if node.op == _NodeOp.SOURCE:
            (index,) = node.args
            if not 0 <= index < len(sources):
                raise ValueError(f"source {index} outside range of size {len(sources)}")
        else:
            for child in node.args:
                visit(child)
        postorder[node] = None

    # Keep a sign on each wire so a subtraction doesn't introduce a separate
    # negator before a sum, a delay, or a scalar subfilter.
    signals: dict[_Node, tuple[_Node, int]] = {}

    def contribute(node: _Node, signal: _Node, sign: int) -> None:
        if node not in signals:
            signals[node] = (signal, sign)
            return
        previous, polarity = signals[node]
        if polarity == sign:
            signals[node] = (previous + signal, sign)
        elif polarity == 1:
            signals[node] = (previous - signal, 1)
        else:
            signals[node] = (signal - previous, 1)

    for root, (signal, sign) in zip(roots, drives, strict=True):
        visit(root)
        contribute(root, signal, sign)
    for node in reversed(postorder):
        signal, sign = signals[node]
        if node.op == _NodeOp.DELAY:
            contribute(node.args[0], signal.delay(), sign)
        elif node.op == _NodeOp.SCALE:
            contribute(node.args[0], signal._scaled(node.factor), sign)
        elif node.op in (_NodeOp.ADD, _NodeOp.SUBTRACT):
            left, right = node.args
            contribute(left, signal, sign)
            contribute(right, signal, sign if node.op == _NodeOp.ADD else -sign)

    return [signals.get(source, (_ZERO, 1)) for source in sources]


@dataclass(frozen=True)
class FastFIR(_GraphDisplay):  # numpydoc ignore=PR02
    """
    Specify a parallel algorithm by pre-processing, taps and recombination.

    Parameters
    ----------
    parallelism : :class:`int`
        Number of prototype (high-rate) samples per block.
    branches : :class:`tuple`
        Pairs of input expression and coefficient-phase expression, in branch order.
        Reuse input expressions to declare common streams. Signal sources
        index the occupied input ports; tap sources index all prototype phases.
    outputs : :class:`tuple`
        Output phase expressions over numbered branch results.
    up, down : :class:`int`, optional
        Input zero-insertion and output decimation factors. Both default to
        one and must divide the high-rate block width.
    input_phase, output_phase : :class:`int`, optional
        First occupied input phase and first retained output phase on the
        high-rate clock. Each defaults to zero.
    """

    parallelism: int
    branches: tuple[tuple[_Node, _Node], ...]
    outputs: tuple[_Node, ...]
    _: KW_ONLY
    up: int = 1
    down: int = 1
    input_phase: int = 0
    output_phase: int = 0

    def __post_init__(self) -> None:
        """Check that the sampling pattern fits a whole high-rate block."""
        _sampling(self.up, self.input_phase)
        _sampling(self.down, self.output_phase)
        if self.parallelism % self.up or self.parallelism % self.down:
            raise ValueError("sampling factors must divide the high-rate block width")
        if self.parallelism < 1 or len(self.outputs) != len(self.output_phases):
            raise ValueError("expected one output per phase")

    @property
    def input_phases(self) -> range:
        """High-rate phase indices occupied by the input ports, in causal order."""
        return range(self.input_phase, self.parallelism, self.up)

    @property
    def output_phases(self) -> range:
        """High-rate phase indices retained at the output ports, in causal order."""
        return range(self.output_phase, self.parallelism, self.down)

    def resample(
        self, up: int = 1, down: int = 1, *, input_phase: int = 0, output_phase: int = 0
    ) -> FastFIR:
        """
        Insert zeros at the input and select output phases of the parallel FIR.

        Parameters
        ----------
        up, down : :class:`int`, optional
            Keep one of every ``up`` input ports and one of every ``down``
            output ports. Each factor must divide its current port count.
        input_phase, output_phase : :class:`int`, optional
            First occupied input port and first retained output port, each
            numbered from zero and smaller than its sampling factor.

        Returns
        -------
        :class:`FastFIR`
            Rectangular realization with compactly numbered ports and branches.
            Unused branches and operations on zero signals are pruned. Tap
            phases and block delays remain on the original high-rate time base.
        """
        up, input_phase = _sampling(up, input_phase)
        down, output_phase = _sampling(down, output_phase)
        if len(self.input_phases) % up or len(self.outputs) % down:
            raise ValueError("sampling factors must divide the respective port counts")
        ports = [_ZERO] * len(self.input_phases)
        ports[input_phase::up] = phases(len(ports) // up)
        signals = _prune_network([x for x, _ in self.branches], ports)
        outputs = self.outputs[output_phase::down]
        used = {b for y in outputs for b, _ in _expand(y, len(self.branches))}
        sources = [_ZERO] * len(self.branches)
        branches = []
        for b, (signal, (_, taps)) in enumerate(
            zip(signals, self.branches, strict=True)
        ):
            if b in used and _expand(signal, len(ports) // up):
                sources[b] = _Node(_NodeOp.SOURCE, (len(branches),))
                branches.append((signal, taps))
        return replace(
            self,
            branches=tuple(branches),
            outputs=_prune_network(outputs, sources),
            up=self.up * up,
            down=self.down * down,
            input_phase=self.input_phase + self.up * input_phase,
            output_phase=self.output_phase + self.down * output_phase,
        )

    def transpose(self) -> FastFIR:
        """
        Transpose the parallel fast FIR structure, not its branch FIR filters.

        This reverses signal flow through the pre- and post-processing
        networks and exchanges their roles. It does not change the direct
        or transposed implementation form of any branch filter. For a rate
        converter it exchanges the rates and reflects the selected phase
        indices about the end of the high-rate block.

        Returns
        -------
        :class:`FastFIR`
            A realization with the same causal phase order and branch
            coefficients. Block delays move with their respective networks.
        """
        inputs = phases(len(self.outputs))
        # A causal polyphase convolution matrix equals its transpose with
        # both phase axes reversed. Branch indices are not phase indices.
        sites = phases(len(self.branches)) if self.branches else ()
        branch_inputs = _transpose_network(
            self.outputs, [(x, 1) for x in reversed(inputs)], sites
        )
        drives = [
            (source, sign)
            for source, (_, sign) in zip(sites, branch_inputs, strict=True)
        ]
        outputs = _transpose_network(
            [signal for signal, _ in self.branches],
            drives,
            phases(len(self.input_phases)),
        )
        return FastFIR(
            self.parallelism,
            tuple(
                (signal, taps)
                for (signal, _), (_, taps) in zip(
                    branch_inputs, self.branches, strict=True
                )
            ),
            tuple(
                signal if sign == 1 else _ZERO - signal
                for signal, sign in reversed(outputs)
            ),
            up=self.down,
            down=self.up,
            input_phase=self.down - 1 - self.output_phase,
            output_phase=self.up - 1 - self.input_phase,
        )

    def compose(self, inner: FastFIR) -> FastFIR:
        """
        Implement every branch subfilter with another parallel FIR algorithm.

        Parameters
        ----------
        inner : :class:`FastFIR`
            Single-rate algorithm applied independently to each branch, not a
            series filter.

        Returns
        -------
        :class:`FastFIR`
            Flattened realization with the product of the two parallelisms.
            Phases remain in causal order; branches are ordered outer first.
        """
        if inner.up != 1 or inner.down != 1:
            raise ValueError("inner algorithm must implement a single-rate subfilter")
        width = inner.parallelism
        inputs = phases(len(self.input_phases) * width)
        prototype = phases(self.parallelism * width)
        branch_count = len(self.branches) * len(inner.branches)
        branch_outputs = phases(branch_count) if branch_count else ()
        branches = []
        recombined = []
        for b, (signal, taps) in enumerate(self.branches):
            signals = tuple(_wire(signal, inputs, width, k) for k in range(width))
            coefficients = tuple(_wire(taps, prototype, width, k) for k in range(width))
            branches.extend(
                (_wire(x, signals), _wire(h, coefficients)) for x, h in inner.branches
            )
            start = b * len(inner.branches)
            local = branch_outputs[start : start + len(inner.branches)]
            recombined.append(tuple(_wire(y, local) for y in inner.outputs))

        sources = tuple(node for lane in zip(*recombined, strict=True) for node in lane)
        outputs = tuple(
            _wire(y, sources, width, k) for k in range(width) for y in self.outputs
        )
        return replace(
            self,
            parallelism=self.parallelism * width,
            branches=tuple(branches),
            outputs=outputs,
        )

    def to_graphviz(self, *, fanout_nodes: bool = True) -> Digraph:
        """
        Draw the input phases, subfilters and output recombination.

        Parameters
        ----------
        fanout_nodes : :class:`bool`, optional
            Draw junction points where a signal has multiple consumers.

        Returns
        -------
        :class:`~graphviz.Digraph`
            Editable signal-flow diagram. Delays are in block periods.
        """
        from fird._expression_graph import fastfir_graph  # noqa: PLC0415

        return fastfir_graph(self, fanout_nodes)

    def verify(
        self,
        length: int | None = None,
        symmetry: _RealSymmetry = Symmetry.NONE,
    ) -> None:
        """
        Verify the block transfer matrix against causal FIR convolution.

        Parameters
        ----------
        length : :class:`int`, optional
            Prototype length for a length-specific identity. Without a length,
            each coefficient phase is an independent polynomial.
        symmetry : :class:`~fird.symmetry.Symmetry` or {"even", "odd", "none"}
            Restrict a length-specific check to the given prototype symmetry.
        """
        symmetry = _real_symmetry(symmetry)
        if length is None and symmetry is not Symmetry.NONE:
            raise ValueError(
                "symmetry-specific verification requires a prototype length"
            )
        if length is not None and length < 1:
            raise ValueError("length must be positive")
        p = self.parallelism
        branches = [
            (_expand(signal, len(self.input_phases)), _expand(taps, p))
            for signal, taps in self.branches
        ]
        for r, output in zip(self.output_phases, self.outputs, strict=True):
            actual = Counter()
            for (b, delay), w in _expand(output, len(self.branches)).items():
                signal, taps = branches[b]
                for (s, ds), a in signal.items():
                    for (t, dt), c in taps.items():
                        actual[s, t, delay + ds + dt] += w * a * c
            expected = Counter(
                {
                    (port, (r - s) % p, int(s > r)): 1
                    for port, s in enumerate(self.input_phases)
                }
            )
            if actual != expected:
                actual.subtract(expected)
                residual = {key: value for key, value in actual.items() if value}
                if length is not None:
                    expanded = Counter()
                    for (s, phase, delay), weight in residual.items():
                        for k, n in enumerate(range(phase, length, p)):
                            i, sign = _independent(n, length, symmetry)
                            expanded[s, i, k + delay] += sign * weight
                    residual = {key: v for key, v in expanded.items() if v}
                if residual:
                    raise ValueError(f"output phase {r}: transfer residual {residual}")

    def processing_counts(
        self, *, share: bool = True, taps: Sequence[float] | None = None
    ) -> dict[str, dict[str, int]]:
        """
        Count binary operations and word delays outside the subfilters.

        Parameters
        ----------
        share : :class:`bool`
            Merge common subexpressions, including commuted addition. If false,
            count each arithmetic occurrence in each expression separately.
        taps : :class:`~collections.abc.Sequence` of :class:`float`, optional
            Causal physical taps. Prune branches with exactly zero coefficients
            and simplify operations on their outputs before counting.

        Returns
        -------
        :class:`dict`
            Pre- and post-processing counts at one block per clock. A remaining
            unary negation counts as a subtraction from zero. If present,
            ``scalers`` counts constant signal gains without assuming a hardware
            implementation. Scaling branch coefficients is not a signal operation.
        """
        active = set(range(len(self.branches)))
        if taps is not None:
            active = {
                i
                for i, branch in enumerate(self.branch_coefficients(taps))
                if any(branch)
            }
        used = set()

        def count(nodes: Sequence[_Node], post: bool) -> dict[str, int]:
            seen = set()
            counts = {"adders": 0, "subtracters": 0, "registers": 0}

            def visit(node: _Node) -> tuple | None:
                if node.op == _NodeOp.SOURCE:
                    index = node.args[0]
                    if post and index not in active:
                        return None
                    if post:
                        used.add(index)
                    return (node.op, index)
                args = tuple(visit(child) for child in node.args)
                if all(arg is None for arg in args):
                    return None
                if node.op == _NodeOp.ADD and None in args:
                    return next(arg for arg in args if arg is not None)
                if node.op == _NodeOp.SUBTRACT and args[1] is None:
                    return args[0]
                key = (node.op, frozenset(args) if node.op == _NodeOp.ADD else args)
                if node.op == _NodeOp.SCALE:
                    key = (node.op, args, node.factor)
                    counts.setdefault("scalers", 0)
                if not share or key not in seen:
                    counts[
                        {
                            _NodeOp.ADD: "adders",
                            _NodeOp.SUBTRACT: "subtracters",
                            _NodeOp.DELAY: "registers",
                            _NodeOp.SCALE: "scalers",
                        }[node.op]
                    ] += 1
                    seen.add(key)
                return key

            for node in nodes:
                visit(node)
            return counts

        post = count(self.outputs, True)
        return {
            "pre": count([self.branches[b][0] for b in sorted(used)], False),
            "post": post,
        }

    def _rows(
        self, length: int, symmetry: Symmetry
    ) -> list[list[dict[int, int | Fraction]]]:
        # Each local tap is a rational linear form in independent FIR variables.
        branches = []
        for _, taps in self.branches:
            rows = []
            for (phase, delay), weight in _expand(taps, self.parallelism).items():
                for local, n in enumerate(
                    range(phase, length, self.parallelism), delay
                ):
                    while len(rows) <= local:
                        rows.append(Counter())
                    i, sign = _independent(n, length, symmetry)
                    rows[local][i] += sign * weight
            branches.append([{i: w for i, w in row.items() if w} for row in rows])
        return branches

    def branch_coefficients(
        self, taps: Sequence[float]
    ) -> tuple[tuple[float, ...], ...]:
        """
        Evaluate the full implemented subfilters from causal prototype taps.

        Parameters
        ----------
        taps : :class:`~collections.abc.Sequence` of :class:`float`
            Physical taps, including gain and symmetry copies.

        Returns
        -------
        :class:`tuple`
            Branch impulse responses, including structural delays.
        """

        def evaluate(row: dict[int, int | Fraction]) -> float:
            value = sum(w * taps[i] for i, w in row.items())
            return float(value) if isinstance(value, Fraction) else value

        return tuple(
            tuple(evaluate(row) for row in rows)
            for rows in self._rows(len(taps), Symmetry.NONE)
        )

    def phase_design(
        self,
        prototype: FIRCoefficients,
        *,
        independent_quotients: bool = True,
        response_symmetry: _LinearSymmetry | None = None,
        branch_banks: Mapping[int, FIRTapMap] | None = None,
    ) -> FastFIRDesign:
        """
        Design implemented subfilters and expose every output-phase response.

        Parameters
        ----------
        prototype : :class:`~fird.joint.FIRCoefficients`
            Real prototype bank supplying the coefficient phases.
        independent_quotients : :class:`bool`, default: True
            Give each branch with nonintegral coefficient-phase weights its
            own taps at the prototype precision, retaining structural zeros
            and symmetry. False retains the exact algebraic quotients.
        response_symmetry : :class:`~fird.symmetry.Symmetry` or {"even", "odd"}, optional
            Require the specified symmetry of every serial kernel on its common
            lag axis using linear equalities. This allows signed linear-phase
            masks independently of the branch grids and quotient setting.
            Omit to use only symmetry already implied by the wiring.
        branch_banks : :class:`~collections.abc.Mapping`, optional
            Map a zero-based branch number to a :class:`~fird.joint.FIRTapMap`
            or :class:`~fird.joint.FIRCoefficients` to replace its complete
            implemented tap sequence (including delays). Use a separate bank
            to choose its length, symmetry, physical bounds and precision.

        Returns
        -------
        :class:`FastFIRDesign`
            Shared branch and phase views for single-rate joint design.
        """
        if self.up != 1 or self.down != 1:
            raise ValueError("output-phase design requires a single-rate fast FIR")
        if (
            not isinstance(prototype, FIRCoefficients)
            or prototype.coefficient_domain is not CoefficientDomain.REAL
        ):
            raise ValueError("phase design requires a real prototype bank")
        overrides = {} if branch_banks is None else dict(branch_banks)
        if any(b not in range(len(self.branches)) for b in overrides):
            raise ValueError("branch bank index outside the algorithm")
        self.verify(len(prototype), prototype.symmetry)
        rows = self._rows(len(prototype), Symmetry.NONE)
        folded = self._rows(len(prototype), prototype.symmetry)
        branches = []
        for b, (_, expression) in enumerate(self.branches):
            if b in overrides:
                taps = overrides[b]
                if not isinstance(taps, FIRTapMap):
                    raise TypeError("branch banks must be FIR tap maps")
            elif independent_quotients and any(
                w.denominator != 1
                for w in _expand(expression, self.parallelism).values()
            ):
                lo, hi, kind = _shape(folded[b])
                local = [0] * max(1, len(folded[b]))
                if hi > lo:
                    bank = FIRCoefficients(
                        hi - lo - 1,
                        symmetry=kind,
                        fractional_bits=prototype.fractional_bits,
                    )
                    for k in range(lo, hi):
                        if folded[b][k]:
                            local[k] = bank[k - lo]
                taps = FIRTapMap(local)
            else:
                taps = FIRTapMap(
                    [
                        _weighted_tap((w, prototype[i]) for i, w in row.items())
                        for row in rows[b]
                    ]
                    or [0]
                )
            view = FIRView(taps, allow_asymmetric=True)
            if view.coefficient_domain is not CoefficientDomain.REAL:
                raise ValueError("phase design requires real branch banks")
            branches.append(view)

        # Freeze the output phase r. A path from input port s through d
        # block delays contributes at serial lag p*d + r - s.
        p = self.parallelism
        inputs = [_expand(signal, p) for signal, _ in self.branches]
        kernels = []
        for r, output in enumerate(self.outputs):
            paths = {}
            for (b, post), w in _expand(output, len(branches)).items():
                for (s, pre), a in inputs[b].items():
                    for k, tap in enumerate(branches[b].coefficients):
                        lag = p * (pre + k + post) + r - s
                        paths.setdefault(lag, []).append((w * a, tap))
            kernel = {lag: _weighted_tap(terms) for lag, terms in paths.items()}
            kernels.append({lag: tap for lag, tap in kernel.items() if tap.terms})
        first = min((min(kernel, default=0) for kernel in kernels), default=0)
        delay = -min(0, first)
        last = max(len(prototype) - 1, *(max(kernel, default=0) for kernel in kernels))
        responses = tuple(
            FIRView(
                [kernel.get(n, 0) for n in range(-delay, last + 1)],
                allow_asymmetric=True,
                required_symmetry=response_symmetry,
            )
            for kernel in kernels
        )
        return FastFIRDesign(tuple(branches), responses, delay)

    def multiplier_groups(
        self,
        length: int,
        symmetry: _RealSymmetry = Symmetry.EVEN,
        *,
        form: Literal["direct", "transposed"] = "direct",
        fold: bool = True,
    ) -> tuple[tuple[tuple[int, int], ...], ...]:
        """
        Group multiplier sites driven by identical signals in exact arithmetic.

        Parameters
        ----------
        length : :class:`int`
            Prototype length.
        symmetry : :class:`~fird.symmetry.Symmetry` or {"even", "odd", "none"}
            Prototype tap symmetry.
        form : {"direct", "transposed"}
            Direct form delays the input; transposed form delays partial sums.
        fold : :class:`bool`
            Fold known mirror pairs using pre-addition in direct form or
            product fan-out in transposed form.

        Returns
        -------
        :class:`tuple`
            Groups of branch and local tap index pairs. Membership permits
            shared multiplication logic but does not assert an MCM adder cost.
        """
        if form not in ("direct", "transposed"):
            raise ValueError("unknown subfilter form")
        symmetry = _real_symmetry(symmetry)
        if length < 1:
            raise ValueError("invalid prototype length")
        groups = {}
        for b, rows in enumerate(self._rows(length, symmetry)):
            signal = _expand(self.branches[b][0], len(self.input_phases))
            lo, hi, kind = _shape(rows)
            folded = fold and kind in (Symmetry.EVEN, Symmetry.ODD)
            for k in range(lo, (lo + hi + 1) // 2 if folded else hi):
                if not rows[k]:
                    continue
                mirror = lo + hi - 1 - k
                key = Counter()
                for (i, d), w in signal.items():
                    key[i, d + (k if form == "direct" else 0)] += w
                    if form == "direct" and folded and mirror != k:
                        key[i, d + mirror] += w if kind is Symmetry.EVEN else -w
                groups.setdefault(
                    tuple(sorted((i, v) for i, v in key.items() if v)), []
                ).append((b, k))
        return tuple(tuple(sites) for sites in groups.values())

    def branch_symmetries(
        self, length: int, symmetry: _RealSymmetry = Symmetry.EVEN
    ) -> tuple[Symmetry, ...]:
        """
        Identify guaranteed symmetry after removing structural end zeros.

        Parameters
        ----------
        length : :class:`int`
            Number of causal prototype taps.
        symmetry : :class:`~fird.symmetry.Symmetry` or {"even", "odd", "none"}
            Prototype tap symmetry.

        Returns
        -------
        :class:`tuple`
            One :class:`~fird.symmetry.Symmetry` member per branch, including identically zero branches.
        """
        if length < 1:
            raise ValueError("invalid prototype length or symmetry")
        return tuple(
            _shape(rows)[2] for rows in self._rows(length, _real_symmetry(symmetry))
        )


def _weighted_tap(terms: Iterable[tuple[int | Fraction, _Tap]]) -> _Tap:
    # Cancel rational paths exactly before deciding support, symmetry and
    # fixed-point precision. Only the eventual solver coefficients are floats.
    weights = Counter()
    for scale, tap in terms:
        for bank, i, imag, w in tap.terms:
            weights[bank, i, imag] += scale * Fraction(w)
    return _Tap(
        tuple(
            (bank, i, imag, w)
            for (bank, i, imag), w in sorted(
                weights.items(), key=lambda item: (id(item[0][0]), *item[0][1:])
            )
            if w
        )
    )


@dataclass(frozen=True, init=False)
class FastFIRAnalysis:  # numpydoc ignore=PR02
    """
    Classify the solved serial responses, independently of design permissions.

    Parameters
    ----------
    phase_groups : :class:`tuple` of :class:`tuple`
        Output phases with identical kernels on the common serial lag axis.
    symmetries : :class:`tuple` of :class:`~fird.symmetry.Symmetry`
        One of {"even", "odd", "none", "zero"} per output phase, after
        removing end zeros.
    """

    phase_groups: tuple[tuple[int, ...], ...]
    symmetries: tuple[Symmetry, ...]

    def __init__(
        self,
        phase_groups: tuple[tuple[int, ...], ...],
        symmetries: tuple[_RealSymmetry | Literal["zero"], ...],
    ) -> None:
        kinds = tuple(Symmetry(kind) for kind in symmetries)
        if any(kind in (Symmetry.ALTERNATING, Symmetry.CONJUGATE) for kind in kinds):
            raise ValueError("invalid fast FIR phase symmetry")
        object.__setattr__(self, "phase_groups", phase_groups)
        object.__setattr__(self, "symmetries", kinds)

    @property
    def is_time_invariant(self) -> bool:
        """Whether all output phases implement one serial convolution."""
        return len(self.phase_groups) == 1


@dataclass(frozen=True)
class FastFIRDesign:  # numpydoc ignore=PR02
    """
    Represent a fast FIR by its implemented branches and parallel phase filters.

    Parameters
    ----------
    branches : :class:`tuple` of :class:`~fird.joint.FIRView`
        Implemented subfilters in algorithm order, at the block rate.
    responses : :class:`tuple` of :class:`~fird.joint.FIRView`
        Full-rate filters indexed by output phase, on a common lag axis.
    delay : :class:`int`
        Common serial delay added to the views to represent negative lags.
        Include it in a complex response target; it does not change magnitude.
    """

    branches: tuple[FIRView, ...]
    responses: tuple[FIRView, ...]
    delay: int

    def designer(
        self,
        constraints: Constraint | Sequence[Constraint],
        *,
        objective: Objective | None = None,
        time_invariant: bool = False,
    ) -> JointFIRDesigner:
        """
        Apply the same specification to every phase in one design problem.

        Parameters
        ----------
        constraints : :class:`~fird.constraint.Constraint` or :class:`~collections.abc.Sequence`
            Unbound specifications applied separately to each full-rate response.
        objective : :class:`~fird.objective.Objective`, optional
            Joint objective already bound to the branches, responses or their banks.
            Omit to find any feasible implementation.
        time_invariant : :class:`bool`, default: False
            Require equality of every impulse-response tap across phases,
            not merely agreement at the sampled frequencies.

        Returns
        -------
        :class:`~fird.joint.JointFIRDesigner`
            Model with names ``branch_0``, ``phase_0``, etc. Solve and check
            termination before reading implemented taps or phase responses.
        """
        specs = (
            (constraints,)
            if isinstance(constraints, Constraint)
            else tuple(constraints)
        )
        filters = {f"branch_{i}": branch for i, branch in enumerate(self.branches)}
        filters.update({f"phase_{r}": view for r, view in enumerate(self.responses)})
        design = JointFIRDesigner(
            filters,
            objective,
            [view.constraint(spec) for view in self.responses for spec in specs],
        )
        if time_invariant:
            reference = self.responses[0].coefficients
            for view in self.responses[1:]:
                for a, b in zip(view.coefficients, reference, strict=True):
                    difference = a - b
                    if difference.terms:
                        design.problem.tap_map.links.add(
                            design._tap_expression(difference) == 0
                        )
        return design

    def analyze(
        self, designer: JointFIRDesigner, *, atol: float = 0
    ) -> FastFIRAnalysis:
        """
        Compare implemented phase kernels and classify their tap symmetries.

        Parameters
        ----------
        designer : :class:`~fird.joint.JointFIRDesigner`
            Successfully solved model containing these output-phase views.
        atol : :class:`float`, default: 0
            Absolute tap tolerance, in physical units. Zero compares the
            represented coefficients exactly; a nonzero value is useful for
            continuous solves. Each phase is compared to the first in a group.

        Returns
        -------
        :class:`FastFIRAnalysis`
            Distinct phase groups and per-phase symmetry. Group comparisons
            retain all delays, including end zeros.
        """
        if not isfinite(atol) or atol < 0:
            raise ValueError("atol must be finite and nonnegative")
        if any(
            designer.filters.get(f"phase_{r}") is not view
            for r, view in enumerate(self.responses)
        ):
            raise ValueError("designer does not contain these phase views")
        # Use the solved independent values, not the floating-point solver's
        # auxiliary view variables. Rational paths can cancel at the solution.
        values = {bank: designer.get_coefficients(bank) for bank in designer.banks}
        kernels = []
        groups: list[list[int]] = []
        symmetries = []
        for r, view in enumerate(self.responses):
            taps = [
                sum(
                    Fraction(w) * Fraction(float(values[bank][i]))
                    for bank, i, _, w in tap.terms
                )
                for tap in view.coefficients
            ]
            for group in groups:
                if all(
                    abs(a - b) <= atol
                    for a, b in zip(taps, kernels[group[0]], strict=True)
                ):
                    group.append(r)
                    break
            else:
                groups.append([r])
            kernels.append(taps)
            active = [k for k, tap in enumerate(taps) if abs(tap) > atol]
            if not active:
                symmetries.append(Symmetry.ZERO)
                continue
            support = taps[active[0] : active[-1] + 1]
            pairs = list(zip(support, reversed(support), strict=True))
            if all(abs(a - b) <= atol for a, b in pairs):
                symmetries.append(Symmetry.EVEN)
            elif all(abs(a + b) <= atol for a, b in pairs):
                symmetries.append(Symmetry.ODD)
            else:
                symmetries.append(Symmetry.NONE)
        return FastFIRAnalysis(
            tuple(tuple(group) for group in groups), tuple(symmetries)
        )


def _independent(n: int, length: int, symmetry: Symmetry) -> tuple[int, int]:
    if symmetry is Symmetry.NONE:
        return n, 1
    offset = 2 * n - length + 1
    sign = (offset > 0) - (offset < 0) if symmetry is Symmetry.ODD else 1
    return abs(offset) // 2, sign


def _shape(rows: list[dict[int, int | Fraction]]) -> tuple[int, int, Symmetry]:
    active = [k for k, row in enumerate(rows) if row]
    if not active:
        return 0, 0, Symmetry.ZERO
    lo, hi = active[0], active[-1] + 1
    support = rows[lo:hi]
    if support == support[::-1]:
        return lo, hi, Symmetry.EVEN
    if support == [{i: -v for i, v in row.items()} for row in reversed(support)]:
        return lo, hi, Symmetry.ODD
    return lo, hi, Symmetry.NONE


def _integer_row(row: dict[int, int | Fraction]) -> tuple[dict[int, int], int]:
    # Clear denominators before building solver expressions. The resulting
    # integer numerator lives on a grid finer than the prototype by this factor.
    denominator = lcm(*(w.denominator for w in row.values()))
    return {i: int(w * denominator) for i, w in row.items()}, denominator


def ffa2(variant: Literal["+", "-"] = "+") -> FastFIR:
    """
    Construct a two-parallel fast FIR algorithm.

    Parameters
    ----------
    variant : {"+", "-"}, default: "+"
        Sum or difference architecture, respectively equations (5) and (6)
        of :ref:`ref-gustafsson-wanhammar2004-polyphase`.

    Returns
    -------
    :class:`FastFIR`
        Even, odd and combined branches with causal output recombination.
    """
    even, odd = phases(2)
    a, b, combined = phases(3)
    if variant == "+":
        mix = even + odd
        output = combined - a - b
    elif variant == "-":
        mix = even - odd
        output = a + b - combined
    else:
        raise ValueError("variant must be '+' or '-'")
    return FastFIR(
        2,
        ((even, even), (odd, odd), (mix, mix)),
        (a + b.delay(), output),
    )


def ffa3() -> FastFIR:
    """
    Construct the six-branch three-parallel fast FIR algorithm.

    Equation (9.8) of :ref:`ref-parhi1999-parallel` shares three intermediate
    differences between the output phases.

    Returns
    -------
    :class:`FastFIR`
        Three input additions and seven output additions or subtractions.
    """
    x0, x1, x2 = phases(3)
    x01 = x0 + x1
    mixes = (x0, x1, x2, x01, x1 + x2, x01 + x2)
    a, b, c, ab, bc, total = phases(6)
    low = ab - b
    high = bc - b
    ends = a - c.delay()
    return FastFIR(
        3,
        tuple((mix, mix) for mix in mixes),
        (ends + high.delay(), low - ends, total - low - high),
    )


def cook_toom3() -> FastFIR:
    r"""
    Construct a five-subfilter, three-parallel Cook--Toom FIR.

    The evaluation/interpolation construction of :ref:`ref-brent-zimmermann-mca`
    uses points :math:`0,1,-1,-2,\infty` here. Both factors of three in
    the interpolation denominators are absorbed into the coefficient
    expressions; the remaining divisions by two are signal scalings.

    Returns
    -------
    :class:`FastFIR`
        Branches in evaluation-point order. The second branch implements
        :math:`\frac{E_0+E_1+E_2}{3}`.
    """
    x0, x1, x2 = phases(3)
    ends = x0 + x2
    plus, minus = ends + x1, ends - x1
    minus_two = x0 - 2 * x1 + 4 * x2
    a, b, c, d, e = phases(5)
    # Recover the middle three coefficients of the degree-four product.
    # a, 3*b, c, 3*d and e are its five unscaled evaluations.
    shared = (a + d) / 2 - 2 * e
    c1 = shared + b - c
    c2 = (3 * b + c) / 2 - a - e
    c3 = (b + c) / 2 - shared
    return FastFIR(
        3,
        (
            (x0, x0),
            (plus, plus / 3),
            (minus, minus),
            (minus_two, minus_two / 3),
            (x2, x2),
        ),
        (a + c3.delay(), c1 + e.delay(), c2),
    )


class FastFIRBoundSolver(_CoefficientBoundSolver):
    """
    Optimize implemented branch endpoints over a bounded fixed-point FIR model.

    Parameters
    ----------
    algorithm : :class:`FastFIR`
        Algorithm whose branch tap intervals are required.
    prototype : :class:`~fird.bound.BoundSolver`
        Successfully solved real prototype bounder. Its tap intervals and
        response constraints are retained on an independent copy of the model.
    """

    def __init__(self, algorithm: FastFIR, prototype: BoundSolver) -> None:

        if (
            prototype.coefficient_domain is not CoefficientDomain.REAL
            or not prototype.problem.FilterTap[0].is_integer()
        ):
            raise ValueError("branch endpoint solves require a fixed-point real FIR")
        problem = prototype.problem.clone()
        scale = prototype._scales[0]
        self.bits = scale.bit_length() - 1
        lower, upper = prototype.get_bounds()
        for var, lb, ub in zip(problem.FilterTap.values(), lower, upper, strict=True):
            var.setlb(round(lb * scale))
            var.setub(round(ub * scale))
        self.algorithm = algorithm
        self.length = len(problem._fir_response[0])
        self.symmetry = problem._fir_symmetry
        algorithm.verify(self.length, self.symmetry)
        rows = algorithm._rows(self.length, self.symmetry)
        problem.BranchEndpoint = pyo.Var(pyo.Any, domain=pyo.Integers, dense=False)
        self._keys = []
        scales = []
        for b, branch in enumerate(rows):
            for k, row in enumerate(branch):
                var = problem.BranchEndpoint[b, k]
                weights, denominator = _integer_row(row)
                problem.constraints.add(
                    var
                    == pyo.quicksum(
                        w * problem.FilterTap[i] for i, w in weights.items()
                    )
                )
                self._keys.append((b, k))
                scales.append(scale * denominator)
        super().__init__(problem, list(problem.BranchEndpoint.values()), scales)

    def get_bounds(self) -> dict[tuple[int, int], tuple[float, float]]:
        """
        Return optimized endpoints in physical coefficient units.

        Returns
        -------
        :class:`dict`
            Lower and upper bounds indexed by branch and local tap.
        """
        lower, upper = self._bounds()
        return dict(zip(self._keys, zip(lower, upper, strict=True), strict=True))


class FastFIRObjective(Objective):
    """
    Minimize folded or unfolded implemented branch cost for a real FIR.

    Parameters
    ----------
    algorithm : :class:`FastFIR`
        Algorithm to verify and optimize.
    metric : {"spt", "nonzeros"}
        Count CSD digits or nonzero implemented tap sites.
    fold : :class:`bool`
        Count each structurally symmetric or antisymmetric pair once.
    branch_bounds : :class:`FastFIRBoundSolver`, optional
        Solved endpoints for the same feasible prototype design.
    """

    _supports_adaptive_gain = True
    _supports_complex_response = True

    def __init__(
        self,
        algorithm: FastFIR,
        metric: Literal["spt", "nonzeros"] = "spt",
        *,
        fold: bool = True,
        branch_bounds: FastFIRBoundSolver | None = None,
    ) -> None:

        if metric not in ("spt", "nonzeros"):
            raise ValueError("unknown branch cost")
        self.algorithm = algorithm
        self.metric = metric
        self.fold = fold
        self.branch_bounds = branch_bounds

    def expression(
        self,
        problem: pyo.ConcreteModel,
        coefficients: pyo.Var,
        *,
        fractional_bits: int | None = None,
        **kwargs: object,
    ) -> NumericValue:
        """
        Build branch variables bounded by the physical FIR coefficient box.

        Parameters
        ----------
        problem : :class:`~pyomo.core.base.PyomoModel.ConcreteModel`
            FIR design model.
        coefficients : :class:`~pyomo.core.base.var.Var`
            Independent FIR variables with finite bounds.
        fractional_bits : :class:`int`, optional
            Common fixed-point precision; required for SPT.
        **kwargs : :class:`object`
            Additional designer context.

        Returns
        -------
        :class:`~pyomo.core.expr.numeric_expr.NumericValue`
            Total branch cost, excluding pre- and post-processing.
        """
        if hasattr(problem, "FilterTapImag") or not hasattr(problem, "_fir_response"):
            raise ValueError("FastFIRObjective requires a real FIR designer")
        if self.metric == "spt" and fractional_bits is None:
            raise ValueError("SPT requires fixed-point branch coefficients")
        self.algorithm.verify(len(problem._fir_response[0]), problem._fir_symmetry)
        endpoints = {}
        if self.branch_bounds is not None:
            bounded = self.branch_bounds
            if (bounded.algorithm, bounded.length, bounded.symmetry, bounded.bits) != (
                self.algorithm,
                len(problem._fir_response[0]),
                problem._fir_symmetry,
                fractional_bits,
            ):
                raise ValueError("branch bounds do not match prototype or algorithm")
            endpoints = bounded.get_bounds()
        block = pyo.Block(concrete=True)
        problem.add_component(unique_component_name(problem, "FastFIR"), block)
        block.constraints = pyo.ConstraintList()
        block.tap = pyo.Var(
            pyo.Any,
            domain=pyo.Reals if fractional_bits is None else pyo.Integers,
            dense=False,
        )
        block.used = pyo.Var(pyo.Any, domain=pyo.Binary, dense=False)
        entries = []
        cost = []
        for branch, rows in enumerate(
            self.algorithm._rows(len(problem._fir_response[0]), problem._fir_symmetry)
        ):
            lo, hi, kind = _shape(rows)
            if self.fold and kind in (Symmetry.EVEN, Symmetry.ODD):
                hi = (lo + hi + 1) // 2
            for k in range(lo, hi):
                if not rows[k]:
                    continue
                key = branch, k
                var = block.tap[key]
                weights, denominator = _integer_row(rows[k])
                lower = upper = 0
                terms = []
                for i, w in weights.items():
                    tap = coefficients[i]
                    lb, ub = (tap.value, tap.value) if tap.fixed else tap.bounds
                    if lb is None or ub is None:
                        raise ValueError("finite prototype coefficient bounds required")
                    lower += min(w * lb, w * ub)
                    upper += max(w * lb, w * ub)
                    terms.append(w * tap)
                if key in endpoints:
                    low, high = endpoints[key]
                    scale = 2**fractional_bits * denominator
                    lower = max(lower, round(low * scale))
                    upper = min(upper, round(high * scale))
                    if lower > upper:
                        raise ValueError("inconsistent prototype and branch bounds")
                # Binary SPT can absorb powers of two as shifts. Any odd
                # denominator must divide the numerator exactly.
                divisor = 1
                if self.metric == "spt":
                    binary_scale = denominator & -denominator
                    divisor = denominator // binary_scale
                    if divisor != 1:
                        lower = -(-ceil(lower) // divisor)
                        upper = floor(upper) // divisor
                        if lower > upper:
                            raise ValueError(
                                "branch tap cannot be represented with binary SPT digits"
                            )
                    entries.append(
                        (key, var, fractional_bits + binary_scale.bit_length() - 1)
                    )
                var.setlb(lower)
                var.setub(upper)
                if lower == upper:
                    var.fix(lower)
                block.constraints.add(divisor * var == pyo.quicksum(terms))
                if self.metric != "spt":
                    used = block.used[key]
                    block.constraints.add(var >= lower * used)
                    block.constraints.add(var <= upper * used)
                    cost.append(used)
        if self.metric == "spt":
            cost = _spt_terms(block, entries)
        return pyo.quicksum(cost)
