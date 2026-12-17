"""Linear-phase FIR interconnections backed by shared coefficient banks."""

from dataclasses import dataclass, field
from math import isclose, isfinite
from numbers import Real
from typing import TYPE_CHECKING, Literal

from fird.constraint import Constraint
from fird.objective import Objective
from fird.symmetry import Symmetry
from fird.util import _integer

if TYPE_CHECKING:
    from graphviz import Digraph


class _GraphDisplay:
    def to_graphviz(self, *, fanout_nodes: bool = True) -> "Digraph":
        raise NotImplementedError

    def _repr_svg_(self) -> str | None:
        """Return SVG for rich display, or None when Graphviz is unavailable."""
        try:
            graph = self.to_graphviz()
        except ModuleNotFoundError as error:
            if error.name != "graphviz":
                raise
            return None

        from graphviz import ExecutableNotFound  # noqa: PLC0415

        try:
            return graph.pipe(format="svg", encoding="utf-8")
        except ExecutableNotFound:
            return None

    def _repr_html_(self) -> str | None:
        """Return inline SVG for HTML frontends, including Sphinx Gallery."""
        svg = self._repr_svg_()
        if svg is None:
            return None
        # HTML embeds the SVG element without the XML declaration or doctype.
        return svg[svg.index("<svg") :]


class FIRExpression(_GraphDisplay):
    """
    Immutable linear-phase FIR interconnection expression.

    Notes
    -----
    :class:`~fird.joint.FIRView` leaves support the same operations. Multiplication cascades filters;
    addition and subtraction combine branches with a common input. Parallel
    branches must have equal group delay, normalization gain, and symmetry.
    Scalar multiplication changes physical taps and multiplies normalization
    gain by the scalar's magnitude (zero retains the input gain).
    """

    def _layout(self) -> tuple[int, int, Symmetry, float]:
        raise NotImplementedError

    def to_graphviz(self, *, fanout_nodes: bool = True) -> "Digraph":
        """
        Build a left-to-right signal-flow diagram of this expression.

        Parameters
        ----------
        fanout_nodes : :class:`bool`, optional
            Draw a point where a signal feeds multiple inputs (default).

        Returns
        -------
        :class:`~graphviz.Digraph`
            Editable graph, suitable for display or export with ``render``.

        Notes
        -----
        Requires the optional ``graphviz`` Python package. Rendering also
        requires the Graphviz ``dot`` executable. SVG rich display uses this
        graph automatically in compatible IPython frontends.

        The same view shares a block when its input and interpolation match.
        Coefficient interpolation changes filter arguments and delays; it does
        not represent signal-rate conversion. Layout is intended for small
        interconnections and may become crowded for large expressions.
        """
        from fird._expression_graph import expression_graph  # noqa: PLC0415

        return expression_graph(self, fanout_nodes)

    @property
    def group_delay(self) -> float:
        """Structural group delay in samples, including explicit delays."""
        length, offset, _, _ = self._layout()
        return (length - 1) / 2 + offset

    @property
    def normalization_gain(self) -> float:
        """Return the positive gain used to normalize the composite response."""
        return self._layout()[3]

    def __mul__(self, other: object) -> "FIRExpression":
        """
        Cascade expressions, or apply a finite real physical multiplier.

        Parameters
        ----------
        other : :class:`~fird.expression.FIRExpression` or :class:`~numbers.Real`
            Filter to cascade with this expression, or finite multiplier
            applied to its physical impulse response.
        """
        if isinstance(other, FIRExpression):
            return _Operation("cascade", (self, other))
        if isinstance(other, Real):
            if not isfinite(other):
                raise ValueError("filter scale must be finite")
            return _Operation("scale", (self,), float(other))
        return NotImplemented

    def __rmul__(self, other: object) -> "FIRExpression":
        """
        Apply multiplication with this expression on the right.

        Parameters
        ----------
        other : :class:`~fird.expression.FIRExpression` or :class:`~numbers.Real`
            Filter or finite physical multiplier, handled as in ``__mul__``.
        """
        return self * other

    def __add__(self, other: object) -> "FIRExpression":
        """
        Add delay-, gain-, and symmetry-aligned branches.

        Parameters
        ----------
        other : :class:`~fird.expression.FIRExpression`
            Parallel branch with the same structural delay, normalization
            gain, and symmetry as this expression.
        """
        if not isinstance(other, FIRExpression):
            return NotImplemented
        return _Operation("add", (self, other))

    def __sub__(self, other: object) -> "FIRExpression":
        """
        Subtract delay-, gain-, and symmetry-aligned branches.

        Parameters
        ----------
        other : :class:`~fird.expression.FIRExpression`
            Parallel branch to subtract, with the same structural delay,
            normalization gain, and symmetry as this expression.
        """
        if not isinstance(other, FIRExpression):
            return NotImplemented
        return _Operation("subtract", (self, other))

    def __neg__(self) -> "FIRExpression":
        """Reverse the physical response sign, retaining its gain scale."""
        return -1 * self

    def upsample(self, factor: int) -> "FIRExpression":
        """
        Insert factor minus one zeros between impulse-response taps.

        Parameters
        ----------
        factor : :class:`int`
            Positive coefficient interpolation factor; realizes H(z**factor).

        Returns
        -------
        :class:`~fird.expression.FIRExpression`
            Interpolated filter at the common signal sample rate.
        """
        return _Operation("upsample", (self,), _integer(factor, "factor", 1))

    def delay(self, samples: int) -> "FIRExpression":
        """
        Delay the input to this branch by an integer number of samples.

        Parameters
        ----------
        samples : :class:`int`
            Nonnegative additional delay at the common signal sample rate.

        Returns
        -------
        :class:`~fird.expression.FIRExpression`
            Delayed filter with unchanged normalization gain.
        """
        return _Operation("delay", (self,), _integer(samples, "samples"))

    def objective(self, objective: Objective) -> Objective:
        """
        Bind a response objective to this interconnection.

        Parameters
        ----------
        objective : :class:`~fird.objective.Objective`
            FIR response objective, including weighted or minimax combinations.

        Returns
        -------
        :class:`~fird.objective.Objective`
            Objective for :class:`~fird.joint.JointFIRDesigner`.
        """
        from fird.joint import _BoundObjective  # noqa: PLC0415 -- joint imports expression nodes.

        if not isinstance(objective, Objective):
            raise TypeError("objective must be an Objective")
        return _BoundObjective(self, objective)

    def constraint(self, constraint: Constraint) -> Constraint:
        """
        Bind a response constraint to this interconnection.

        Parameters
        ----------
        constraint : :class:`~fird.constraint.Constraint`
            FIR response constraint.

        Returns
        -------
        :class:`~fird.constraint.Constraint`
            Constraint for :class:`~fird.joint.JointFIRDesigner`.
        """
        from fird.joint import _BoundConstraint  # noqa: PLC0415 -- joint imports expression nodes.

        if not isinstance(constraint, Constraint):
            raise TypeError("constraint must be a Constraint")
        return _BoundConstraint(self, constraint)


@dataclass(frozen=True, eq=False)
class _Operation(FIRExpression):
    kind: Literal["cascade", "add", "subtract", "upsample", "delay", "scale"]
    inputs: tuple[FIRExpression, ...]
    argument: float | int = 0
    _cached_layout: tuple[int, int, Symmetry, float] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_cached_layout", self._compute_layout())

    def _layout(self) -> tuple[int, int, Symmetry, float]:
        return self._cached_layout

    def _compute_layout(self) -> tuple[int, int, Symmetry, float]:
        length, offset, symmetry, gain = self.inputs[0]._layout()
        if self.kind == "cascade":
            n, d, s, g = self.inputs[1]._layout()
            gain *= g
            if not isfinite(gain) or gain <= 0:
                raise ValueError(
                    "combined normalization gain must be finite and positive"
                )
            return (
                length + n - 1,
                offset + d,
                Symmetry.EVEN if symmetry is s else Symmetry.ODD,
                gain,
            )
        if self.kind in ("add", "subtract"):
            n, d, s, g = self.inputs[1]._layout()
            if length - 1 + 2 * offset != n - 1 + 2 * d:
                raise ValueError("parallel branches must have equal group delays")
            if not isclose(gain, g, rel_tol=1e-12, abs_tol=0):
                raise ValueError(
                    "parallel branches must have equal normalization gains"
                )
            if symmetry != s:
                raise ValueError("parallel branches must have matching symmetry")
            return max(length, n), min(offset, d), symmetry, gain
        if self.kind == "upsample":
            factor = int(self.argument)
            return (length - 1) * factor + 1, offset * factor, symmetry, gain
        if self.kind == "delay":
            return length, offset + int(self.argument), symmetry, gain
        gain *= abs(self.argument) if self.argument else 1
        if not isfinite(gain) or gain <= 0:
            raise ValueError("combined normalization gain must be finite and positive")
        return length, offset, symmetry, gain


@dataclass(frozen=True, eq=False, init=False)
class FIRDelay(FIRExpression):
    """
    Fixed pure delay for a complementary or parallel branch.

    Parameters
    ----------
    samples : :class:`int`
        Nonnegative integer delay at the common signal sample rate.
    gain : :class:`float`, default: 1
        Positive physical impulse amplitude and normalization gain.
    """

    samples: int
    gain: float

    def __init__(self, samples: int, *, gain: float = 1) -> None:
        samples = _integer(samples, "samples")
        if not isinstance(gain, Real) or not isfinite(gain) or gain <= 0:
            raise ValueError("gain must be finite and positive")
        object.__setattr__(self, "samples", samples)
        object.__setattr__(self, "gain", float(gain))

    def _layout(self) -> tuple[int, int, Symmetry, float]:
        return 1, self.samples, Symmetry.EVEN, self.gain


@dataclass(frozen=True, eq=False)
class _FixedFIR(FIRExpression):
    taps: tuple[float, ...]

    def __post_init__(self) -> None:
        if not all(map(isfinite, self.taps)):
            raise ValueError("fixed taps must be finite")
        if self.taps != self.taps[::-1] and self.taps != tuple(
            -x for x in reversed(self.taps)
        ):
            raise ValueError("fixed taps must be symmetric or antisymmetric")

    def _layout(self) -> tuple[int, int, Symmetry, float]:
        symmetry = Symmetry.EVEN if self.taps == self.taps[::-1] else Symmetry.ODD
        return len(self.taps), 0, symmetry, 1.0


def _nodes(roots: tuple[FIRExpression, ...]) -> tuple[FIRExpression, ...]:
    """
    Visit each expression once in dependency order, preserving identity.

    Parameters
    ----------
    roots : :class:`tuple` of :class:`~fird.expression.FIRExpression`
        Root expressions whose dependency graphs are traversed together.
    """
    visited = {}
    pending = [(root, False) for root in reversed(roots)]
    while pending:
        node, children_done = pending.pop()
        if node in visited:
            continue
        if isinstance(node, _Operation) and not children_done:
            pending.append((node, True))
            pending.extend((child, False) for child in reversed(node.inputs))
        else:
            visited[node] = None
    return tuple(visited)
