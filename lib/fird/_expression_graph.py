"""Optional Graphviz signal-flow rendering for FIR expressions."""

from collections.abc import Callable, Generator
from functools import cache
from html import escape
from typing import TYPE_CHECKING, TypeVar

from graphviz import Digraph

from fird.expression import FIRDelay, FIRExpression, _Operation
from fird.fastfir import _NodeOp
from fird.joint import FIRView

if TYPE_CHECKING:
    from fird.fastfir import FastFIR, _Node
    from fird.multirate import _Flow

_MINUS = "\N{MINUS SIGN}"
_TIMES = "\N{MULTIPLICATION SIGN}"
_Key = TypeVar("_Key")
_Stage = tuple[FIRExpression, str, int]


def _iterative_draw(
    render: Callable[[_Key], Generator[_Key, str, str]],
) -> Callable[[_Key], str]:
    # Each renderer yields the next block it needs and resumes with its output.
    # Keeping suspended renderers here avoids a Python call frame per stage.
    outputs: dict[_Key, str] = {}

    def draw(root: _Key) -> str:
        if root in outputs:
            return outputs[root]
        stack = [(root, render(root))]
        result = None
        while stack:
            key, frame = stack[-1]
            try:
                child = next(frame) if result is None else frame.send(result)
            except StopIteration as done:
                outputs[key] = result = done.value
                stack.pop()
            else:
                result = outputs.get(child)
                if result is None:
                    stack.append((child, render(child)))
        return outputs[root]

    return draw


def _connections(
    graph: Digraph, fanout_nodes: bool
) -> tuple[Callable[..., None], Callable[[], None]]:
    outgoing = {}

    def edge(source: str, target: str, **attributes: str) -> None:
        outgoing.setdefault(source, []).append((target, attributes))

    def finish() -> None:
        for source, connections in outgoing.items():
            tail = source
            if fanout_nodes and len(connections) > 1:
                tail = f"{source}_fanout"
                graph.node(tail, shape="point", width="0.06")
                graph.edge(source, tail, arrowhead="none")
            for target, attributes in connections:
                graph.edge(tail, target, **attributes)

    return edge, finish


def expression_graph(expression: FIRExpression, fanout_nodes: bool) -> Digraph:
    """
    Build a signal-flow graph, sharing filters driven by the same signal.

    Parameters
    ----------
    expression : :class:`~fird.expression.FIRExpression`
        Root of the interconnection to draw.
    fanout_nodes : :class:`bool`
        Draw junction points for shared signals.
    """
    graph = Digraph("FIRExpression", graph_attr={"rankdir": "LR"})
    edge, finish = _connections(graph, fanout_nodes)
    node, draw = _blocks(graph, edge)
    source = node("Input", shape="plaintext")
    target = draw(expression, source)
    edge(target, node("Output", shape="plaintext"))
    finish()
    return graph


def _symbol_label(symbol: str, index: int, name: str | None) -> str:
    if name is None:
        subscript = str(index)
    elif "_" in name:
        symbol, subscript = name.split("_", 1)
    elif len(name) == 1 and name.isupper():
        return escape(name)
    else:
        subscript = name
    return f"{escape(symbol)}<SUB>{escape(subscript)}</SUB>"


def _blocks(
    graph: Digraph, edge: Callable[..., None]
) -> tuple[Callable[..., str], Callable[..., str]]:
    graph.attr("node", shape="box", fontname="sans-serif")
    graph.attr("edge", fontname="sans-serif")
    filters = {}
    multipliers = {}
    count = 0

    def node(label: str, **attributes: str) -> str:
        nonlocal count
        name = f"n{count}"
        count += 1
        graph.node(name, label, **attributes)
        return name

    def block(source: str, label: str) -> str:
        target = node(label)
        edge(source, target)
        return target

    @_iterative_draw
    def draw_stage(stage: _Stage) -> Generator[_Stage, str, str]:
        expr, source, factor = stage
        if isinstance(expr, _Operation):
            first = expr.inputs[0]
            if expr.kind == "cascade":
                intermediate = yield first, source, factor
                return (yield expr.inputs[1], intermediate, factor)
            if expr.kind in ("add", "subtract"):
                left = yield first, source, factor
                right = yield expr.inputs[1], source, factor
                total = node("+", shape="circle", width="0.35", fixedsize="true")
                edge(left, total)
                if expr.kind == "subtract":
                    edge(right, total, headlabel=_MINUS)
                else:
                    edge(right, total)
                return total
            if expr.kind == "upsample":
                return (yield first, source, factor * int(expr.argument))
            if expr.kind == "delay":
                delayed = block(
                    source, f"<z<SUP>{_MINUS}{factor * int(expr.argument)}</SUP>>"
                )
                return (yield first, delayed, factor)
            upstream = yield first, source, factor
            return block(upstream, f"{_TIMES} {expr.argument:g}")
        if isinstance(expr, FIRDelay):
            label = f"z<SUP>{_MINUS}{expr.samples * factor}</SUP>"
            if expr.gain != 1:
                label += f"<BR/>{_TIMES} {expr.gain:g}"
        else:
            scalar = expr._layout()[0] == 1
            indices = multipliers if scalar else filters
            index = indices.setdefault(expr, len(indices) + 1)
            symbol = "c" if scalar else "H"
            name = expr.name if isinstance(expr, FIRView) else None
            label = _symbol_label(symbol, index, name)
            if not scalar:
                argument = "z" if factor == 1 else f"z<SUP>{factor}</SUP>"
                label += f"({argument})"
        return block(source, f"<{label}>")

    def draw(expr: FIRExpression, source: str) -> str:
        return draw_stage((expr, source, 1))

    return node, draw


def fastfir_graph(algorithm: "FastFIR", fanout_nodes: bool) -> Digraph:
    """
    Draw each branch filter once, with its coefficient expression as its label.

    Parameters
    ----------
    algorithm : :class:`~fird.fastfir.FastFIR`
        Parallel algorithm to draw.
    fanout_nodes : :class:`bool`
        Draw junction points for shared signals.
    """
    graph = Digraph("FastFIR", graph_attr={"rankdir": "LR"})
    edge, finish = _connections(graph, fanout_nodes)
    node, _ = _blocks(graph, edge)

    def taps(
        expr: "_Node", *, group_sum: bool = False, subtracted: bool = False
    ) -> str:
        if expr.op == _NodeOp.ZERO:
            return "0"
        if expr.op == _NodeOp.SOURCE:
            return f"E<SUB>{expr.args[0]}</SUB>(z)"
        if expr.op == _NodeOp.DELAY:
            child = expr.args[0]
            # Make the product explicit before a (possibly negative) scale factor.
            separator = " &#215; " if child.op == _NodeOp.SCALE else " "
            return f"z<SUP>{_MINUS}1</SUP>{separator}{taps(child, group_sum=True)}"
        if expr.op == _NodeOp.SCALE:
            return f"{expr.factor} &#215; {taps(expr.args[0], group_sum=True)}"
        left, right = expr.args
        # The caller emits the first term's sign. Carry it through the sum,
        # reversing it only on the right of a subtraction.
        subtract_right = subtracted != (expr.op == _NodeOp.SUBTRACT)
        symbol = "-" if subtract_right else "+"
        lhs = taps(left, subtracted=subtracted)
        rhs = taps(right, subtracted=subtract_right)
        label = f"{lhs} {symbol} {rhs}"
        return f"({label})" if group_sum else label

    @cache
    def draw(expr: "_Node", sources: tuple[str, ...]) -> str:
        if expr.op == _NodeOp.ZERO:
            return node("0", shape="plaintext")
        if expr.op == _NodeOp.SOURCE:
            return sources[expr.args[0]]
        if expr.op in (_NodeOp.DELAY, _NodeOp.SCALE):
            label = (
                f"<z<SUP>{_MINUS}1</SUP>>"
                if expr.op == _NodeOp.DELAY
                else f"{_TIMES}{expr.factor}"
            )
            target = node(label)
            edge(draw(expr.args[0], sources), target)
        else:
            target = node("+", shape="circle", width="0.35", fixedsize="true")
            left, right = expr.args
            edge(draw(left, sources), target)
            edge(
                draw(right, sources),
                target,
                headlabel=_MINUS if expr.op == _NodeOp.SUBTRACT else "",
            )
        return target

    inputs = tuple(node(f"x{i}", shape="plaintext") for i in algorithm.input_phases)
    branches = []
    for signal, coefficients in algorithm.branches:
        branch = node(f"<{taps(coefficients)}>")
        edge(draw(signal, inputs), branch)
        branches.append(branch)
    sources = tuple(branches)
    for i, output in zip(algorithm.output_phases, algorithm.outputs, strict=True):
        edge(draw(output, sources), node(f"y{i}", shape="plaintext"))
    finish()
    return graph


def multirate_graph(output: "_Flow", fanout_nodes: bool) -> Digraph:
    """
    Draw shared signal paths and expand embedded single-rate FIR stages.

    Parameters
    ----------
    output : _Flow
        Output node of the multirate path to draw.
    fanout_nodes : :class:`bool`
        Draw junction points for shared signals.
    """
    graph = Digraph("MultirateSignal", graph_attr={"rankdir": "LR"})
    edge, finish = _connections(graph, fanout_nodes)
    node, draw_stage = _blocks(graph, edge)

    @_iterative_draw
    def draw(flow: "_Flow") -> Generator["_Flow", str, str]:
        if isinstance(flow.operation, FIRExpression):
            upstream = yield flow.inputs[0]
            return draw_stage(flow.operation, upstream)
        target = node(
            flow.operation, shape="circle" if flow.operation == "+" else "box"
        )
        for source in flow.inputs:
            upstream = yield source
            edge(upstream, target, label=str(source.rate))
        return target

    edge(draw(output), node("Output", shape="plaintext"), label=str(output.rate))
    finish()
    return graph
