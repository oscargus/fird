"""Optional Graphviz signal-flow rendering for FIR expressions."""

from collections.abc import Callable, Generator
from functools import cache
from typing import TYPE_CHECKING, TypeVar

from graphviz import Digraph

from fird.expression import FIRDelay, FIRExpression, _Operation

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
        elif expr._layout()[0] == 1:
            index = multipliers.setdefault(expr, len(multipliers) + 1)
            label = f"c<SUB>{index}</SUB>"
        else:
            index = filters.setdefault(expr, len(filters) + 1)
            argument = "z" if factor == 1 else f"z<SUP>{factor}</SUP>"
            label = f"H<SUB>{index}</SUB>({argument})"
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

    def taps(expr: "_Node") -> str:
        if expr.op == "source":
            return f"E{expr.args[0]}"
        if expr.op == "D":
            return f"D({taps(expr.args[0])})"
        left, right = expr.args
        return f"({taps(left)} {expr.op} {taps(right)})"

    @cache
    def draw(expr: "_Node", sources: tuple[str, ...]) -> str:
        if expr.op == "source":
            return sources[expr.args[0]]
        if expr.op == "D":
            target = node("D")
            edge(draw(expr.args[0], sources), target)
        else:
            target = node("+", shape="circle", width="0.35", fixedsize="true")
            left, right = expr.args
            edge(draw(left, sources), target)
            edge(
                draw(right, sources), target, headlabel=_MINUS if expr.op == "-" else ""
            )
        return target

    inputs = tuple(
        node(f"x{i}", shape="plaintext") for i in range(algorithm.parallelism)
    )
    branches = []
    for signal, coefficients in algorithm.branches:
        branch = node(taps(coefficients))
        edge(draw(signal, inputs), branch)
        branches.append(branch)
    sources = tuple(branches)
    for i, output in enumerate(algorithm.outputs):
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
