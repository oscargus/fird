"""Optional Graphviz signal-flow rendering for FIR expressions."""

from collections.abc import Callable
from functools import cache
from typing import TYPE_CHECKING

from graphviz import Digraph

from fird.expression import FIRDelay, FIRExpression, _Operation

if TYPE_CHECKING:
    from fird.multirate import _Flow

_MINUS = "\N{MINUS SIGN}"
_TIMES = "\N{MULTIPLICATION SIGN}"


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

    @cache
    def draw(expr: FIRExpression, source: str, factor: int = 1) -> str:
        if isinstance(expr, _Operation):
            first = expr.inputs[0]
            if expr.kind == "cascade":
                return draw(expr.inputs[1], draw(first, source, factor), factor)
            if expr.kind in ("add", "subtract"):
                left = draw(first, source, factor)
                right = draw(expr.inputs[1], source, factor)
                total = node("+", shape="circle", width="0.35", fixedsize="true")
                edge(left, total)
                if expr.kind == "subtract":
                    edge(right, total, headlabel=_MINUS)
                else:
                    edge(right, total)
                return total
            if expr.kind == "upsample":
                return draw(first, source, factor * int(expr.argument))
            if expr.kind == "delay":
                return draw(
                    first,
                    block(
                        source, f"<z<SUP>{_MINUS}{factor * int(expr.argument)}</SUP>>"
                    ),
                    factor,
                )
            return block(draw(first, source, factor), f"{_TIMES} {expr.argument:g}")
        if isinstance(expr, FIRDelay):
            label = f"z<SUP>{_MINUS}{expr.samples * factor}</SUP>"
            if expr.gain != 1:
                label += f"<BR/>{_TIMES} {expr.gain:g}"
        else:
            index = filters.setdefault(expr, len(filters) + 1)
            label = f"H<SUB>{index}</SUB>"
            if expr._layout()[0] > 1:
                argument = "z" if factor == 1 else f"z<SUP>{factor}</SUP>"
                label += f"({argument})"
        return block(source, f"<{label}>")

    return node, draw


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

    @cache
    def draw(flow: "_Flow") -> str:
        if isinstance(flow.operation, FIRExpression):
            return draw_stage(flow.operation, draw(flow.inputs[0]))
        target = node(
            flow.operation, shape="circle" if flow.operation == "+" else "box"
        )
        for source in flow.inputs:
            edge(draw(source), target, label=str(source.rate))
        return target

    edge(draw(output), node("Output", shape="plaintext"), label=str(output.rate))
    finish()
    return graph
