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


def expression_graph(expression: FIRExpression) -> Digraph:
    """
    Build a signal-flow graph, sharing filters driven by the same signal.

    Parameters
    ----------
    expression : :class:`~fird.expression.FIRExpression`
        Root of the interconnection to draw.
    """
    graph = Digraph("FIRExpression", graph_attr={"rankdir": "LR"})
    node, draw = _blocks(graph)
    source = node("Input", shape="plaintext")
    target = draw(expression, source)
    graph.edge(target, node("Output", shape="plaintext"))
    return graph


def _blocks(graph: Digraph) -> tuple[Callable[..., str], Callable[..., str]]:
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
        graph.edge(source, target)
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
                graph.edge(left, total)
                if expr.kind == "subtract":
                    graph.edge(right, total, headlabel=_MINUS)
                else:
                    graph.edge(right, total)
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


def multirate_graph(output: "_Flow") -> Digraph:
    """
    Draw shared signal paths and expand embedded single-rate FIR stages.

    Parameters
    ----------
    output : _Flow
        Output node of the multirate path to draw.
    """
    graph = Digraph("MultirateSignal", graph_attr={"rankdir": "LR"})
    node, draw_stage = _blocks(graph)

    @cache
    def draw(flow: "_Flow") -> str:
        if isinstance(flow.operation, FIRExpression):
            return draw_stage(flow.operation, draw(flow.inputs[0]))
        target = node(
            flow.operation, shape="circle" if flow.operation == "+" else "box"
        )
        for source in flow.inputs:
            graph.edge(draw(source), target, label=str(source.rate))
        return target

    graph.edge(draw(output), node("Output", shape="plaintext"), label=str(output.rate))
    return graph
