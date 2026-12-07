"""Optional Graphviz signal-flow rendering for FIR expressions."""

from graphviz import Digraph

from fird.expression import FIRDelay, FIRExpression, _Operation

_MINUS = "\N{MINUS SIGN}"
_TIMES = "\N{MULTIPLICATION SIGN}"


def expression_graph(expression: FIRExpression) -> Digraph:
    """
    Build a graph with a separate signal path for each cascade occurrence.

    Parameters
    ----------
    expression : :class:`~fird.expression.FIRExpression`
        Root of the interconnection to draw.
    """
    graph = Digraph("FIRExpression", graph_attr={"rankdir": "LR"})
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

    def draw(expr: FIRExpression, source: str, factor: int = 1) -> str:
        if isinstance(expr, _Operation):
            first = expr.inputs[0]
            if expr.kind == "cascade":
                return draw(expr.inputs[1], draw(first, source, factor), factor)
            if expr.kind in ("add", "subtract"):
                split = node("", shape="point", width="0.06")
                graph.edge(source, split)
                left = draw(first, split, factor)
                right = draw(expr.inputs[1], split, factor)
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
                    block(source, f"z^({_MINUS}{factor * int(expr.argument)})"),
                    factor,
                )
            return block(draw(first, source, factor), f"{_TIMES} {expr.argument:g}")
        if isinstance(expr, FIRDelay):
            label = f"z^({_MINUS}{expr.samples * factor})"
            if expr.gain != 1:
                label += f"\n{_TIMES} {expr.gain:g}"
        else:
            index = filters.setdefault(expr, len(filters) + 1)
            argument = "z" if factor == 1 else f"z^{factor}"
            label = f"H{index}({argument})"
        return block(source, label)

    source = node("Input", shape="plaintext")
    target = draw(expression, source)
    graph.edge(target, node("Output", shape="plaintext"))
    return graph
