"""Signal-flow diagrams preserve expression topology without a solver."""

import builtins
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from fird.expression import FIRDelay
from fird.fastfir import FastFIR, ffa2, phases
from fird.joint import FIRCoefficients, FIRView
from fird.multirate import MultirateSignal


def test_deep_fir_and_multirate_graphs() -> None:
    pytest.importorskip("graphviz")
    stage = FIRDelay(0)
    path = MultirateSignal()
    for _ in range(1200):
        stage = stage * 1.0
        path = path.fir([1])
    assert stage.to_graphviz().source.count(" -> ") == 1202
    assert path.to_graphviz().source.count(" -> ") == 1201


def test_shared_stage_with_different_spacings() -> None:
    pytest.importorskip("graphviz")
    view = FIRView(FIRCoefficients(2))
    stage = view.upsample(2) + view * FIRDelay(1)
    graph = (stage + stage).to_graphviz().source
    assert graph.count("label=<H<SUB>1</SUB>(z<SUP>2</SUP>)>") == 1
    assert graph.count("label=<H<SUB>1</SUB>(z)>") == 1


def test_missing_graphviz_package_falls_back_to_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = builtins.__import__

    def without_graphviz(name: str, *args: object, **kwargs: object) -> object:
        if name == "fird._expression_graph":
            raise ModuleNotFoundError("No module named 'graphviz'", name="graphviz")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_graphviz)
    assert FIRDelay(2)._repr_svg_() is None
    assert FIRDelay(2)._repr_html_() is None
    with pytest.raises(ModuleNotFoundError, match="graphviz"):
        FIRDelay(2).to_graphviz()


def test_repeated_filter_in_cascade_has_separate_signal_paths() -> None:
    pytest.importorskip("graphviz")
    view = FIRView(FIRCoefficients(2))
    graph = (view * view).to_graphviz().source
    assert graph.count("label=<H<SUB>1</SUB>(z)>") == 2
    assert "n0 -> n1" in graph
    assert "n1 -> n2" in graph
    assert "n2 -> n3" in graph


def test_single_multipliers_have_independent_numbering() -> None:
    pytest.importorskip("graphviz")
    scalar = FIRView(FIRCoefficients(0))
    other_scalar = FIRView(FIRCoefficients(0))
    first = FIRView(FIRCoefficients(2))
    second = FIRView(FIRCoefficients(4))
    graph = (
        (scalar.upsample(3) * first * other_scalar * second * scalar)
        .to_graphviz()
        .source
    )
    assert graph.count("label=<c<SUB>1</SUB>>") == 2
    assert graph.count("label=<c<SUB>2</SUB>>") == 1
    assert graph.count("label=<H<SUB>1</SUB>(z)>") == 1
    assert graph.count("label=<H<SUB>2</SUB>(z)>") == 1


def test_named_filter_graph_labels() -> None:
    pytest.importorskip("graphviz")
    bank = FIRCoefficients(2)
    proto = FIRView(bank, name="proto")
    named = FIRView(bank, name="G_1")
    unnamed = FIRView(bank)
    graph = (proto.upsample(2) * named * unnamed * proto).to_graphviz().source
    assert "H<SUB>proto</SUB>(z<SUP>2</SUP>)" in graph
    assert "H<SUB>proto</SUB>(z)" in graph
    assert "G<SUB>1</SUB>(z)" in graph
    assert "H<SUB>3</SUB>(z)" in graph


@pytest.mark.parametrize("fanout", [True, False])
def test_composed_fastfir_graph_rendering(fanout: bool) -> None:
    pytest.importorskip("graphviz")
    if shutil.which("dot") is None:
        pytest.skip("Graphviz executable is unavailable")
    graph = ffa2().compose(ffa2("-")).to_graphviz(fanout_nodes=fanout)
    root = ET.fromstring(graph.pipe(format="svg"))
    ns = {"s": "http://www.w3.org/2000/svg"}
    labels = [
        "".join(text.text for text in group.findall("s:text", ns))
        for group in root.findall(".//s:g[@class='node']", ns)
    ]
    assert {f"x{i}" for i in range(4)} | {f"y{i}" for i in range(4)} <= set(labels)
    assert labels.count("E0(z) + E1(z) - E2(z) - E3(z)") == 1
    assert sum("E" in label for label in labels) == 9
    assert labels.count("+") == 20
    assert labels.count("z\N{MINUS SIGN}1") == 4
    assert ("" in labels) == fanout  # Junction points have no text.
    signs = root.findall(".//s:g[@class='edge']/s:text", ns)
    assert sum(sign.text == "\N{MINUS SIGN}" for sign in signs) == 10


def test_fastfir_coefficient_label_precedence() -> None:
    pytest.importorskip("graphviz")
    a, b = phases(2)
    branches = (
        (a, a + (b - a)),
        (b, 2 * (a + b) - (a - b).delay()),
        (a, (-2 * b).delay()),
        (b, a - ((a + b) - 2 * (a - b))),
    )
    graph = FastFIR(2, branches, (a, b)).to_graphviz().source
    e0, e1 = (f"E<SUB>{i}</SUB>(z)" for i in range(2))
    delay = "z<SUP>\N{MINUS SIGN}1</SUP>"
    assert f"label=<{e0} + {e1} - {e0}>" in graph
    assert f"label=<2 &#215; ({e0} + {e1}) - {delay} ({e0} - {e1})>" in graph
    assert f"label=<{delay} &#215; -2 &#215; {e1}>" in graph
    assert f"label=<{e0} - {e0} - {e1} + 2 &#215; ({e0} - {e1})>" in graph


def test_parallel_subtraction_has_common_input_and_signed_sum() -> None:
    pytest.importorskip("graphviz")
    view = FIRView(FIRCoefficients(4))
    expression = FIRDelay(2) - view
    branched = expression.to_graphviz().source
    assert "shape=point" in branched
    assert "n0 -> n0_fanout" in branched
    assert "n0_fanout -> n1" in branched
    assert "n0_fanout -> n2" in branched
    graph = expression.to_graphviz(fanout_nodes=False).source
    assert "shape=point" not in graph
    assert "n0 -> n1" in graph
    assert "n0 -> n2" in graph
    assert "n1 -> n3\n" in graph
    assert 'n2 -> n3 [headlabel="\N{MINUS SIGN}"]' in graph


def test_interpolation_scales_delays_and_filter_arguments() -> None:
    pytest.importorskip("graphviz")
    view = FIRView(FIRCoefficients(2), period=2, cascade_filter=[1, 1])
    expression = (2 * view.delay(2) * FIRDelay(1, gain=3)).upsample(3)
    graph = expression.to_graphviz().source
    assert "label=<H<SUB>1</SUB>(z<SUP>3</SUP>)>" in graph
    assert "label=<z<SUP>\N{MINUS SIGN}6</SUP>>" in graph
    assert "label=<z<SUP>\N{MINUS SIGN}3</SUP><BR/>\N{MULTIPLICATION SIGN} 3>" in graph
    assert 'label="\N{MULTIPLICATION SIGN} 2"' in graph
    assert expression.group_delay == 16.5


def test_missing_dot_falls_back_but_explicit_render_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graphviz = pytest.importorskip("graphviz")
    monkeypatch.setenv("PATH", "")
    assert FIRDelay(2)._repr_svg_() is None
    assert FIRDelay(2)._repr_html_() is None
    with pytest.raises(graphviz.ExecutableNotFound):
        FIRDelay(2).to_graphviz().pipe(format="svg")


def test_svg_rich_display_and_frm_rendering(tmp_path: Path) -> None:
    pytest.importorskip("graphviz")
    if shutil.which("dot") is None:
        pytest.skip("Graphviz executable is unavailable")
    prototype = FIRView(FIRCoefficients(4)).upsample(3)
    mask = FIRView(FIRCoefficients(2))
    expression = prototype * mask + (FIRDelay(6) - prototype) * mask
    svg = expression._repr_svg_()
    root = ET.fromstring(svg)
    assert root.tag == "{http://www.w3.org/2000/svg}svg"
    ns = {"s": "http://www.w3.org/2000/svg"}
    labels = [
        "".join(text.text for text in group.findall("s:text", ns))
        for group in root.findall(".//s:g[@class='node']", ns)
    ]
    assert labels.count("H1(z3)") == 1
    assert labels.count("H2(z)") == 2
    html = expression._repr_html_()
    assert html.startswith("<svg")
    assert ET.fromstring(html).tag == root.tag
    expression.to_graphviz().render(tmp_path / "frm", format="png")
