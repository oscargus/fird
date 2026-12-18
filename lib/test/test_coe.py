from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest

from fird.designer import FIRDesigner
from fird.export import write_coe
from fird.objective import LinearObjective, ResponseLeastSquaresObjective


def test_write_coe(tmp_path: Path) -> None:
    path = tmp_path / "filter.coe"
    write_coe(str(path), [1e-8, -0.5, 0, 1])
    assert (
        path.read_text("ascii")
        == "radix=10;\ncoefdata=\n0.00000001,\n-0.5,\n0.0,\n1.0;\n"
    )
    write_coe(path, [-7])
    assert path.read_text("ascii") == "radix=10;\ncoefdata=\n-7;\n"


@pytest.mark.parametrize("taps", [[], 1, [[1, 2]], [1j], [np.nan], [np.inf], ["1"]])
def test_invalid_coe(tmp_path: Path, taps: npt.ArrayLike) -> None:
    path = tmp_path / "filter.coe"
    path.write_text("original")
    with pytest.raises(ValueError, match="coefficients"):
        write_coe(path, taps)
    assert path.read_text() == "original"


@pytest.mark.parametrize("fractional_bits", [None, 2])
def test_designer_coe(tmp_path: Path, fractional_bits: int | None) -> None:
    designer = FIRDesigner(
        2,
        LinearObjective([0, 1], [0, 1], [1, 1]),
        gain=2,
        fractional_bits=fractional_bits,
    )
    designer.solve(assert_optimal=True)
    path = tmp_path / "filter.coe"
    designer.write_coe(path)
    assert path.read_text("ascii") == "radix=10;\ncoefdata=\n-0.5,\n1.0,\n-0.5;\n"
    if fractional_bits is None:
        with pytest.raises(ValueError, match="fixed-point"):
            designer.write_coe(path, integer=True)
    else:
        designer.write_coe(path, integer=True)
        assert path.read_text("ascii") == "radix=10;\ncoefdata=\n-2,\n4,\n-2;\n"


def test_complex_coe(tmp_path: Path) -> None:
    designer = FIRDesigner(
        0, ResponseLeastSquaresObjective([0], 1 + 2j), coefficient_domain="complex"
    )
    with pytest.raises(ValueError, match="each component"):
        designer.write_coe(tmp_path / "complex.coe")


def test_coe_preserves_stage_order(tmp_path: Path) -> None:
    frequencies = np.linspace(-1, 1, 17)
    taps = [0.125, -0.5, 0.75]
    target = 2 * np.polynomial.polynomial.polyval(
        np.exp(-2j * np.pi * frequencies), taps
    )
    designer = FIRDesigner(
        2,
        ResponseLeastSquaresObjective(frequencies, target),
        symmetry="none",
        period=2,
        cascade_filter=[2.0],
    )
    designer.solve(assert_optimal=True)
    path = tmp_path / "stage.coe"
    designer.write_coe(path)
    data = path.read_text("ascii").split("coefdata=")[1].strip().removesuffix(";")
    np.testing.assert_allclose(np.fromstring(data, sep=","), taps, atol=2e-6)
