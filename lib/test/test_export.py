from pathlib import Path
from typing import Literal

import apytypes as apy
import numpy as np
import numpy.typing as npt
import pytest

from fird.designer import FIRDesigner
from fird.export import write_coe, write_mem, write_mif, write_txt
from fird.objective import LinearObjective


def test_text_layouts(tmp_path: Path) -> None:
    path = tmp_path / "filter.txt"
    write_txt(str(path), [[1.0, -0.5], [1e-8, 0]])
    assert path.read_text("ascii") == "1.0 -0.5\n0.00000001 0.0\n"
    write_txt(path, [2, -1, 0], layout="column")
    assert path.read_text("ascii") == "2\n-1\n0\n"
    banks = apy.fx([[0.5, -1], [0, -0.25]], bits=3, frac_bits=2)
    write_txt(path, banks, layout="corefir_pf")
    assert (
        path.read_text("ascii")
        == "coefficient_set_1\n2\n-4\n\ncoefficient_set_2\n0\n-1\n\n"
    )


def test_invalid_layout(tmp_path: Path) -> None:
    path = tmp_path / "filter.txt"
    with pytest.raises(ValueError, match="single bank"):
        write_txt(path, [[1], [2]], layout="column")
    with pytest.raises(ValueError, match="integer"):
        write_txt(path, [0.125], layout="corefir_pf")
    with pytest.raises(ValueError, match="layout"):
        write_txt(path, [1], layout="invalid")
    assert not path.exists()


@pytest.mark.parametrize(
    ("radix", "name", "words"),
    [
        (2, "BIN", ["10000", "11111", "01111"]),
        (10, "DEC", ["-16", "-1", "15"]),
        (16, "HEX", ["10", "1F", "0F"]),
    ],
)
def test_mif(
    tmp_path: Path, radix: Literal[2, 10, 16], name: str, words: list[str]
) -> None:
    path = tmp_path / "filter.mif"
    write_mif(path, np.array([-16, -1, 15], dtype=np.int8), radix=radix)
    assert path.read_text("ascii") == (
        "WIDTH=5;\nDEPTH=3;\nADDRESS_RADIX=UNS;\n"
        f"DATA_RADIX={name};\nCONTENT BEGIN\n"
        f"    0 : {words[0]};\n    1 : {words[1]};\n    2 : {words[2]};\nEND;\n"
    )


def test_designer_memory(tmp_path: Path) -> None:
    designer = FIRDesigner(
        2, LinearObjective([0, 1], [0, 1], [1, 1]), fractional_bits=3
    )
    designer.solve(assert_optimal=True)
    taps = designer.get_impulse_response(apytypes=True)
    path = tmp_path / "filter.mem"
    write_mem(path, taps, radix=2)
    assert path.read_text("ascii") == "1110\n0100\n1110\n"
    write_mem(path, taps, width=8)
    assert path.read_text("ascii") == "FE\n04\nFE\n"
    write_coe(path, taps)
    assert path.read_text("ascii") == "radix=10;\ncoefdata=\n-2,\n4,\n-2;\n"


def test_wide_fixed_point(tmp_path: Path) -> None:
    path = tmp_path / "wide.mem"
    taps = apy.APyFixedArray([2**79 + 1, 2**79 - 1], bits=80, frac_bits=72)
    write_mem(path, taps)
    assert path.read_text("ascii") == "80000000000000000001\n7FFFFFFFFFFFFFFFFFFF\n"
    write_mif(path, taps, radix=10)
    assert f"0 : {-(2**79) + 1};" in path.read_text("ascii")


@pytest.mark.parametrize("bad", [[], [[[]]], [np.inf], [1 + 1j], ["1"]])
def test_bad_coefficients(tmp_path: Path, bad: npt.ArrayLike) -> None:
    path = tmp_path / "unchanged"
    path.write_text("original")
    for writer in (write_mem, write_mif, write_txt):
        with pytest.raises(ValueError, match="coefficients"):
            writer(path, bad)
        assert path.read_text() == "original"


@pytest.mark.parametrize("width", [0, -1, True, 1.5])
def test_invalid_width(tmp_path: Path, width: int | float) -> None:
    with pytest.raises(ValueError, match="width"):
        write_mem(tmp_path / "filter.mem", [1], width=width)


def test_memory_errors(tmp_path: Path) -> None:
    path = tmp_path / "memory"
    for writer in (write_mif, write_mem):
        for taps in ([-9], [8], apy.fx([-0.5625], bits=8, frac_bits=4)):
            with pytest.raises(ValueError, match="at least 5"):
                writer(path, taps, width=4)
        with pytest.raises(ValueError, match="integer"):
            writer(path, [0.5])
        with pytest.raises(ValueError, match="vector"):
            writer(path, [[1], [2]])
        with pytest.raises(ValueError, match="radix"):
            writer(path, [1], radix=8)
    with pytest.raises(ValueError, match="radix"):
        write_mem(path, [1], radix=10)
    assert not path.exists()


def test_designer_writers(tmp_path: Path) -> None:
    designer = FIRDesigner(
        2, LinearObjective([0, 1], [0, 1], [1, 1]), fractional_bits=3, gain=2
    )
    designer.solve(assert_optimal=True)
    path = tmp_path / "filter.txt"
    designer.write_txt(path)
    assert path.read_text("ascii") == "-0.5 1.0 -0.5\n"
    designer.write_txt(path, integer=True, layout="column")
    assert path.read_text("ascii") == "-4\n8\n-4\n"
    designer.write_txt(path, integer=True, layout="corefir_pf")
    assert path.read_text("ascii") == "coefficient_set_1\n-4\n8\n-4\n\n"

    taps = designer.get_impulse_response(apytypes=True)
    expected = tmp_path / "expected"
    designer.write_mem(path, width=9, radix=2)
    write_mem(expected, taps, width=9, radix=2)
    assert path.read_bytes() == expected.read_bytes()
    designer.write_mif(path, width=12, radix=10)
    write_mif(expected, taps, width=12, radix=10)
    assert path.read_bytes() == expected.read_bytes()


def test_continuous_designer_writers(tmp_path: Path) -> None:
    designer = FIRDesigner(2, LinearObjective([0, 1], [1, 0], [1, 1]))
    designer.solve(assert_optimal=True)
    path = tmp_path / "filter.txt"
    designer.write_txt(path)
    assert path.read_text("ascii") == "0.25 0.5 0.25\n"
    with pytest.raises(ValueError, match="fixed-point"):
        designer.write_txt(path, integer=True)
    for writer in (designer.write_mem, designer.write_mif):
        with pytest.raises(ValueError, match="fixed-point"):
            writer(path)
