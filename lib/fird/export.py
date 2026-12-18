"""Write FIR coefficients and fixed-point memory images."""

from numbers import Integral
from os import PathLike
from pathlib import Path
from typing import Literal

import apytypes as apy
import numpy as np
import numpy.typing as npt

_Coefficients = npt.ArrayLike | apy.APyFixedArray


def _banks(coefficients: _Coefficients, *, multiple: bool = False) -> np.ndarray:
    if isinstance(coefficients, apy.APyFixedArray):
        # Decode the sign without converting wide fixed-point words to float.
        sign = 1 << (coefficients.bits - 1)
        raw = np.asarray(coefficients.to_bits(), dtype=object)
        taps = (raw ^ sign) - sign
    else:
        taps = np.asarray(coefficients)
        if taps.dtype.kind not in "iuf" or not np.isfinite(taps).all():
            raise ValueError("coefficients must be finite real numbers")
    if taps.size == 0 or taps.ndim not in ((1, 2) if multiple else (1,)):
        raise ValueError(
            "coefficients must be a nonempty vector"
            + (" or matrix" if multiple else "")
        )
    return np.atleast_2d(taps)


def _decimal(taps: np.ndarray) -> list[str]:
    if taps.dtype.kind == "f":
        return [np.format_float_positional(tap, trim="0") for tap in taps]
    return [str(tap) for tap in taps]


def write_coe(filename: str | PathLike[str], coefficients: _Coefficients) -> None:
    """
    Write one coefficient set to an AMD FIR Compiler COE file.

    The radix is ten. Integer arrays produce integers; floating-point arrays
    produce decimal values with at least one fractional digit. Fixed-point
    arrays produce signed grid indices. See
    `AMD PG149, Filter Coefficient Data
    <https://docs.amd.com/r/en-US/pg149-fir-compiler/Filter-Coefficient-Data>`__.

    Parameters
    ----------
    filename : :class:`str` or :class:`os.PathLike`
        Output path, including the .coe extension. Replaces an existing file.
    coefficients : :obj:`~numpy.typing.ArrayLike` or :class:`~apytypes.APyFixedArray`
        Nonempty one-dimensional sequence of finite real taps in causal order.
        For complex taps, pass the real and imaginary parts separately.
    """
    values = _decimal(_banks(coefficients)[0])
    data = "radix=10;\ncoefdata=\n" + ",\n".join(values) + ";\n"
    Path(filename).write_text(data, encoding="ascii")


def write_txt(
    filename: str | PathLike[str],
    coefficients: _Coefficients,
    *,
    layout: Literal["rows", "column", "corefir_pf"] = "rows",
) -> None:
    """
    Write decimal FIR coefficients to a text file.

    Use ``"rows"`` for `Altera FIR II, Loading Coefficients from a File
    <https://docs.altera.com/r/docs/683208/24.1/fir-ii-ip-user-guide/loading-coefficients-from-a-file>`__.
    Use ``"column"`` for `Lattice DA-FIR (IPUG58, p. 10)
    <https://www.latticesemi.com/-/media/LatticeSemi/Documents/UserManuals/1D/DAFIRFilterIPCoreUsersGuide.ashx?document_id=21198#page=10>`__
    or `Gowin Advanced FIR (IPUG543, section 3.2)
    <https://www.gowinsemi.com/upload/database_doc/605/document/60700307ee366.pdf#page=12>`__.
    For ``"corefir_pf"``, see `Microchip CoreFIR_PF v3.0, section 5
    <https://www.microchip.com/content/dam/mchp/documents/FPGA/ProductDocuments/UserGuides/ip_cores/directcores/corefir_pf_ug.pdf#page=42>`__.
    The writer does not infer symmetry or check device-specific tap counts.

    Parameters
    ----------
    filename : :class:`str` or :class:`os.PathLike`
        Output file to create or replace.
    coefficients : :obj:`~numpy.typing.ArrayLike` or :class:`~apytypes.APyFixedArray`
        Real tap vector or matrix with one bank per row. Fixed-point arrays
        produce signed grid indices. Supply only the taps required by the core.
    layout : {"rows", "column", "corefir_pf"}, default: "rows"
        Write one space-separated bank per line, one tap per line for a
        single bank, or labelled integer banks for Microchip CoreFIR_PF.
    """
    banks = _banks(coefficients, multiple=True)
    if layout == "rows":
        data = "".join(" ".join(_decimal(row)) + "\n" for row in banks)
    elif layout == "column":
        if len(banks) != 1:
            raise ValueError("column layout requires a single bank")
        data = "\n".join(_decimal(banks[0])) + "\n"
    elif layout == "corefir_pf":
        if banks.dtype.kind == "f":
            raise ValueError("CoreFIR_PF requires integer or fixed-point coefficients")
        data = "".join(
            f"coefficient_set_{i}\n" + "\n".join(_decimal(row)) + "\n\n"
            for i, row in enumerate(banks, 1)
        )
    else:
        raise ValueError("layout must be 'rows', 'column' or 'corefir_pf'")
    Path(filename).write_text(data, encoding="ascii")


def _memory_words(
    coefficients: _Coefficients, width: int | None, radix: int
) -> tuple[int, list[str]]:
    taps = _banks(coefficients)[0]
    if taps.dtype.kind == "f":
        raise ValueError("memory files require integer or fixed-point coefficients")
    values = [int(tap) for tap in taps]
    required = max((v if v >= 0 else ~v).bit_length() + 1 for v in values)
    if width is None:
        width = (
            coefficients.bits
            if isinstance(coefficients, apy.APyFixedArray)
            else required
        )
    elif isinstance(width, bool) or not isinstance(width, Integral) or width < 1:
        raise ValueError("width must be a positive integer")
    width = int(width)
    if width < required:
        raise ValueError(f"coefficients require at least {required} signed bits")
    if radix == 10:
        return width, [str(v) for v in values]
    spec = f"0{width}b" if radix == 2 else f"0{(width + 3) // 4}X"
    mask = (1 << width) - 1
    return width, [format(v & mask, spec) for v in values]


def write_mem(
    filename: str | PathLike[str],
    coefficients: _Coefficients,
    *,
    width: int | None = None,
    radix: Literal[2, 16] = 16,
) -> None:
    """
    Write a Verilog memory image with one two's-complement word per line.

    See `AMD UG901, Loading Memory Contents With File I/O Tasks
    <https://docs.amd.com/r/en-US/ug901-vivado-synthesis/Loading-Memory-Contents-With-File-I/O-Tasks>`__.

    Parameters
    ----------
    filename : :class:`str` or :class:`os.PathLike`
        Output file to create or replace.
    coefficients : :obj:`~numpy.typing.ArrayLike` or :class:`~apytypes.APyFixedArray`
        Integer vector or fixed-point array of grid indices in address order.
    width : :class:`int`, optional
        Signed word width in bits. Defaults to the fixed-point array width
        or the minimum signed width for integer input. Overflow is rejected.
    radix : {2, 16}, default: 16
        Binary for ``$readmemb`` or hexadecimal for ``$readmemh``.
    """
    if radix not in (2, 16):
        raise ValueError("MEM radix must be 2 or 16")
    _, words = _memory_words(coefficients, width, radix)
    Path(filename).write_text("\n".join(words) + "\n", encoding="ascii")


def write_mif(
    filename: str | PathLike[str],
    coefficients: _Coefficients,
    *,
    width: int | None = None,
    radix: Literal[2, 10, 16] = 16,
) -> None:
    """
    Write a Quartus memory initialization file with one word per tap.

    See `Altera AN 179, Memory Initialization File (p. 55)
    <https://cdrdv2-public.intel.com/653624/an179.pdf#page=55>`__.

    Parameters
    ----------
    filename : :class:`str` or :class:`os.PathLike`
        Output file to create or replace.
    coefficients : :obj:`~numpy.typing.ArrayLike` or :class:`~apytypes.APyFixedArray`
        Integer vector or fixed-point array of grid indices in address order.
    width : :class:`int`, optional
        Signed word width in bits. Defaults to the fixed-point array width
        or the minimum signed width for integer input. Overflow is rejected.
    radix : {2, 10, 16}, default: 16
        Two's-complement binary, signed decimal, or two's-complement hexadecimal.
    """
    radices = {2: "BIN", 10: "DEC", 16: "HEX"}
    if radix not in radices:
        raise ValueError("MIF radix must be 2, 10 or 16")
    width, words = _memory_words(coefficients, width, radix)
    data = (
        f"WIDTH={width};\nDEPTH={len(words)};\n"
        f"ADDRESS_RADIX=UNS;\nDATA_RADIX={radices[radix]};\nCONTENT BEGIN\n"
    )
    data += "".join(f"    {i} : {word};\n" for i, word in enumerate(words))
    Path(filename).write_text(data + "END;\n", encoding="ascii")
