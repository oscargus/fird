Coefficient export
==================

Use :func:`~fird.export.write_coe` or :func:`~fird.export.write_txt` to
import taps into a FIR core. Use :func:`~fird.export.write_mif` or
:func:`~fird.export.write_mem` to initialize a memory in your own design.

For example, after solving a real fixed-point
:class:`~fird.designer.FIRDesigner` called ``designer``, export the same taps
as physical values and as memory words::

    designer.write_txt("altera.txt")
    designer.write_txt("gowin.txt", integer=True, layout="column")
    designer.write_txt("microchip.txt", integer=True, layout="corefir_pf")
    designer.write_mif("coefficients.mif", width=16)
    designer.write_mem("coefficients.mem", width=16, radix=2)


All writers preserve the supplied order. For a core that reads only the
first half of an even-symmetric filter, include the center tap if present::

    from fird.export import write_txt

    fixed = designer.get_impulse_response(apytypes=True)
    write_txt("half.txt", fixed[: (len(fixed) + 1) // 2], layout="column")

For multiple banks, pass a matrix with one bank per row to
:func:`~fird.export.write_txt`. For complex coefficients, write the real and
imaginary parts separately. Check the target core's symmetry, tap count and
scaling settings before import.

Fixed-point representation
--------------------------

The standalone writers take signed grid indices from an
:class:`~apytypes.APyFixedArray` without converting through floating point.
For :math:`F` fractional bits, the stored integer is :math:`2^F h_n`.
The binary point is not recorded. An explicit width changes the number
of sign bits available, not the scale. Choose the width of the receiving
memory, especially for negative values. For example, at five bits,
:math:`-1` is written as ``11111`` or ``1F``, not ``FF``.

Ordinary integer arrays already represent grid indices. Floating-point
arrays are accepted only for decimal COE and plain text output; the
writers never round them to a hardware grid. See :doc:`designer` for the
COE examples.

API
---

.. automodule:: fird.export
   :members: write_coe, write_txt, write_mif, write_mem
