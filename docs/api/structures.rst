FIR structure builders
======================

Use an integer order to allocate a symmetric, continuous
:class:`~fird.joint.FIRCoefficients` bank, or pass a configured bank for other
symmetries, bounds, or fixed-point precision. Reusing a bank or expression
shares it; equal integer orders alone do not. A real linear-phase tap vector
represents a known filter with no decision variables.

Pass the returned structure's filters mapping to
:class:`~fird.joint.JointFIRDesigner`. Use the banks mapping for center-out
coefficient bounds, initial values, and coefficient retrieval. Nested structures
compose through their totals; retain the inner structure for its bank handles.

.. code-block:: python

   from fird.structures import frm

   inner = frm(model=24, mask=12, complement_mask=12, factor=3)
   outer = frm(model=inner.total, mask=8, complement_mask=8, factor=2)

For a repeated stage and separate outer weights, see
:ref:`sphx_glr_examples_tappedcascade.py`.

To sharpen a known prototype around passband amplitude one and stopband
amplitude zero, use :func:`~fird.structures.sharpened_fir`:

.. code-block:: python

   from fird.structures import sharpened_fir

   network = sharpened_fir([0.25, 0.5, 0.25])

For a designed low-pass prototype and a before-and-after comparison, see
:ref:`sphx_glr_examples_sharpenedfir.py`.

.. automodule:: fird.structures
   :members: FIRStructure, interpolated_fir, frm, tapped_cascade, sharpened_fir
