FIR structure builders
======================

Structure builders assemble FIR interconnections from reusable stages.
Choose which stages share coefficients before setting their specifications.

Use an integer order to allocate a symmetric, continuous
:class:`~fird.joint.FIRCoefficients` bank, or pass a configured bank for other
symmetries, bounds, or fixed-point precision. Reusing a bank or expression
shares it; equal integer orders alone do not. A real linear-phase tap vector
represents a known filter with no decision variables.

Pass the returned structure's filters mapping to
:class:`~fird.joint.JointFIRDesigner`. Use the banks mapping for center-out
coefficient bounds, initial values, and coefficient retrieval. Nested structures
compose through their totals; retain the inner structure for its bank handles.

.. figure:: ../_static/structures/frm.svg
   :alt: A spaced model and its delayed complement feed separate masks and are summed.

   Frequency-response masking with equal mask delays and unit model gain.
   :math:`H_a\left(z^L\right)` is the model with tap spacing :math:`L` and
   group delay :math:`d`; :math:`H_{ma}` and :math:`H_{mc}` mask the direct and
   complementary paths, respectively.
   For unequal mask delays the builder also aligns the outputs before addition.

.. code-block:: python

   from fird.structures import frm

   inner = frm(model=24, mask=12, complement_mask=12, factor=3)
   outer = frm(model=inner.total, mask=8, complement_mask=8, factor=2)

For a repeated stage and separate outer weights, see
:ref:`sphx_glr_examples_tappedcascade.py`.

.. figure:: ../_static/structures/tapped.svg
   :alt: A bypass and two successive outputs of a repeated stage feed a weighted sum.

   A two-stage tapped cascade. If each stage has group delay :math:`d`,
   delay the bypass by :math:`2d` and the first tap by :math:`d` before summing.

To sharpen a known prototype around passband amplitude one and stopband
amplitude zero, use :func:`~fird.structures.sharpened_fir`:

.. code-block:: python

   from fird.structures import sharpened_fir

   network = sharpened_fir([0.25, 0.5, 0.25])

For a designed low-pass prototype and a before-and-after comparison, see
:ref:`sphx_glr_examples_sharpenedfir.py`.

API
---

.. automodule:: fird.structures
   :members: FIRStructure, interpolated_fir, frm, tapped_cascade, sharpened_fir
