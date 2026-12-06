Constraint
==========

.. _Constraints:

:class:`SPTTermConstraint(max_terms=None, per_coefficient_terms=None) <fird.constraint.SPTTermConstraint>` limits
nonzero canonical signed digits. Supply a total budget, per-coefficient limits
(a scalar or sequence in center-out order), or both. Fixed-point precision and
finite bounds are required. See :doc:`objective` for the shared digit model
and :ref:`sphx_glr_examples_minimumsptdesign.py` for an example.

.. inheritance-diagram:: fird.constraint
   :parts: 1
   :top-classes: fird.constraint.Constraint

.. automodule:: fird.constraint
   :members:
   :exclude-members: ABC, abstractmethod, magnitude_response
   :undoc-members:
   :show-inheritance:
