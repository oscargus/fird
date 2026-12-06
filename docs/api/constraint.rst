Constraint
==========

.. _Constraints:

:class:`~fird.constraint.ComplexityConstraint` bounds the weighted sum of
SPT multiplier adders, structural adders, and word registers. For example,
``ComplexityConstraint(20, adder_weight=1, register_weight=0.25)`` imposes
:math:`A+\frac{R}{4}\leq20`. Both weights default to one; setting the register
weight to zero omits variables and constraints used only for register cost.
See :class:`~fird.objective.ComplexityObjective` for the folded direct-form
hardware model, coefficient requirements, and symmetry conventions.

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
