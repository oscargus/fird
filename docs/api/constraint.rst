Constraint
==========

.. _Constraints:

:class:`~fird.constraint.QuadraticConstraint` limits the analytically integrated
weighted squared response error defined by
:class:`~fird.objective.QuadraticObjective`. For example,
``QuadraticConstraint([0, 0.3], [1], bound=0.001)`` bounds the passband
squared-error integral. Band endpoints, desired values, and weights follow
the objective's conventions, including endpoint interpolation. Weights enter
once; the bound is on the integral, not on pointwise amplitude error or RMS.

Convert an objective with ``objective.to_constraint(bound)``, or obtain an
equivalent objective with ``constraint.to_objective()``. For example:

.. code-block:: python

   from fird.designer import FIRDesigner
   from fird.objective import L1CoefficientsObjective, QuadraticObjective

   error_limit = QuadraticObjective([0, 0.3, 0.5, 1], [1, 0]).to_constraint(0.001)
   designer = FIRDesigner(20, L1CoefficientsObjective(), error_limit)

Bounds must be finite and nonnegative. Nonconstant quadratic constraints
select SCIP automatically, giving QCQP models for continuous coefficients
and MIQCP models when integer or binary variables are present. Gain, period,
symmetry, and the objective's constant-magnitude cascade restriction apply.

:class:`~fird.constraint.ComplexityConstraint` bounds the weighted sum of
SPT multiplier adders, structural adders, and word registers. For example,
``ComplexityConstraint(20, adder_weight=1, register_weight=0.25)`` imposes
:math:`A+\frac{R}{4}\leq20`. Both weights default to one; setting the register
weight to zero omits variables and constraints used only for register cost.
See :class:`~fird.objective.ComplexityObjective` for the folded direct-form
hardware model, coefficient requirements, and symmetry conventions.

Set ``subexpression_sharing=True`` on
:class:`~fird.constraint.ComplexityConstraint` to use shared CSD subexpressions
for multiplier costs while retaining structural-adder and word-register costs.
Its ``max_pattern_terms`` and ``max_patterns`` options match the objective and
are preserved by conversion. A zero adder weight omits the sharing model.

:class:`~fird.constraint.SubexpressionSharingConstraint` limits the total shared
multiplier and structural adders without a register cost. Convert from
:class:`~fird.objective.SubexpressionSharingObjective` using
``objective.to_constraint(bound)``, or back with ``constraint.to_objective()``.
The integer budget asserts existence of an implementation within the chosen
CSD pattern space. See :ref:`SubexpressionSharing` for the model and requirements.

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
