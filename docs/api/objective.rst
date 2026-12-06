Objective
=========

.. _Objectives:

:class:`QuadraticObjective(bounds, desired_values, weights=None) <fird.objective.QuadraticObjective>` minimizes the exact
integral of :math:`W\left(f\right)E\left(f\right)^2` over the supplied bands. It takes no sampling-point
argument. Desired values and weights accept either one constant value per band
or two endpoint values per band for linear interpolation. Frequencies are
normalized so that Nyquist is 1, and gaps between bands are excluded.

For example, :class:`QuadraticObjective([0.5, 1], [0]) <fird.objective.QuadraticObjective>` minimizes the stopband error
integral from 0.5 to 1. Combine it with a :class:`~fird.constraint.LinearConstraint` on the passband;
see :ref:`sphx_glr_examples_minimizestopbandenergy.py`.

Continuous designs select ``highs`` by default. Integer coefficients or binary
sparsity indicators select SCIP through ``scip_direct``. Both HiGHS and SCIP
are installed with fird. Explicit solver choices override automatic selection.
General cascaded responses are currently unsupported; a cascade with constant
magnitude is supported.

:class:`~fird.objective.FilterOrderObjective` minimizes FIR order using binary
nonzero-coefficient indicators. The ``filter_order`` supplied to
:class:`~fird.designer.FIRDesigner` is the upper bound; optimization retains
symmetry and searches orders with the same parity for nonzero filters.
For center-out coefficient index :math:`i` and upper-bound order parity
:math:`s\in\left\{0,1\right\}`, it minimizes :math:`N` subject to
:math:`N\geq\left(2i+s\right)z_i` for every binary indicator :math:`z_i`.
Thus coefficient amplitude does not affect the order cost. The zero filter
has order zero. Use response constraints to specify acceptable performance.
Finite :class:`~fird.bound.Bound` endpoints tighten the indicator links;
otherwise the designer's ``bigM`` supplies fallback coefficient limits.
The objective reports the order after symmetric zero trimming, while
:meth:`~fird.designer.FIRDesigner.get_impulse_response` retains the maximum
length and its original delay.

.. code-block:: python

   from fird.bound import Bound
   from fird.constraint import LinearConstraint
   from fird.designer import FIRDesigner
   from fird.objective import FilterOrderObjective

   designer = FIRDesigner(
       20, FilterOrderObjective(),
       LinearConstraint([0, 0.5], [1, 0], [0.01, 0.01]),
       bounds=Bound(lower=-1, upper=1),
   )
   designer.solve()
   order = int(round(designer.objective_value))

:class:`SPTTermObjective() <fird.objective.SPTTermObjective>` minimizes the total number of nonzero signed-power-of-two
terms across independent FIR coefficients. It requires ``fractional_bits`` and
finite native bounds (:class:`~fird.bound.Bound`) for every unfixed coefficient. Binary positive
and negative digits represent each grid integer; at most one sign may be active
at a position and adjacent positions cannot both be active. A carry position is
included, so :math:`7=2^3-2^0` uses two terms. Symmetry-related copies count once;
actual coefficient gain is included in the count.

For :math:`F` fractional bits, each physical coefficient is represented by

.. math::

   c_i=2^{-F}\sum_{b=0}^{B_i-1}2^b\left(p_{i,b}-n_{i,b}\right),\qquad
   p_{i,b},n_{i,b}\in\left\{0,1\right\}.

Let :math:`a_{i,b}=p_{i,b}+n_{i,b}`. The CSD constraints are
:math:`a_{i,b}\leq1` and :math:`a_{i,b}+a_{i,b+1}\leq1`.
The term count of coefficient :math:`i` is :math:`T_i=\sum_ba_{i,b}`;
the objective minimizes :math:`\sum_iT_i`. Total and per-coefficient limits
are :math:`\sum_iT_i\leq T_{\max}` and :math:`T_i\leq K_i`, respectively.

Use :class:`SPTTermConstraint(max_terms=10) <fird.constraint.SPTTermConstraint>` for a total budget, or
:class:`SPTTermConstraint(per_coefficient_terms=2) <fird.constraint.SPTTermConstraint>` for a common per-coefficient
budget. Both arguments can be combined; a sequence supplies individual limits
in center-out order. :meth:`SPTTermObjective().to_constraint(10) <fird.objective.SPTTermObjective.to_constraint>` creates the total
budget constraint.

``coefficient_value_statistics(lower, upper, fractional_bits,
max_spt_terms=None)`` in ``fird.util`` counts possible grid values, splits them
by sign, and reports attainable extrema and a unique fixed value when present.
An optional SPT limit filters the values before counting. A digit recurrence
avoids enumerating large intervals. Bound application fixes singleton intervals;
SPT constraints additionally tighten intervals and fix unique values using
their budgets. Individually possible values can still violate joint response
constraints. A budget leaving no value for a coefficient raises ``ValueError``;
a jointly infeasible total budget is reported by the solver.

See :ref:`sphx_glr_examples_minimumsptdesign.py` for intermediate statistics
plots followed by a minimum-SPT lowpass design.

.. inheritance-diagram:: fird.objective
   :parts: 1
   :top-classes: fird.objective.Objective

.. automodule:: fird.objective
   :members:
   :exclude-members: ABC, abstractmethod, magnitude_response
   :undoc-members:
   :show-inheritance:
