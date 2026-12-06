Objective
=========

.. _Objectives:

``QuadraticObjective(bounds, desired_values, weights=None)`` minimizes the exact
integral of ``W * error**2`` over the supplied bands. It takes no sampling-point
argument. Desired values and weights accept either one constant value per band
or two endpoint values per band for linear interpolation. Frequencies are
normalized so that Nyquist is 1, and gaps between bands are excluded.

For example, ``QuadraticObjective([0.5, 1], [0])`` minimizes the stopband error
integral from 0.5 to 1. Combine it with a ``LinearConstraint`` on the passband;
see :ref:`sphx_glr_examples_minimizestopbandenergy.py`.

Continuous designs select ``highs`` by default. Integer coefficients or binary
sparsity indicators select SCIP through ``scip_direct``. Both HiGHS and SCIP
are installed with fird. Explicit solver choices override automatic selection.
General cascaded responses are currently unsupported; a cascade with constant
magnitude is supported.

``SPTTermObjective()`` minimizes the total number of nonzero signed-power-of-two
terms across independent FIR coefficients. It requires ``fractional_bits`` and
finite native bounds (``Bound``) for every unfixed coefficient. Binary positive
and negative digits represent each grid integer; at most one sign may be active
at a position and adjacent positions cannot both be active. A carry position is
included, so values such as 7 can use 8 - 1. Symmetry-related copies count once;
actual coefficient gain is included in the count.

Use ``SPTTermConstraint(max_terms=10)`` for a total budget, or
``SPTTermConstraint(per_coefficient_terms=2)`` for a common per-coefficient
budget. Both arguments can be combined; a sequence supplies individual limits
in center-out order. ``SPTTermObjective().to_constraint(10)`` creates the total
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
