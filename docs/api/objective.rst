Objective
=========

.. _Objectives:

FIR objectives can be combined into a weighted sum using addition and finite,
nonnegative integer or float weights. Multiplication works on either side,
parentheses allow nested expressions, and ``sum([a, b, c])`` is supported:

.. code-block:: python

   from fird.objective import QuadraticObjective, L1CoefficientsObjective

   error = QuadraticObjective([0, 0.3, 0.5, 1], [1, 0])
   objective = 2 * error + 0.01 * L1CoefficientsObjective()

Pass the resulting objective to :class:`~fird.designer.FIRDesigner` as usual.
It minimizes the sum of the weighted objective values; each minimax term has
its own error variable. The reported ``objective_value`` is the weighted sum.
:class:`~fird.objective.CompoundObjective` also accepts a sequence of objectives
and an optional sequence of weights. A zero weight omits that term and its
auxiliary requirements. Weights do not normalize the terms, so choose them
with the objectives' different units and scales in mind. Subtraction and negative
weights are unsupported. Weighted sums retain the
solver requirements of their contributing objectives.

Fixed-point coefficient/complexity objectives also support
``FIRDesigner(..., unity_gain=False)`` to adapt a shared passband gain from
2/3 to 4/3 times the supplied ``gain``. Response targets and tolerances are
relative to this gain; hardware costs count the actual integer coefficients.
Response error objectives currently require fixed gain, including within
weighted sums or minimax combinations. See :doc:`designer` for details.

:class:`~fird.objective.MinimaxObjective` minimizes the maximum of two or more
objective values (a single component is also allowed). Scale each component
to set its relative importance or normalize its units:

.. code-block:: python

   from fird.objective import MinimaxObjective

   objective = MinimaxObjective([2 * error, 0.01 * L1CoefficientsObjective()])

This introduces a shared variable :math:`t`, imposes :math:`J_i\leq t` for
every component objective :math:`J_i`, and minimizes :math:`t`. The reported
``objective_value`` is the maximum of the component costs. Minimax objectives
can be nested or combined with weighted sums. Non-dominating auxiliary costs
need not be individually tight, but their maximum has the correct optimum.

Linear components introduce only linear constraints. A quadratic component
introduces a quadratic constraint: for example, minimizing
:math:`\max\{(h-1)^2,h^2\}` imposes :math:`(h-1)^2\leq t` and
:math:`h^2\leq t`. These models select SCIP automatically, including for
continuous coefficients; linear minimax models use HiGHS.

For direct Pyomo integration, :meth:`~fird.objective.Objective.expression`
returns the scalar expression to minimize and adds any necessary auxiliary
variables and constraints to the supplied model. The model must provide a
``constraints`` ConstraintList. This method does not install a Pyomo objective;
:class:`~fird.designer.FIRDesigner` wraps the returned expression in one
minimizing ``pyo.Objective``. Custom objectives implement ``expression`` using
the documented parameters to participate in weighted sums, minimax objectives,
and standalone designs.

:class:`QuadraticObjective(bounds, desired_values, weights=None) <fird.objective.QuadraticObjective>` minimizes the exact
integral of :math:`W\left(f\right)E\left(f\right)^2` over the supplied bands. It takes no sampling-point
argument. Desired values and weights accept either one constant value per band
or two endpoint values per band for linear interpolation. Frequencies are
normalized so that Nyquist is 1, and gaps between bands are excluded.

Use ``objective.to_constraint(bound)`` to limit this same squared-error
integral while minimizing another cost. The resulting
:class:`~fird.constraint.QuadraticConstraint` preserves bands, targets, and
weights and supports ``to_objective()`` for the reverse conversion.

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

:class:`~fird.objective.ComplexityObjective` minimizes a weighted hardware
cost :math:`C=w_AA+w_RR`. Both weights default to one. The model uses a folded
direct-form implementation: symmetric or antisymmetric coefficient pairs share
one CSD multiplier and require a pre-adder or subtractor. For independent
coefficient term counts :math:`T_i`, exact nonzero indicators :math:`z_i`,
active coefficient count :math:`K=\sum_i z_i`, active pair count :math:`P`,
and :math:`a=\mathbf{1}_{K>0}`, the counts are

.. math::

   A_{\mathrm{mult}}=\sum_i\left(T_i-z_i\right),\qquad
   A_{\mathrm{struct}}=P+K-a,\qquad
   A=\sum_iT_i+P-a,\qquad R=qN.

Here :math:`N` is the effective filter order and :math:`q` is ``period``.
The structural count includes symmetry pre-adders and the accumulation of
coefficient products. Both adders and subtractors count as one, while shifts
and signs are free. The zero filter costs zero. Registers count words;
word width, pipeline registers, cross-coefficient partial-product sharing,
and cascade hardware are excluded. Returned arrays retain their original
lengths and delays, as with :class:`~fird.objective.FilterOrderObjective`.

Use ``ComplexityObjective(adder_weight=2, register_weight=1)`` to change costs.
A zero register weight omits all order variables and constraints introduced
solely for register cost. A zero adder weight omits CSD variables and permits
continuous coefficients. Other objectives or constraints can still require
these variables. Weights must be finite and nonnegative, with at least one
positive. Positive adder weight requires fixed-point precision and finite
:class:`~fird.bound.Bound` endpoints on unfixed coefficients.
Use :class:`~fird.constraint.ComplexityConstraint` to impose a weighted cost
budget while optimizing a frequency objective, or convert with
:meth:`~fird.objective.ComplexityObjective.to_constraint`.

.. warning::

   With zero adder weight and positive register weight, this objective is a
   positive multiple of filter order. Use
   :class:`~fird.objective.FilterOrderObjective` when minimizing order is the
   intended goal. Constructing a register-only complexity objective emits a
   ``UserWarning``. Register-only complexity constraints remain valid budgets.

.. code-block:: python

   from fird.objective import ComplexityObjective

   hardware = ComplexityObjective(adder_weight=1, register_weight=0.25)
   cost_limit = hardware.to_constraint(20)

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

.. _SubexpressionSharing:

Subexpression sharing
---------------------

:class:`~fird.objective.SubexpressionSharingObjective` jointly selects fixed-point
coefficients and reusable CSD patterns using the formulation of
`Gustafsson and Wanhammar, MWSCAS 2002
<https://doi.org/10.1109/MWSCAS.2002.1186957>`__. Each enabled pattern adds one
signed digit to an available smaller pattern. Patterns can be reused with free
sign changes and shifts across the common-input multiplier block. The search
uses CSD digit partitions and is distinct from unrestricted adder-graph optimization.

The adder objective includes pattern construction, coefficient combination,
and structural additions. With :math:`E` enabled patterns, :math:`U` total
pattern/single-digit uses in coefficients, :math:`K` nonzero independent
coefficients, :math:`P` active symmetry pairs, and :math:`a=\mathbf{1}_{K>0}`,
the reported counts are

.. math::

   A_{\mathrm{mult}}=E+U-K,\qquad
   A_{\mathrm{struct}}=P+K-a,\qquad A=E+U+P-a.

For example, ``3 = 4 - 1``, ``13 = 16 - 3``, and ``25 = 1 + 8*3`` share the
first multiplication. Their multiplier block needs three adders instead of
five independent CSD multiplier adders. Structural additions are counted
separately. The zero filter costs zero.

For total complexity including registers, use the sharing variant of
:class:`~fird.objective.ComplexityObjective`:

.. code-block:: python

   from fird.objective import ComplexityObjective

   hardware = ComplexityObjective(
       subexpression_sharing=True, adder_weight=1, register_weight=0.25
   )
   hardware_limit = hardware.to_constraint(20)

This minimizes :math:`w_AA+w_RqN`, using shared multiplier adders, structural
adders, and the same period-scaled order cost as the default complexity model.
The corresponding :class:`~fird.constraint.ComplexityConstraint` accepts the
same options. Conversions preserve weights and pattern-search settings.

Both sharing interfaces require ``fractional_bits`` and finite
:class:`~fird.bound.Bound` endpoints on unfixed coefficients. Coefficient bounds
determine candidate widths, including CSD carries; fixed coefficients retain
only matching patterns. Use :class:`~fird.bound.BoundSolver` to tighten bounds
before design when useful, retaining the original response constraints.
Gain is fixed by the designer; the paper's gain optimization is not included.

``max_pattern_terms`` limits digits per reusable pattern, not per coefficient.
Its default None permits all fitting patterns; one recovers independent CSD
multiplier costs. ``max_patterns`` defaults to 10000 and raises an error before
constructing an oversized pattern search. Optimality is within the chosen
pattern space and sampled response specification. Registers count words;
word widths, pipelining, and cascade hardware are excluded.

The model's ``SharedSubexpressions`` block exposes enabled ``available``
patterns, ``uses[index, sign, shift, pattern]``, and the adder-count expressions.
Patterns are positive odd integers in coefficient-grid units. A matching
objective and constraint reuse one block; different pattern settings create
separate blocks. See :ref:`sphx_glr_examples_subexpressionsharing.py` for a small
lowpass design and an independent-CSD comparison for the same coefficients.

API
---

.. inheritance-diagram:: fird.objective
   :parts: 1
   :top-classes: fird.objective.Objective

.. automodule:: fird.objective
   :members:
   :exclude-members: ABC, abstractmethod, magnitude_response
   :undoc-members:
   :show-inheritance:
