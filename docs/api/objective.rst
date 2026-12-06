Objective
=========

.. _Objectives:

Hard specifications such as :class:`~fird.constraint.FlatnessConstraint`
remain constraints alongside an objective. Exact flatness introduces no error
variable and does not support ``to_objective()``. One could instead penalize
derivative residuals, but that would be a soft specification allowing nonzero
derivatives. Objectives in general do not require an error variable; coefficient
and hardware objectives below minimize their respective costs directly.

For background on FIR design using linear programming, see
:ref:`Rabiner's formulations <ref-rabiner1972>` and
:ref:`METEOR's constraint-based design <ref-meteor>`.

FIR objectives can be combined into a weighted sum using addition and finite,
nonnegative integer or float weights. Multiplication works on either side,
parentheses allow nested expressions, and ``sum([a, b, c])`` is supported:

.. code-block:: python

   from fird.objective import PiecewiseQuadraticObjective, L1CoefficientsObjective

   error = PiecewiseQuadraticObjective([0, 0.3, 0.5, 1], [1, 0])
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

See :ref:`finite-wordlength integer optimization <ref-wordlength1980>` for
background on directly optimizing quantized coefficients.

:class:`~fird.objective.L1CoefficientsObjective` counts independent coefficients
once by default. Set ``whole_filter=True`` to minimize the absolute sum of
the full impulse response instead: symmetry pairs count twice, and an
even-order filter's center tap counts once. This counts unit current sources
in a semi-digital FIR DAC when ``fractional_bits=0``; see
:ref:`sphx_glr_examples_semidigitalfir.py`. Coefficient gain is included in
the cost. Cascades and zeros inserted by ``period`` do not add to it.
``to_constraint(bound)`` preserves this counting option.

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

:class:`PiecewiseQuadraticObjective(bounds, desired_values, weights=None) <fird.objective.PiecewiseQuadraticObjective>` minimizes the exact
integral of :math:`W\left(f\right)E\left(f\right)^2` over the supplied bands. It takes no sampling-point
argument. Desired values and weights accept either one constant value per band
or two endpoint values per band for linear interpolation. Frequencies are
normalized so that Nyquist is 1, and gaps between bands are excluded.

See :ref:`constrained least-squares FIR design <ref-cls1996>` for filter-design
background and :ref:`quadratic optimization <ref-quadratic2004>` for the QP
formulation and its constrained variants.

Use ``objective.to_constraint(bound)`` to limit this same squared-error
integral while minimizing another cost. The resulting
:class:`~fird.constraint.PiecewiseQuadraticConstraint` preserves bands, targets, and
weights and supports ``to_objective()`` for the reverse conversion.

For example, :class:`PiecewiseQuadraticObjective([0.5, 1], [0]) <fird.objective.PiecewiseQuadraticObjective>` minimizes the stopband error
integral from 0.5 to 1. Combine it with a :class:`~fird.constraint.LinearConstraint` on the passband;
see :ref:`sphx_glr_examples_minimizestopbandenergy.py`.

Continuous designs select ``highs`` by default. Integer coefficients or binary
sparsity indicators select SCIP through ``scip_direct``. Both HiGHS and SCIP
are installed with fird. Explicit solver choices override automatic selection.
General cascaded responses are currently unsupported; a cascade with constant
magnitude is supported.

For callable targets, use :class:`~fird.objective.FunctionQuadraticObjective`.
Supply a single function shared by all bands or one function per band. Each
function returns a desired amplitude or ``(desired, weight)``. Set
``sample_number`` to one integer applied to all bands or one integer per band
(default 100). Each count must be at least two and includes both band endpoints.
The spacing in each band is ``(upper - lower) / (sample_number - 1)``. Targets and
weights are linearly interpolated between samples and the resulting squared
error is integrated analytically. Gaps contribute no error, and touching
bands retain independent endpoint specifications.

.. code-block:: python

   from fird.objective import FunctionQuadraticObjective

   error = FunctionQuadraticObjective(
       [0, 0.3, 0.5, 1],
       [lambda f: (1 - f**2, 1), lambda f: (0, 4)],
       sample_number=[301, 501],
   )
   error_limit = error.to_constraint(0.001)

:class:`~fird.objective.RaisedCosineQuadraticObjective` and
:class:`~fird.objective.RootRaisedCosineQuadraticObjective` provide unit-weight
pulse-shaping targets on [0, 1]. Both accept ``rolloff`` in [0, 1], a positive
integer ``sps`` (default 2).
Both integrate the exact amplitude target analytically and take no sampling
parameters. For example, ``RootRaisedCosineQuadraticObjective(0.25, sps=4)``.
Zero rolloff gives an exact rectangular target. The integration stops at
Nyquist even if the transition extends above it.

On the transition interval, let :math:`l=(1-\alpha)/s` and
:math:`x=\pi s(f-l)/(2\alpha)`, where :math:`\alpha` is ``rolloff`` and
:math:`s` is ``sps``. The raised-cosine target is
:math:`(1+\cos x)/2`; its nonnegative square root is
:math:`\cos(x/2)` because :math:`0\leq x\leq\pi`. Products with the FIR
sine/cosine basis and the squared target have closed-form trigonometric
integrals. These produce a quadratic polynomial in the coefficient variables,
including the exact constant error term. Converting to a constraint preserves
the analytic target.

The integrated-error APIs are named ``PiecewiseQuadraticObjective`` and
``PiecewiseQuadraticConstraint``. The former ``QuadraticObjective`` and
``QuadraticConstraint`` names have been removed.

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

For sparsity applications, see :ref:`half-band-like FIR designs <ref-halfband2007>`.
:ref:`LP-based sparsity heuristics <ref-sparse2010>` provide background for
L1 surrogates and iterative coefficient selection. The L1 objective alone
minimizes the coefficient norm; the nonzero-count objective uses binary
indicators to optimize sparsity explicitly.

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

See :ref:`SPT minimization and preprocessing <ref-spt2001>` for the underlying
MILP design method.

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

Sharing methods
---------------

:class:`~fird.objective.SharingObjective` selects CSD pattern sharing,
topologically ordered adder graphs, or unordered hypergraphs through
:class:`~fird.sharing.SharingConfig`. Use ``ComplexityObjective(sharing=...)``
to include register cost. See :doc:`sharing` for candidate-space restrictions,
depth limits, hardware accounting, and examples.

API
---

.. inheritance-diagram:: fird.objective
   :parts: 1
   :top-classes: fird.objective.Objective

.. automodule:: fird.objective
   :members:
   :exclude-members: ABC, abstractmethod, magnitude_response, pairwise, deepcopy
   :undoc-members:
   :show-inheritance:
