.. _Sharing:

Sharing methods
===============

:class:`~fird.objective.SharingObjective` jointly selects fixed-point FIR
coefficients and their shared shift-add realization.
:class:`~fird.constraint.SharingConstraint` bounds the same adder count.
Configure the search with :class:`~fird.sharing.SharingConfig`::

    from fird.sharing import SharingConfig
    from fird.objective import SharingObjective, ComplexityObjective

    graph = SharingConfig(
        approach="ordered",
        max_depth=3,
        max_subexpression_value=255,
        max_subexpression_terms=None,
        subexpression_values=None,
        coefficient_values=None,
        max_candidates=10_000,
        warn_missing_bounds=True,
    )
    objective = SharingObjective(graph=graph)
    adder_limit = objective.to_constraint(12)
    hardware = ComplexityObjective(
        sharing=graph, adder_weight=1, register_weight=0.25
    )

``SharingObjective()`` defaults to magnitude-ordered adder graphs. The
``sharing=None`` default on :class:`~fird.objective.ComplexityObjective`
uses independent CSD multipliers. Both objective/constraint conversions
preserve the complete configuration. Configurations are immutable snapshots
of their input collections; equal settings reuse one model block.

Choosing an approach
--------------------

.. list-table:: Sharing search spaces
   :header-rows: 1
   :widths: 15 45 40

   * - ``approach``
     - Allowed construction
     - Restrictions
   * - ``"csd"``
     - Reusable canonical signed-digit patterns, each extending a smaller
       pattern by one signed digit; disjoint pattern uses cover each output.
     - Restricts sharing to CSD digit partitions.
   * - ``"ordered"``
     - General shifted additions and subtractions of available fundamentals.
     - Both operand fundamentals must be smaller than the result.
   * - ``"hypergraph"``
     - General shifted additions and subtractions, represented by directed
       hyperedges from two operand fundamentals to their result.
     - No magnitude ordering. Selected edges must form an acyclic realization
       rooted at the input, enforced with depth inequalities.

The CSD method uses the pattern formulation of
`Gustafsson and Wanhammar, MWSCAS 2002
<https://doi.org/10.1109/MWSCAS.2002.1186957>`__.
The unordered formulation uses the directed-hypergraph/Steiner construction
approach of `Gustafsson, Asilomar 2008
<https://doi.org/10.1109/ACSSC.2008.5074738>`__, with explicit finite candidate
enumeration and jointly selected coefficient outputs.

For example, the targets 13 and 15 need only two multiplier adders when
magnitude ordering is removed:

.. math::

   15x=16x-x,\qquad 13x=15x-2x.

The ordered and CSD methods need three multiplier adders for these targets.
The default ordered approach balances model size and the broader search
available beyond CSD partitions. Hypergraph searches may be substantially
larger. Every optimum is relative to the selected candidate space, depth,
and response specification; no unrestricted global hardware optimum is claimed.

Candidate spaces and units
--------------------------

Write each coefficient as :math:`c_i=q_i2^{-F}`, where :math:`q_i` is an integer.
Graph values are positive odd fundamentals: strip the sign and all powers of
two from a nonzero :math:`q_i`. Input 1 is always available, and zero requires
no multiplier. Sign changes and shifts are free. The normalized operation is

.. math::

   w=\operatorname{odd}\!\left(\left|2^k u\pm v\right|\right).

Exact removal of powers of two is free; no rounding or truncation occurs.
Equivalent operations with the same result and operand fundamentals share
one choice, retaining a shift/sign witness for inspection.

``max_subexpression_value`` is an inclusive ceiling on these odd values.
For general graphs, its default is :math:`2^B-1`, where :math:`B` is the
largest candidate coefficient magnitude's integer bit length. An explicit
``subexpression_values`` collection instead supplies the candidate values;
an explicit ceiling intersects it. Increase the ceiling or supply larger
values to explore intermediate overshoot. General graph outputs must also
belong to this fundamental space. For CSD sharing these options restrict the
reusable pattern library; coefficient outputs remain sums of permitted
patterns and individual signed digits.

``max_subexpression_terms`` limits the CSD weight of candidate fundamentals
or reusable patterns. It does not force a general graph to realize them using
CSD additions. ``coefficient_values`` instead limits actual signed integer
grid values, including their shifts. It accepts a global collection or a
mapping from independent center-out tap indices to collections::

    graph = SharingConfig(
        approach="hypergraph",
        max_depth=2,
        subexpression_values=[3, 5, 13, 15],
        coefficient_values={0: [13, 15], 1: [-30, -26]},
    )

Unspecified mapping entries keep their native intervals. All candidate
restrictions intersect coefficient bounds and other constraints. Unknown
tap indices raise ValueError. An empty feasible output set makes the model
infeasible. A fixed coefficient outside the chosen space is not silently
replaced by another value.

Use :class:`~fird.bound.Bound` for physical coefficient intervals and
:class:`~fird.constraint.SPTTermConstraint` for CSD-weight limits on actual
coefficients. The latter remains meaningful for all graph methods but is
distinct from graph adder cost. Coefficient-value statistics count actual
grid integers; they do not prove graph realizability or account for joint
response constraints.

``max_candidates`` guards each family of candidate values, output choices,
operations, and CSD use/construction/depth choices. Exceeding it raises
ValueError during construction; candidates are never silently truncated.
Tight bounds, explicit value sets, and term limits reduce search size.

Depth and hardware counts
-------------------------

``max_depth`` bounds serial multiplier-adder stages from input to every
coefficient output. Input depth is zero; an enabled adder is at least one
stage deeper than both operands. Zero permits only zero and signed powers
of two. None imposes no user depth limit, while still excluding cycles.
For CSD partitions, depth also includes the binary tree combining pattern
uses into each coefficient; limiting only reusable-pattern depth would
underestimate this path.

Let :math:`K` count nonzero independent coefficients, :math:`P` count active
symmetry pairs, and :math:`a=\mathbf{1}_{K>0}`. Structural additions number

.. math::

   A_{\mathrm{struct}}=P+K-a.

For general graphs, multiplier adders equal the number of selected non-input
fundamentals. Shared outputs are computed once, with free sign/shift copies.
For CSD partitions, if :math:`E` patterns are constructed and :math:`U` total
patterns/single digits are used in coefficients, then
:math:`A_{\mathrm{mult}}=E+U-K`. Total cost adds structural additions to
multiplier additions. The zero filter costs zero.

Depth excludes symmetry and accumulation adders, whose counts remain in the
total cost. Registers, pipeline placement, word widths, and cascade hardware
are excluded by ``SharingObjective``. ``ComplexityObjective(sharing=...)``
adds its weighted, period-scaled order/register cost.

Requirements and gain
---------------------

All methods require fixed-point coefficients and a finite search space.
Explicit native bounds are recommended. If a coefficient side is unbounded,
an explicit ``coefficient_values`` set supplies its finite endpoint where
possible. Otherwise the designer's ``bigM`` (default 100 in physical
coefficient units) supplies the missing endpoint. Existing finite endpoints
are retained. This fallback restricts the coefficient search and may still
exceed ``max_candidates``; tight explicit bounds are preferable.

A :class:`~fird.sharing.SharingBoundsWarning` is emitted once per model when
endpoints are inferred. This applies to both sharing objectives and constraints,
including sharing selected through total complexity. To silence it::

    graph = SharingConfig(approach="hypergraph", warn_missing_bounds=False)
    objective = SharingObjective(graph=graph)

The flag changes diagnostics only, not the inferred bounds or search results.
Standard Python warning filters can also filter ``SharingBoundsWarning``.
Use :class:`~fird.bound.BoundSolver` to tighten bounds when useful, retaining
the original response constraints. Linear specifications give MILPs;
quadratic constraints retain their solver requirements.

``unity_gain=False`` is supported for sharing minimization. Graph values and
CSD/SPT counts describe actual coefficient integers; response requirements
are normalized by the adapted gain. Use the same gain settings when computing
bounds and statistics. See :doc:`designer`.

Inspecting the solution
-----------------------

General graph blocks are named ``Sharing`` (with suffixes for different
configurations). They expose ``available[value]``, ``depth[value]``,
``operations[result, smaller_operand, larger_operand]``, and
``outputs[tap, signed_grid_value]``. The parent ordering in an operation key
only removes duplicate choices; it does not order operands relative to the
result. ``operation_values[key]`` contains a witness
``(left, shift, sign, right, right_shift)`` satisfying
``abs((left << shift) + sign*right) == result << right_shift``.
``multiplier_adders``, ``structural_adders``, and ``total_adders`` give the costs.

CSD blocks are named ``SharedSubexpressions`` and expose ``available`` patterns
and ``uses[tap, sign, shift, pattern]``. Depth-limited searches also expose
pattern ``depth`` and ``construction`` choices. Equal configurations reuse
one block; different configurations have separate realization models.

Named configurations
--------------------

The immutable :data:`~fird.sharing.CSD`, :data:`~fird.sharing.ORDERED`, and
:data:`~fird.sharing.HYPERGRAPH` constants select each approach with default
limits. Use them directly or customize a copy with ``dataclasses.replace``::

    from dataclasses import replace
    from fird.sharing import CSD, ORDERED, HYPERGRAPH

    objective = SharingObjective(graph=CSD)
    constraint = objective.to_constraint(12)
    hardware = ComplexityObjective(sharing=HYPERGRAPH)
    bounded_search = replace(ORDERED, max_depth=3, max_subexpression_value=255)
    hardware_limit = ComplexityObjective(sharing=bounded_search).to_constraint(20)

``sharing=None`` selects independent CSD multipliers for complexity costs;
``sharing=CSD`` selects shared CSD patterns. Approach and search limits are
configured through ``SharingConfig``.

See :ref:`sphx_glr_examples_subexpressionsharing.py` for an executable example.

Configuration API
-----------------

.. autoclass:: fird.sharing.SharingConfig
   :members:

.. autoclass:: fird.sharing.SharingBoundsWarning

.. autodata:: fird.sharing.CSD
   :no-value:

.. autodata:: fird.sharing.ORDERED
   :no-value:

.. autodata:: fird.sharing.HYPERGRAPH
   :no-value:
