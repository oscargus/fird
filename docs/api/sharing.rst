.. _Sharing:

Sharing methods
===============

:class:`~fird.objective.SharingObjective` jointly selects fixed-point FIR
coefficients and their shared shift-add realization.
:class:`~fird.constraint.SharingConstraint` bounds the same adder count.
Configure the search with :class:`~fird.sharing.SharingConfig`::

    from fird import SharingApproach
    from fird.sharing import SharingConfig
    from fird.objective import SharingObjective, ComplexityObjective

    graph = SharingConfig(
        approach=SharingApproach.ORDERED,
        max_adders=8,
        max_depth=3,
        max_subexpression_value=255,
        max_subexpression_terms=None,
        subexpression_values=None,
        coefficient_values=None,
        max_candidates=10_000,
        warn_missing_bounds=True,
    )
    objective = SharingObjective(config=graph)
    adder_limit = objective.to_constraint(12)
    hardware = ComplexityObjective(
        sharing=graph, adder_weight=1, register_weight=0.25
    )

``SharingObjective()`` defaults to topologically ordered adder slots. The
``sharing=None`` default on :class:`~fird.objective.ComplexityObjective`
uses independent CSD multipliers. Both objective/constraint conversions
preserve the complete configuration. Configurations are immutable snapshots
of their input collections; equal settings reuse one model block.

Choosing an approach
--------------------

.. py:class:: fird.sharing.SharingApproach

   Select the search method for :class:`~fird.sharing.SharingConfig`.
   Import the enum with ``from fird import SharingApproach``. The default is
   ``SharingApproach.ORDERED``.

Pass a :class:`~fird.sharing.SharingApproach` member or its lowercase string
value. The configuration stores the enum member in either case::

    graph = SharingConfig(approach="csd")
    assert graph.approach is SharingApproach.CSD
    assert graph.approach.value == "csd"

.. list-table:: Sharing search spaces
   :header-rows: 1
   :widths: 20 40 40

   * - ``approach``
     - Allowed construction
     - Restrictions
   * - ``CSD`` (``"csd"``)
     - Reusable canonical signed-digit patterns, each extending a smaller
       pattern by one signed digit; disjoint pattern uses cover each output.
     - Restricts sharing to CSD digit partitions.
   * - ``ORDERED`` (``"ordered"``)
     - Directly optimize adder values, operand connections, shifts, and signs.
     - Each adder takes inputs from earlier slots; values may increase or decrease.
   * - ``HYPERGRAPH`` (``"hypergraph"``)
     - General shifted additions and subtractions, represented by directed
       hyperedges from two operand fundamentals to their result.
     - No magnitude ordering. Selected edges must form an acyclic realization
       rooted at the input, enforced with depth inequalities.

The CSD method uses the :ref:`CSD pattern formulation <ref-csd2002>`.
The ordered method follows :ref:`Kumm's direct ILP formulation <ref-kumm2018>`;
the hypergraph method follows the :ref:`directed-hypergraph construction
<ref-hypergraph2008>`. Full citations are collected on the :doc:`../references`
page.

For example, the targets 13 and 15 need only two multiplier adders when
using either general graph method:

.. math::

   15x=16x-x,\qquad 13x=15x-2x.

CSD partitions need three multiplier adders for these targets. Ordering the
adder slots permits 15 to be computed before 13, regardless of their relative
magnitudes. Within the same fundamental space, depth, and adder budget, the
ordered and hypergraph methods allow the same realizations. Their MILP
formulations and performance differ. Every optimum is relative to the selected
space, depth, and response specification.

Direct adder slots
------------------

The ordered method assigns an odd integer value to every adder slot. Each
operand selects the input or an earlier active slot. Binary variables select
the shifts and signs; bounded conditional equalities keep the model linear.
The input is slot zero with value one. Intermediate values and operations are
not tabulated. Explicit value sets use selectors, and a CSD-weight restriction
introduces signed-digit variables for the slot values.

``max_adders`` limits multiplier adders for all methods, excluding structural
FIR additions. For ordered sharing it also caps the number of adder slots.
Active slots form a prefix, and their count is minimized as part of the cost.
This embeds the adder-count search in the joint FIR model rather than solving
separate feasibility problems for successive fixed adder counts.

With ``max_adders=None``, the ordered method allows one slot per non-input odd
value up to the ceiling, or per explicit allowed value. This is a safe finite
bound: repeated fundamentals
can be shared. It can produce a large model; set ``max_adders`` explicitly for
larger value spaces. Candidate guards raise an error instead of silently
restricting the slots. Tight slot-value bounds also improve the conditional
equalities' numerical scaling.

Candidate spaces and units
--------------------------

Write each coefficient as :math:`c_i=q_i2^{-F}`, where :math:`q_i` is an integer.
Graph values are positive odd fundamentals: strip the sign and all powers of
two from a nonzero :math:`q_i`. Input 1 is always available, and zero requires
no multiplier. Sign changes and shifts are free. The normalized operation is

.. math::

   w=\operatorname{odd}\!\left(\left|2^k u\pm v\right|\right).

Exact removal of powers of two is free; no rounding or truncation occurs.
The hypergraph method merges operations with the same result and operand
fundamentals into one choice, retaining a shift/sign witness for inspection.
The ordered method chooses these operations directly through slot variables.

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
        approach=SharingApproach.HYPERGRAPH,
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
operations, ordered slots/source/shift/value/digit choices, and CSD
use/construction/depth choices. Exceeding it raises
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

For ordered graphs, multiplier adders equal the number of active slots. For
hypergraphs, they equal the number of selected non-input fundamentals.
Shared outputs are computed once, with free sign/shift copies.
For CSD partitions, if :math:`E` patterns are constructed and :math:`U` total
patterns/single digits are used in coefficients, then
:math:`A_{\mathrm{mult}}=E+U-K`. Total cost adds structural additions to
multiplier additions. The zero filter costs zero.

Depth excludes symmetry and accumulation adders, whose counts remain in the
total cost. Registers, pipeline placement, word widths, and cascade hardware
are excluded by :class:`~fird.objective.SharingObjective`. ``ComplexityObjective(sharing=...)``
adds its weighted, period-scaled order/register cost.

Requirements and gain
---------------------

All methods require fixed-point coefficients and a finite search space.
Explicit native bounds are recommended. If a coefficient side is unbounded,
an explicit ``coefficient_values`` set supplies its finite endpoint where
possible. Otherwise the designer's ``bigM`` (default 100 in physical
coefficient units) supplies the missing endpoint. Existing finite endpoints
are retained. Fixed taps use their actual value without a fallback. If an
explicit endpoint lies beyond the fallback for the missing side, supply that
side or a finite coefficient set rather than clipping the explicit endpoint.
This fallback restricts the coefficient search and may still
exceed ``max_candidates``; tight explicit bounds are preferable.

A :class:`~fird.sharing.SharingBoundsWarning` is emitted once per model when
endpoints are inferred. This applies to both sharing objectives and constraints,
including sharing selected through total complexity. To silence it::

    graph = SharingConfig(approach=SharingApproach.HYPERGRAPH, warn_missing_bounds=False)
    objective = SharingObjective(config=graph)

The flag changes diagnostics only, not the inferred bounds or search results.
Standard Python warning filters can also filter :class:`~fird.sharing.SharingBoundsWarning`.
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
configurations). Ordered blocks expose ``used[slot]``, ``value[slot]``,
``depth[slot]``, and ``sources[slot, side, parent_slot]``. Sides zero and one
are the left and right operands. ``left_shift[slot, shift]`` selects the left
operand shift; ``right_shift[slot, shift]`` selects the common output downshift.
``subtract_left[slot]`` and ``subtract[slot]`` select the negative operand, with
at most one subtraction. ``outputs[tap, slot, shift, sign]`` connects a
coefficient to a signed power-of-two multiple of a slot value. Inactive slots
carry value one and depth zero and cannot be used as operands or outputs.

Hypergraph blocks expose ``available[value]``, ``depth[value]``,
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
:data:`~fird.sharing.HYPERGRAPH` constants are complete
:class:`~fird.sharing.SharingConfig` instances with default limits, not enum
members. For example, ``CSD.approach is SharingApproach.CSD``. Use the
configurations directly or customize a copy with ``dataclasses.replace``::

    from dataclasses import replace
    from fird.sharing import CSD, ORDERED, HYPERGRAPH

    objective = SharingObjective(config=CSD)
    constraint = objective.to_constraint(12)
    hardware = ComplexityObjective(sharing=HYPERGRAPH)
    bounded_search = replace(ORDERED, max_depth=3, max_subexpression_value=255)
    hardware_limit = ComplexityObjective(sharing=bounded_search).to_constraint(20)

``sharing=None`` selects independent CSD multipliers for complexity costs;
``sharing=CSD`` selects shared CSD patterns. Approach and search limits are
configured through :class:`~fird.sharing.SharingConfig`.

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
