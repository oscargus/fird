.. _joint-fir:

Joint FIR design
================

:class:`~fird.joint.JointFIRDesigner` optimizes several named filters using
overlapping coefficient banks. Each filter has its own tap map, gain, response
specifications, and hardware constraints. One joint solve enforces every
configuration's requirements on the underlying shared coefficients.

The :ref:`coefficient-decimation paper <ref-coefficient-decimation2012>`
motivates designing all configurations together. Joint FIR design also supports
partially shared filters, prescribed zero patterns, and fixed linear
combinations of several banks.

Views also form :doc:`filter interconnections <expression>` using cascades,
aligned parallel sums and differences, coefficient upsampling, and explicit
delays. These interconnections support nonlinear joint optimization with
coefficient warm starts and specifications on both stages and complete systems.

``solve(objective_scale=..., constraint_scale=...)`` applies temporary
:ref:`numerical scaling <solver-scaling>` to the complete joint objective and
active constraints in all view and coefficient-bank blocks. Reported objective
values retain their original units.

Coefficient banks and views
---------------------------

:class:`~fird.joint.FIRCoefficients` describes a linear-phase prototype and its
independent coefficient variables. A bank is shared by object identity: reuse
the same bank object to share coefficients. Separate banks remain independent
even with identical settings. Bounds and returned independent arrays use the
center-out ordering of :class:`~fird.bound.Bound`. Indexing and slicing a bank
instead use its full left-to-right impulse-response tap sequence, with symmetry
and antisymmetry already included.

A :class:`~fird.joint.FIRView` references a fixed tap map. For bank variables
:math:`\mathbf c`, view :math:`m` has coefficients

.. math::

   \mathbf h_m=T_m\mathbf c.

The map may select, repeat, omit, change signs, scale, or linearly combine
bank coefficients. Structural symmetry or antisymmetry is required. Invalid
maps are rejected; equality of independently allocated variables is not
assumed. Decimation offsets and prototype parity can affect symmetry.

Banks, tap maps and views have immutable settings. Cascade arrays are copied.
The designer snapshots the filter-name mapping. The same view may have several
names without creating separate view blocks.

Coefficient decimation
----------------------

.. code-block:: python

   from fird.bound import Bound
   from fird.joint import FIRCoefficients, FIRView, JointFIRDesigner
   from fird.objective import MinimaxObjective, PiecewiseLinearObjective

   prototype = FIRCoefficients(
       filter_order=12, fractional_bits=5,
       bounds=Bound(lower=-1, upper=1),
   )
   base = FIRView(prototype)
   wide2 = FIRView(prototype.decimate(2), gain=1 / 2)
   wide3 = FIRView(prototype.decimate(3), gain=1 / 3)

   def specification(factor):
       return PiecewiseLinearObjective(
           [0, 0.08 * factor, 0.25 * factor, 1],
           [1, 1, 0, 0], [1, 4], points=31,
       )

   designer = JointFIRDesigner(
       {"base": base, "wide2": wide2, "wide3": wide3},
       MinimaxObjective([
           base.objective(specification(1)),
           wide2.objective(specification(2)),
           wide3.objective(specification(3)),
       ]),
   )
   designer.solve(log=True)
   h2 = designer.get_impulse_response("wide2")

``decimate(D, offset=0)`` returns ``h[offset::D]``, removing the omitted taps
and compacting the time axis. ``mask_every(D, offset=0)`` retains those taps
at their original positions and replaces the others by zeros. Masking produces
spectral replicas; compaction changes the response's frequency scale. The
bandwidth-widening interpretation depends on avoiding interfering aliases.
Supply response requirements for every view explicitly.

``gain`` uses the existing FIR normalization convention: specifications target
the actual response divided by gain. Setting ``gain=1/D`` therefore evaluates
the response after nominal compensation by D. Returned coefficients remain
exact shared selections, without an implicit output multiplier. The gain
compensation hardware is excluded from cost, as in single-filter designs.

See :ref:`sphx_glr_examples_jointfir.py` for an executable example and a denser
frequency-grid check.

Partial sharing
---------------

Explicit references can mix several banks. For example::

    shared = FIRCoefficients(2, bounds=Bound(lower=-1, upper=1))
    private = FIRCoefficients(0, bounds=Bound(lower=-1, upper=1))
    first = FIRView(shared)
    second = FIRView.from_taps([
        shared[0], private[0], shared[0],
    ])

The outer taps are shared with the first filter; the center coefficient is
private. References also support expressions such as
``shared[1] + 0.5 * private[0]``. Nonzero numeric constants and products of
optimized coefficients are excluded. Zero and None both specify a zero tap.

Objective, constraint, and hardware scopes
------------------------------------------

Bind existing FIR specifications using ``view.objective(spec)`` and
``view.constraint(spec)``. Bound objectives support the existing weighted sums,
minimax combinations, and supported objective/constraint conversions. For
example, ``2 * base.objective(error) + wide2.objective(other_error)`` minimizes
a weighted sum, while ``MinimaxObjective([...])`` minimizes the largest
component. All constraints must be explicitly bound to a participating view
or bank. Zero-weight objective components impose no auxiliary requirements.

Response objectives include sampled minimax and analytically integrated
least squares. Quadratic constraints retain their existing analytic semantics.
Continuous linear models use HiGHS automatically; quadratic constraints or
mixed-integer quadratic objectives select SCIP. The common
:doc:`solver logging interface <designer>` accepts ``log`` and ``verbose``.

Costs and budgets have explicit scopes:

* ``bank.objective(SPTTermObjective())`` counts each independent stored
  coefficient once, regardless of the number of views or references.
* Bank L1 and squared L2 objectives and constraints count all taps of the bank's
  own impulse response by default. Set ``whole_filter=False`` to count unique
  independent bank entries. Nonzero costs count independent bank entries.
  Bank SPT constraints support total and per-entry
  budgets. Use ``bank.constraint(...)`` for budgets.
  :class:`~fird.objective.L2CoefficientsObjective` and
  :class:`~fird.constraint.L2CoefficientsConstraint` preserve ``whole_filter``:
  True includes symmetry copies of the bank's own impulse response.
* ``bank.objective(SharingObjective(config=config))`` prices one shared
  multiplier graph for the bank. At bank scope its cost and matching
  :class:`~fird.constraint.SharingConstraint` budget exclude structural FIR additions.
* ``view.objective(ComplexityObjective(...))`` prices that view's FIR hardware,
  including its structural additions and register cost. View-scoped sharing
  includes structural adders as usual. Separate view costs are separate
  realizations; coefficient sharing alone does not assert shared hardware.

For example::

    from fird.objective import SPTTermObjective
    from fird.constraint import SPTTermConstraint

    coefficient_cost = prototype.objective(SPTTermObjective())
    coefficient_budget = prototype.constraint(SPTTermConstraint(max_terms=20))

Frequency objectives and structural hardware costs belong to views. Banks
accept L1, nonzero, SPT, and sharing objectives, including their compound
forms; structural complexity and filter-order objectives require a view.

Fixed-point grids and statistics
--------------------------------

Each bank owns its precision. Different banks can use different precisions
or continuous coefficients. All references use physical coefficient units.
A view formed entirely from fixed-point banks uses the common grid implied by
the exact binary values of its fixed weights. Power-of-two scaling gives
simple grid changes. Other floating-point weights can imply many fractional
bits and poor numerical scaling. A view involving continuous coefficients is
continuous, while its quantized source banks retain their integer variables.

SPT and sharing costs require a fixed-point target with finite bounds. Bank
bounds supply valid interval bounds for mapped view coefficients. Additional
``FIRView(bounds=...)`` intervals constrain the mapped coefficients themselves.
Known-zero combinations and singleton intervals are fixed during construction.

``designer.get_coefficients(bank)`` returns independent physical bank values.
Bank coefficients absent from every supplied view are fixed to zero, including
when they appear in a bank-level cost or budget. Construction emits
:class:`~fird.joint.UnusedCoefficientWarning`, listing the affected bank variables
in center-out order. Bounds excluding zero raise ``ValueError``. This also applies
to joint coefficient bound solves, which return zero endpoints for unused values.
The structural zero center of an antisymmetric filter does not trigger a warning.
The warning can be silenced with the standard Python warning filter::

    import warnings
    from fird.joint import UnusedCoefficientWarning

    warnings.filterwarnings("ignore", category=UnusedCoefficientWarning)

``designer.get_coefficient_statistics(bank, max_spt_terms=...)`` reports one
candidate-count entry per independent bank coefficient using the existing
:func:`~fird.util.coefficient_value_statistics` recurrence. It does not duplicate
statistics for aliases in other filters. Counts describe intervals and do not
encode joint response correlations or graph realizability.

Joint coefficient bounds
------------------------

:class:`~fird.joint.JointFIRBoundSolver` minimizes and maximizes each independent
bank coefficient under all supplied view and bank constraints::

    from fird.joint import JointFIRBoundSolver
    from fird.constraint import LinearConstraint

    requirements = [
        base.constraint(LinearConstraint([0], [1], [0.1])),
        wide2.constraint(LinearConstraint([0], [1], [0.1])),
    ]
    bound_solver = JointFIRBoundSolver(
        {"base": base, "wide2": wide2}, requirements,
    )
    bound_solver.solve(log=True)
    tightened = bound_solver.to_bound()
    final = JointFIRDesigner(
        {"base": base, "wide2": wide2}, coefficient_cost, requirements,
        bounds=tightened,
    )

Exported bounds are keyed by bank identity. Reuse the same bank objects in
the final design and retain the original requirements. The original banks
are not modified. Bounds describe actual physical coefficients and are valid
for the joint feasible set within solver tolerances. An infeasible, unbounded,
or nonoptimal endpoint prevents bound export. Each endpoint can correspond to
a different feasible family of filters.

Reading results and scope
-------------------------

``get_impulse_response(name)`` returns physical view taps, retaining their
gain. ``frequency_response(name, frequencies, normalized=True)`` evaluates
the gain-normalized complex response, including the view's period and known
cascade. ``objective_value`` is the complete weighted or minimax cost.
Check solver termination before reading results. Sampled specifications still
need validation between design points.

This interface supports fixed mappings, fixed gains, and structurally
linear-phase FIR views and interconnections. Optimized tap placement, adaptive
gains, and arbitrary nonlinear-phase responses are outside its scope.

API
---

.. automodule:: fird.joint

Designer
^^^^^^^^

.. autoclass:: fird.joint.JointFIRDesigner
   :members:
   :show-inheritance:

Other
^^^^^

.. autoclass:: fird.joint.FIRCoefficients
   :members:
   :show-inheritance:

.. autoclass:: fird.joint.FIRTapMap
   :members:
   :show-inheritance:

.. autoclass:: fird.joint.FIRView
   :members:
   :show-inheritance:

.. autoclass:: fird.joint.JointFIRBoundSolver
   :members:
   :show-inheritance:

.. autoclass:: fird.joint.UnusedCoefficientWarning
   :members:
   :show-inheritance:
