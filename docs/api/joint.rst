.. _joint-fir:

Joint FIR design
================

Joint FIR design lets several filters share coefficients while meeting
different response requirements. Each named filter can be a view of a
coefficient bank or an interconnection of views.

**Objectives**

:doc:`FIR objectives <objective>`

**Constraints**

:doc:`FIR constraints <constraint>`

**Designer**

* :class:`~fird.joint.JointFIRDesigner` optimizes all named filters together,
  enforcing each filter's requirements on the underlying coefficient banks.
* :class:`~fird.joint.JointFIRBoundSolver` finds the feasible range of each
  independent bank coefficient under all filters' constraints.

**Building blocks**

* :class:`~fird.joint.FIRCoefficients` defines a bank of independent
  coefficients. Reuse the same bank to share taps across filters.
* :class:`~fird.joint.FIRTapMap` selects or linearly combines coefficients
  from one or more banks to form an impulse response.
* :class:`~fird.joint.FIRView` turns a tap map into a filter with its own
  response objectives and constraints.
* :class:`~fird.expression.FIRExpression` represents cascades, parallel
  sums and differences, delays, and coefficient upsampling.
* :class:`~fird.expression.FIRDelay` supplies a fixed delay with optional
  gain for a parallel or complementary branch.

The :ref:`coefficient-decimation paper <ref-coefficient-decimation2012>`
motivates designing all configurations together. Joint FIR design also supports
partially shared filters, prescribed zero patterns, and fixed linear
combinations of several banks.

Real linear-phase views form :ref:`fir-interconnections` using cascades,
aligned parallel sums and differences, coefficient upsampling, and explicit
delays. These interconnections support nonlinear joint optimization with
coefficient warm starts and specifications on both stages and complete systems.

Complex banks support fixed mappings and fixed gains, including separate
specifications at positive and negative frequencies. Optimized tap placement
and adaptive gains are outside the scope of joint design.

A bound on a :class:`~fird.objective.MinimaxObjective` can replace the
objective itself: pass ``old_objective.to_constraint(bound)`` among the
constraints of the new design. The cap uses the units of the original
objective expression, including squared units for squared-error terms.
Bindings on constituent views, cascades or coefficient banks are preserved.

Coefficient banks and views
---------------------------

:class:`~fird.joint.FIRCoefficients` describes an FIR prototype and its
independent coefficient variables. A bank is shared by object identity: reuse
the same bank object to share coefficients. Separate banks remain independent
even with identical settings. Bounds and returned independent arrays use the
center-out ordering of :class:`~fird.bound.Bound` for symmetry-reduced banks,
and causal order for unrestricted banks. Indexing and slicing a bank
instead use its full left-to-right impulse-response tap sequence, with symmetry
and antisymmetry already included.

A :class:`~fird.joint.FIRView` references a fixed tap map. For bank variables
:math:`\mathbf c`, view :math:`m` has coefficients

.. math::

   \mathbf h_m=T_m\mathbf c.

The map may select, repeat, omit, change signs, scale, or linearly combine
bank coefficients. Real-only views require structural symmetry or antisymmetry
by default. Use ``allow_asymmetric=True`` on a view for full-response design
with unrestricted real tap maps. To allocate independent real coefficients
without mirroring them, use ``symmetry="none"`` on the bank as well.
Neither option forbids a symmetric solution. Linear-phase interconnections
still require structural symmetry. Equality of independently allocated
variables is not assumed. Decimation offsets and prototype parity can affect symmetry.
Alternatively, pass ``required_symmetry="even"`` or ``"odd"`` on a view:
the designer then enforces the reflections as linear constraints on the
underlying taps. Signed-amplitude specifications use that enforced symmetry.

The bank accepts a :class:`~fird.domain.CoefficientDomain` member or its
lowercase string value. For example,
``bank = FIRCoefficients(7, coefficient_domain=CoefficientDomain.COMPLEX)``
defines eight independent complex taps. ``FIRView(bank)`` and
``FIRView(bank.decimate(2))`` share both components at the selected indices.
Bind :class:`~fird.objective.ResponseLeastSquaresObjective` or
:class:`~fird.constraint.ResponseErrorConstraint` to each view on its own
signed frequency grid. Bounds use :class:`~fird.bound.ComplexBound` in
physical units; the bank's fractional precision applies to both components.
Complex banks support nonzero, norm and SPT specifications, not real FIR
hardware costs or signed-amplitude specifications. Use named views rather
than linear-phase interconnection or multirate expressions for complex banks.

Banks, tap maps and views have immutable settings. Cascade arrays are copied.
The designer snapshots the filter-name mapping. The same view may have several
names without creating separate view blocks.

Coefficient decimation
^^^^^^^^^^^^^^^^^^^^^^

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

   def specification(factor: int) -> PiecewiseLinearObjective:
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
frequency-grid check. :ref:`sphx_glr_examples_jointnyquist.py` compares shared
and separately optimized taps for half-band and fourth-band Nyquist filters.

Partial sharing
^^^^^^^^^^^^^^^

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

.. _fir-interconnections:

FIR interconnections
--------------------

:class:`~fird.expression.FIRExpression` describes a cascade or parallel
interconnection of linear-phase FIR filters. :class:`~fird.joint.FIRView`
objects are leaves referencing :class:`~fird.joint.FIRCoefficients` banks.
:class:`~fird.joint.JointFIRDesigner` optimizes the underlying coefficients
under specifications on the stages and the complete system.

Operations and alignment
^^^^^^^^^^^^^^^^^^^^^^^^

All expressions describe filters at a common signal sample rate:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Expression
     - Meaning
   * - ``a * b``
     - Cascade; convolve the physical impulse responses.
   * - ``a + b``, ``a - b``
     - Parallel branches driven by the same input.
   * - ``a.upsample(M)``
     - Insert :math:`M-1` zeros between coefficients, realizing :math:`A\left(z^M\right)`.
   * - ``a.delay(N)``
     - Delay the branch input by :math:`N` samples, realizing :math:`z^{-N}A\left(z\right)`.
   * - ``FIRDelay(N, gain=1)``
     - Fixed pure delay with the specified physical impulse amplitude.
   * - ``scale * a``
     - Multiply physical taps by a fixed finite real number.

Coefficient upsampling does not introduce a multirate signal-processing node.
No trailing zeros are inserted after the last coefficient. Delays must be
nonnegative integers; upsampling factors must be positive integers.

Parallel addition and subtraction raise ``ValueError`` unless the branches
have the same structural group delay, normalization gain, and symmetry type.
Group delays are compared exactly in half-sample units. Gain comparisons allow
relative roundoff of :math:`10^{-12}`. Align branches explicitly with
``delay`` or scalar multiplication. Padding between equally delayed branches
of different support lengths only expresses their existing alignment.

Cascade group delays add and gains multiply. Upsampling multiplies group delay
by :math:`M` and preserves gain. An explicit delay adds :math:`N` samples and preserves gain.
Parallel combinations retain the common normalization gain; their physical
amplitudes add or subtract. A nonzero scalar multiplies normalization gain by
its absolute value. Negative scalars also reverse response sign; a zero scalar
retains the input normalization gain. Specifications use physical response
divided by the expression's gain, consistently with :class:`~fird.joint.FIRView`.

Expressions retain linear-phase symmetry structurally. A cascade of two
antisymmetric filters is symmetric; their convolution determines its response
sign. A known ``FIRView(cascade_filter=...)`` must itself have structural
symmetry or antisymmetry when the view is used in an interconnection.

Graphical display
^^^^^^^^^^^^^^^^^

Expressions provide an SVG representation in Jupyter and other frontends
supporting IPython SVG rich display. Install ``fird[visualization]`` and the
Graphviz application, with its ``dot`` executable on ``PATH``. If either is
unavailable, automatic display falls back to the ordinary text representation.

For example, evaluate the last line in a notebook cell::

    from fird.expression import FIRDelay
    from fird.joint import FIRCoefficients, FIRView

    prototype = FIRView(FIRCoefficients(4)).upsample(3)
    mask = FIRView(FIRCoefficients(2))
    overall = prototype * mask + (FIRDelay(6) - prototype) * mask
    overall

The diagram shows signal flow from left to right, including signed summing
inputs, physical multipliers, and delays. Each distinct view receives a filter
label. By default this is a numeric index. Pass ``name="proto"`` to
:class:`~fird.joint.FIRView` for :math:`H_{\mathrm{proto}}(z)`, or
``name="G_1"`` for :math:`G_1(z)`. Reusing a view with the same input signal
and interpolation factor shares its output; using it on a different signal
draws a separate block.
Each filter block includes the complete view, including its tap period and
known cascade. Interpolating coefficients changes the filter argument to
:math:`z^M` and scales delays, rather than introducing a signal-rate converter.
These are structural diagrams, available before solving; they do not display
optimized coefficient values. Layout is intended for small interconnections.

Use ``overall.to_graphviz()`` to customize the graph or export it, for example
``overall.to_graphviz().render("interconnection", format="svg")``. Explicit
rendering reports missing dependencies instead of falling back to text.

Objective, constraint, and hardware scopes
------------------------------------------

Bind existing FIR specifications using ``view.objective(spec)`` and
``view.constraint(spec)``. Bound objectives support the existing weighted sums,
minimax combinations, and supported objective/constraint conversions. For
example, ``2 * base.objective(error) + wide2.objective(other_error)`` minimizes
a weighted sum, while ``MinimaxObjective([...])`` minimizes the largest
component. Bind each constraint explicitly to a participating bank, view, or
composite expression. Zero-weight objective components impose no auxiliary
requirements.

Stage and whole-system specifications
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Response specifications may target any expression in a registered filter's
dependency graph. A subfilter need not have its own registered name unless its
response should be read separately. Bank identity shares coefficients across
all appearances, including appearances in separate cascade factors. Unused
coefficient detection visits all participating leaves.

For example::

    from fird.bound import Bound
    from fird.joint import FIRCoefficients, FIRView, JointFIRDesigner

    a = FIRCoefficients(16, bounds=Bound(lower=-1, upper=1))
    b = FIRCoefficients(12, bounds=Bound(lower=-1, upper=1))
    first, second = FIRView(a), FIRView(b)
    overall = first.upsample(3) * second
    designer = JointFIRDesigner(
        {"first": first, "second": second, "overall": overall},
        overall.objective(overall_error),
        [first.constraint(stage_requirement),
         overall.constraint(overall_requirement)],
    )

Sampled minimax and integrated least-squares specifications retain their
existing amplitude and normalization conventions. Whole-system least squares
integrates the equivalent FIR response exactly. Products of optimized
coefficients make the optimization nonconvex, even when each stage's response
specification is linear in that stage's coefficients.

Coefficient and hardware costs
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Coefficient and hardware costs and budgets belong to banks or :class:`~fird.joint.FIRView` leaves.
Composite expressions accept response specifications. In particular, applying
a direct-form FIR hardware cost to an equivalent convolved impulse response
would not describe the implemented cascade or parallel hardware.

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

Banks accept L1, squared L2, nonzero, SPT, and sharing objectives, including
their supported compound forms. Structural complexity and filter-order
objectives require a view.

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
Sparsity costs and budgets use these intervals before resorting to ``bigM``.
A fixed tap, or a tap whose interval excludes zero, needs no fallback.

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

Solving the joint model
-----------------------

Response objectives include sampled minimax and analytically integrated
least squares. Quadratic constraints retain their existing analytic semantics.
Continuous linear models use HiGHS automatically; quadratic constraints or
mixed-integer quadratic objectives select SCIP. The common
:doc:`solver logging interface <designer>` accepts ``log`` and ``verbose``.

``solve(objective_scale=..., constraint_scale=...)`` applies temporary
:ref:`numerical scaling <solver-scaling>` to the complete joint objective and
active constraints in all view and coefficient-bank blocks. Reported objective
values retain their original units.

The model is built entirely with Pyomo. Intermediate cascade coefficients
have bilinear convolution equalities, keeping successive stages from expanding
into high-degree polynomial products. Linear operations use expressions
without extra coefficient variables. SCIP is selected automatically for
nonlinear cascade models. Continuous and fixed-point banks can be mixed; integer
grids are enforced on the stored banks, while cascade coefficients are derived
physical values.

Warm starts and nonlinear solves
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For continuous nonlinear joint designs, Ipopt can seek a local solution from
a stage-design warm start. It does not certify a global optimum or enforce
integer coefficient grids. Keep SCIP for mixed-integer designs or when a
global lower bound matters. The reconfigurable Nyquist example prefers Ipopt
when its executable is on the path; other designers retain their defaults.

The optional extra installs the AMPL module manager from PyPI, not the
Ipopt executable. On Linux or macOS, with a virtual environment activated,
install the COIN module and link its executable into the environment once::

    python -m pip install "fird[ipopt]"
    python -m amplpy.modules install coin
    ln -s "$(python -m amplpy.modules find ipopt)" "$VIRTUAL_ENV/bin/ipopt"
    ipopt -v
    python examples/reconfigurablenyquist.py

Use ``".[ipopt]"`` in place of ``"fird[ipopt]"`` when installing a checkout.
If Ipopt is already on your path (for example via conda-forge), no AMPL
module or link is needed. Alternatively, on any supported platform, run
``python -m amplpy.modules run python examples/reconfigurablenyquist.py``
after installing the module, without creating a link. Select
it explicitly with ``designer.solve("ipopt", initial_coefficients=initial)``.
See the `AMPL solver module instructions <https://dev.ampl.com/ampl/python/modules.html>`_.

Supply a complete or partial mapping from bank objects to independent physical
coefficient arrays, ordered from the center outwards::

    result = designer.solve(
        initial_coefficients={a: first_start, b: second_start},
        log=True,
    )
    result = designer.solve(warm_start=True)

Values must be finite and satisfy the bank's bounds, fixed values, and
fixed-point grid. Unspecified bank entries retain current values; uninitialized
entries use a bounded, grid-compatible impulse-like default. A supplied value
within roundoff tolerance of a fixed tap leaves the tap unchanged. Roundoff
just outside an unfixed tap's bounds is clamped to the corresponding endpoint.
Mapped stage and
convolved coefficients, absolute values, nonzero indicators, and response error
envelopes are initialized from the bank values. Initial responses need not
satisfy every specification; the solver may reject an infeasible incumbent.
``warm_start=True`` reuses current bank values after a solve. This reuses a
coefficient solution rather than solver search trees or dual multipliers.

For SCIP's direct interface, initialized continuous and integer variables are
submitted using its solution API. Other solver interfaces use their supported
Pyomo warm-start mechanism; NL interfaces include initialized continuous values
in the model file. Actual start acceptance and benefit depend on feasibility
and solver support. See the `Pyomo solver initialization documentation
<https://pyomo.readthedocs.io/en/stable/howto/solver_recipes.html#warm-starts>`_
and `SCIP solution interface
<https://pyscipopt.readthedocs.io/en/stable/api/model.html#pyscipopt.Model.addSol>`_.

Finite bank bounds help nonlinear solving and limit reciprocal rescaling
between cascade stages. Stage response constraints can provide further
normalization. A configured solver may limit solve time::

    import pyomo.environ as pyo

    solver = pyo.SolverFactory("scip_direct")
    solver.options["limits/time"] = 15
    result = designer.solve(solver, initial_coefficients=initial)
    print(result.solver.termination_condition)

Always inspect termination. A feasible solution at a time limit does not prove
global optimality. Local nonlinear solvers supplied through Pyomo likewise
cannot certify a global optimum. Validate sampled response constraints on a
denser grid after design.

Reading results
---------------

``designer.get_coefficients(bank)`` returns independent physical bank values.

For a view, ``get_impulse_response(name)`` returns physical mapped taps, retaining
their gain. For a composite expression, the same method returns the complete
realized impulse response, including interpolation, cascades, and leading
delay zeros. It is evaluated from the stored bank coefficients rather than
from potentially tolerance-offset solver auxiliary values.

For both views and composite expressions,
``frequency_response(name, frequencies, normalized=True)`` evaluates the
gain-normalized complex response, including each view's period and known
cascade. ``objective_value`` is the complete weighted or minimax cost.

Gallery examples
----------------

* :ref:`sphx_glr_examples_multistageinterpolation.py`: final simultaneous
  refinement after alternating stage designs.
* :ref:`sphx_glr_examples_tappedcascade.py`: a delay-aligned tapped cascade with
  a supplied or jointly optimized repeated subfilter.
* :ref:`sphx_glr_examples_interpolatedfir.py`: an interpolated prototype and an
  image-suppression filter, with stage and whole-system passband constraints.
* :ref:`sphx_glr_examples_frequencyresponsemasking.py`: two aligned masking
  branches using a complementary delayed model response.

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

Interconnection expressions
^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. automodule:: fird.expression
   :members: FIRExpression, FIRDelay
   :show-inheritance:
