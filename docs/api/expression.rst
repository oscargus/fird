.. _fir-interconnections:

FIR interconnections
====================

:class:`~fird.expression.FIRExpression` describes a cascade or parallel
interconnection of linear-phase FIR filters. :class:`~fird.joint.FIRView`
objects are leaves referencing :class:`~fird.joint.FIRCoefficients` banks.
:class:`~fird.joint.JointFIRDesigner` optimizes the underlying coefficients
under specifications on the stages and the complete system.

Operations and alignment
------------------------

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
     - Insert M-1 zeros between coefficients, realizing :math:`A\left(z^M\right)`.
   * - ``a.delay(N)``
     - Delay the branch input by N samples, realizing :math:`z^{-N}A\left(z\right)`.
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
by M and preserves gain. An explicit delay adds N samples and preserves gain.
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
-----------------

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
label. Reusing a view with the same input signal and interpolation factor
shares its output; using it on a different signal draws a separate block.
Each filter block includes the complete view, including its tap period and
known cascade. Interpolating coefficients changes the filter argument to
:math:`z^M` and scales delays, rather than introducing a signal-rate converter.
These are structural diagrams, available before solving; they do not display
optimized coefficient values. Layout is intended for small interconnections.

Use ``overall.to_graphviz()`` to customize the graph or export it, for example
``overall.to_graphviz().render("interconnection", format="svg")``. Explicit
rendering reports missing dependencies instead of falling back to text.

Stage and whole-system specifications
-------------------------------------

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

Response specifications may target any expression in a registered filter's
dependency graph. A subfilter need not have its own registered name unless its
response should be read separately. Bank identity shares coefficients across
all appearances, including appearances in separate cascade factors. Unused
coefficient detection visits all participating leaves.

Sampled minimax and integrated least-squares specifications retain their
existing amplitude and normalization conventions. Whole-system least squares
integrates the equivalent FIR response exactly. Products of optimized
coefficients make the optimization nonconvex, even when each stage's response
specification is linear in that stage's coefficients.

Coefficient and hardware costs and budgets belong to banks or :class:`~fird.joint.FIRView` leaves.
Composite expressions accept response specifications. In particular, applying
a direct-form FIR hardware cost to an equivalent convolved impulse response
would not describe the implemented cascade or parallel hardware.

Warm starts and nonlinear solves
--------------------------------

Supply a complete or partial mapping from bank objects to independent physical
coefficient arrays, ordered from the center outwards::

    result = designer.solve(
        initial_coefficients={a: first_start, b: second_start},
        log=True,
    )
    result = designer.solve(warm_start=True)

Values must be finite and satisfy the bank's bounds, fixed values, and
fixed-point grid. Unspecified bank entries retain current values; uninitialized
entries use a bounded, grid-compatible impulse-like default. Mapped stage and
convolved coefficients, absolute values, nonzero indicators, and response error
envelopes are initialized from the bank values. Initial responses need not
satisfy every specification; the solver may reject an infeasible incumbent.
``warm_start=True`` reuses current bank values after a solve. This reuses a
coefficient solution rather than solver search trees or dual multipliers.

The model is built entirely with Pyomo. Intermediate cascade coefficients
have bilinear convolution equalities, keeping successive stages from expanding
into high-degree polynomial products. Linear operations use expressions
without extra coefficient variables. SCIP is selected automatically for
nonlinear cascade models. Continuous and fixed-point banks can be mixed; integer
grids are enforced on the stored banks, while cascade coefficients are derived
physical values.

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

Reading results and examples
----------------------------

For a composite expression, ``get_impulse_response(name)`` returns the complete
realized impulse response, including interpolation, cascades, and leading
delay zeros. It is evaluated from the stored bank coefficients rather than
from potentially tolerance-offset solver auxiliary values. For a :class:`~fird.joint.FIRView` leaf,
the returned array remains its mapped taps; period and known cascade are
included by ``frequency_response``. Both kinds support
``frequency_response(name, frequencies, normalized=True)``.

The examples demonstrate:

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

.. automodule:: fird.expression
   :members: FIRExpression, FIRDelay
   :show-inheritance:
