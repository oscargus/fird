Designer
========

A designer chooses filter coefficients to minimize an :doc:`objective` while
satisfying each :doc:`constraint`. Choose a designer based on the filter
structure and the sample rates in the signal path.

**FIR filters and Farrow structures**

* :class:`~fird.designer.FIRDesigner` optimizes one FIR filter, either on its
  own or in cascade with a known FIR or IIR filter. Choose the tap symmetry
  and coefficient precision when constructing the designer.
* :class:`~fird.joint.JointFIRDesigner` optimizes multiple FIR filters
  together, including filters that share coefficients or form a cascade.
* :class:`~fird.farrow.FarrowDesigner` jointly optimizes the FIR branches
  of a polynomial Farrow filter for a range of delays.

**Multirate signal paths**

* :class:`~fird.multirate.MultirateComponentMinimaxDesigner` minimizes the
  largest absolute error across the real and imaginary components of all
  sampled responses.
* :class:`~fird.multirate.MultirateComponentQuadraticDesigner` minimizes
  the weighted sum of squared complex errors across all sampled responses.

See :doc:`/frequency-units` for local Nyquist units and optional physical sample rates.

Tap symmetry
------------

Pass a :class:`~fird.symmetry.Symmetry` member or its lowercase string
value. For example, ``symmetry="odd"`` and ``symmetry=Symmetry.ODD``
both select antisymmetric taps. The designer stores the resolved enum
member, even when the argument is a string or omitted.

.. code-block:: python

   from fird import Symmetry
   from fird.designer import FIRDesigner
   from fird.objective import L1CoefficientsObjective

   designer = FIRDesigner(4, L1CoefficientsObjective(), symmetry="odd")
   assert designer.symmetry is Symmetry.ODD
   assert designer.symmetry.value == "odd"

.. py:class:: fird.symmetry.Symmetry

   Import this enum with ``from fird import Symmetry``. The FIR tap modes are
   ``NONE`` (independent taps), ``EVEN`` (mirror), ``ODD`` (negate the mirror),
   and ``CONJUGATE`` (conjugate the mirror).

   ``ALTERNATING`` is a shorthand for alternating even and odd Farrow
   branches. ``ZERO`` identifies an all-zero branch or output phase in
   fast FIR analysis; it is not a design option.

.. _fir-constraint-scope:

Designed-stage and total-filter constraints
-------------------------------------------

The distinction between stage and cascade only makes sense when
``cascade_filter`` is not ``None``. Without a known cascade, use the ordinary
``constraints`` argument.

Use ``designed_constraints`` for a mask on the stage being optimized and
``total_constraints`` for a mask on the complete filter. Both can be active
in the same solve. Both use the same output-clock frequency axis and gain.
For designed taps :math:`h_n`, tap period :math:`P`, known cascade response
:math:`C\left(f\right)`, and gain :math:`g`, the full complex responses are

.. math::

   D\left(f\right) = \frac{1}{g}\sum_n h_n e^{-j\pi f Pn},
   \qquad T\left(f\right) = D\left(f\right) C\left(f\right).

For example, constrain the stage to have DC gain one half, and independently
bound the product's stopband. The known factor has DC gain two, so the
product has unity DC gain without a second DC constraint.

.. code-block:: python

   from fird.constraint import LinearConstraint, PiecewiseLinearConstraint
   from fird.designer import FIRDesigner
   from fird.objective import L1CoefficientsObjective

   designer = FIRDesigner(
       12, L1CoefficientsObjective(), cascade_filter=[0.5, 1, 0.5],
       designed_constraints=LinearConstraint([0], [0.5], [0]),
       total_constraints=PiecewiseLinearConstraint([0.6, 1], [0, 0], [0.01]),
   )

See :ref:`sphx_glr_examples_interpolatedfir.py` for a masking stage with
its own DC constraint and a passband mask on the cascade.

For a known IIR system, pass its numerator as ``cascade_filter`` and its
denominator as ``cascade_denominator``, both in ascending powers of
:math:`z^{-1}`. For an all-pole system, use ``cascade_filter=[1]``.
The denominator defaults to unity and its leading coefficient must be nonzero.
Only the FIR equalizer is optimized; the known system is evaluated on the
original frequency axis, regardless of the FIR tap period. A numerator zero
is valid for a response mask. A numerically zero denominator at an evaluated
frequency is rejected, not replaced by a finite response.

Sampled complex-error specifications use the full IIR response; signed-amplitude
specifications use only its magnitude. An IIR is not treated as a truncated
impulse response: total-filter step, Nyquist, and flatness specifications and
analytic frequency integrals do not support a nonconstant denominator.
Designed-stage constraints keep their existing behavior. For FIR phase
equalization that preserves the plant magnitude, see
:ref:`sphx_glr_examples_iirphaseequalizer.py`.

Each keyword accepts one constraint or a sequence. Existing ``constraints``
keep their original meanings; they can be combined with either keyword:

* Sampled signed-amplitude masks already multiply the designed stage's
  signed amplitude by the cascade **magnitude**. This convention is unchanged
  in the total scope. For a phase-sensitive product specification, use
  :class:`~fird.constraint.ResponseErrorConstraint` or
  :class:`~fird.constraint.ResponseLeastSquaresConstraint`.
  Analytic constraints retain their own restrictions on supported cascades.
* :class:`~fird.constraint.StepResponseConstraint` and
  :class:`~fird.constraint.NyquistRippleConstraint` already include the
  cascade in ordinary constraints. The designed scope excludes it.
* Ordinary and designed :class:`~fird.constraint.NyquistConstraint` constrain
  the stored stage taps. In the total scope, symbol spacing is measured in
  output samples after zero insertion and convolution. The product must have
  even symmetry and an integer center. The center equals :math:`\frac{g}{m}`
  exactly: a fixed-point **stage** does not imply the same grid for the
  **product**. Unlike the rounded fixed-gain stage constraint, this can be
  infeasible. See :ref:`sphx_glr_examples_desensitizedhalfband.py`.
* :class:`~fird.constraint.FlatnessConstraint` supports a known real
  linear-phase factor in the total scope by differentiating the signed
  amplitude of the product taps. Use the designed scope for stage flatness.
* Coefficient norms, sparsity, SPT, and hardware budgets constrain the
  coefficients being implemented, not the expanded product. Use ordinary
  or designed constraints. In particular, ``whole_filter=True`` counts
  symmetry copies in the stage; it does not include the cascade.

:meth:`~fird.designer.FIRDesigner.group_delay`,
:meth:`~fird.designer.FIRDesigner.frequency_response`, and
:meth:`~fird.designer.FIRDesigner.response_error` use the total scope by
default; pass ``scope="designed"`` to check a stage mask.
:class:`~fird.bound.BoundSolver` accepts both constraint scopes so coefficient
bounds can be computed over the same feasible set. For multiple tunable
stages, :class:`~fird.joint.JointFIRDesigner` already binds constraints to
named stages or interconnections; see :ref:`fir-interconnections`.

Complex-response design
-----------------------

Pass a :class:`~fird.domain.CoefficientDomain` member or its lowercase string
value to ``coefficient_domain``. For example, ``coefficient_domain="complex"``
and ``coefficient_domain=CoefficientDomain.COMPLEX`` select the same domain.

.. py:class:: fird.domain.CoefficientDomain

   Import this enum with ``from fird import CoefficientDomain``.

   - ``REAL`` (``"real"``, the default) optimizes real taps.
   - ``COMPLEX`` (``"complex"``) optimizes both components of each tap
     using real solver variables, :math:`h_n=a_n+jb_n`.

Both domains support continuous and fixed-point coefficients. FIR and Farrow
designers, bound solvers, joint coefficient banks and views store
``coefficient_domain`` as an enum member. Use ``.value`` for the string.

The ``symmetry`` option accepts ``"none"``, ``"even"``, ``"odd"``, or
``"conjugate"`` independently
of coefficient domain. Defaults preserve even symmetry for real designs and
use independent taps for complex designs.

Use :class:`~fird.objective.ResponseLeastSquaresObjective`,
:class:`~fird.objective.ResponseMinimaxObjective`, and
:class:`~fird.constraint.ResponseErrorConstraint` for full-response targets,
including phase. Frequencies are normalized to Nyquist and may range over
:math:`\left[-1,1\right]`. Complex filters need independently specified positive and negative
frequency behavior: conjugate response symmetry is not assumed.

For background on constrained complex-response design using separate real
and imaginary coefficient variables, see :ref:`Liang et al. <ref-complex2006>`.

``get_impulse_response()`` returns complex NumPy arrays for complex designs.
``frequency_response(frequencies)`` evaluates the gain-normalized full response,
including period and a known cascade. ``problem`` exposes the Pyomo model;
``coefficient_components(tap)`` returns real and imaginary expressions for an
actual tap in causal order, including symmetry expansion and coefficient scaling.
These expressions allow application-specific linear or quadratic constraints.

:meth:`~fird.designer.FIRDesigner.response_error` returns the designed response
minus the target in the objective's units (signed amplitude, complex response,
magnitude, or power). Call it without arguments for the design grid, or pass
frequencies within the specified bands. Sampled-only targets accept their
original samples, not interpolation. Supply an explicit target to compare
against a different reference. A hardware-only objective falls back to the
response constraints; use ``spec=`` to select a particular constraint or
resolve competing response objectives. A tolerance mask without a target is
not an error reference. A weighted residual multiplies by the specification
weight and is not the squared or aggregated objective value.

:meth:`~fird.designer.FIRDesigner.plot_response_error` shows absolute error by
default. Use ``view="real"`` for signed ripple. Sampled targets are plotted
as points and disjoint bands are drawn separately. The corresponding
:meth:`~fird.farrow.FarrowDesigner.plot_response_error` accepts delay settings
and ``over_delays="peak"`` for a worst-delay curve. For
:meth:`~fird.joint.JointFIRDesigner.response_error`, select the named output
first; comparisons use that output's gain-normalized response.

Complex and unsymmetric designs require fixed gain. They support response-error
specifications (including the analytic chromatic-dispersion objective), L1 and L2
tap norms, nonzero counts, and SPT digit counts. Existing signed zero-phase
amplitude, sharing, and hardware-cost specifications are rejected for these
designs. Use :class:`~fird.bound.ComplexBound` for native component
bounds in physical coefficient units.
Separate real/imaginary coefficient endpoints can be computed with
:class:`~fird.bound.BoundSolver`; see :doc:`bound`.

Examples:
:ref:`general complex FIR <sphx_glr_examples_complexfir.py>`,
:ref:`real Hilbert transformer <sphx_glr_examples_hilberttransformer.py>`, and
:ref:`chromatic-dispersion compensation <sphx_glr_examples_chromaticdispersion.py>`.

.. _fir-complex-symmetry:

When complex taps can be symmetric
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For background, see :ref:`Bruekers' thesis <ref-bruekers2009>`.

``symmetry="even"`` imposes ordinary tap symmetry on both components:

.. math::

   h_{N-n}=h_n,\qquad a_{N-n}=a_n,\qquad b_{N-n}=b_n.

For physical order :math:`P=N\cdot\mathrm{period}`, remove the centered delay
:math:`\tau=\frac{P}{2}` and define :math:`A\left(f\right)=e^{j\pi f\tau}H\left(f\right)`.
Ordinary even tap symmetry gives :math:`A\left(-f\right)=A\left(f\right)` and
:math:`\left|H\left(-f\right)\right|=\left|H\left(f\right)\right|`. For odd length, the response is a complex cosine series:

.. math::

   A\left(f\right)=h_{N/2}+2\sum_{k=1}^{N/2}h_{N/2+k}
       \cos\left(\pi f\,k\,\mathrm{period}\right).

The coefficients of this cosine series can be complex. For even length the
offsets are half integers and there is no center tap. In either case only
:math:`\lceil\frac{N+1}{2}\rceil` independent complex taps are needed. Sampled response
expressions combine paired basis columns before constructing solver expressions.

A symmetric frequency grid alone does not justify this restriction. For
continuous convex design, a symmetric optimum exists when the *whole problem*
is invariant under reversing the taps. Without a cascade, a sufficient condition
for circular response-error bounds and least squares is an even centered target,
:math:`e^{j\pi f\tau}D\left(f\right)`, with equal weights and tolerances at both signs of
frequency. Additional tap constraints must also preserve reversal. Averaging a
feasible tap vector with its reversal then preserves feasibility and cannot
increase the objective. Uniqueness forces the optimum to be symmetric;
otherwise asymmetric optima may also exist. Symmetric stopbands alone do not
ensure that the rest of the design satisfies these conditions.

Under explicit even tap symmetry, a circular magnitude bound needs only one
frequency of each mirrored pair, provided no cascade breaks the even magnitude.
This does not make arbitrary complex targets, cascades, or finite-angle polygon
bounds redundant at negative frequencies. Check the full response independently.

Select ``symmetry="conjugate"`` for conjugate tap symmetry:
:math:`h_{N-n}=\overline{h_n}` gives even real taps and odd imaginary taps,
and a real centered response. Both continuous and fixed-point coefficients are
supported, using one independent complex coefficient per mirrored pair. For odd
length the center tap's imaginary component is fixed to zero. This condition is
imposed on the designed taps; a known cascade may change the total response's
symmetry. With real coefficients this option reduces to ordinary even symmetry.
Ordinary complex even symmetry allows a complex centered response, including the quadratic phase of
chromatic-dispersion compensation; see :doc:`objective`.

The analytic dispersion objective and its constraint reject conjugate symmetry
unless dispersion is zero and target delay is centered. This validation also
applies inside compound objectives. Sampled least squares still permits targets
that cannot be matched exactly: it computes the best fit within the selected
symmetry. Specifying a symmetry is an implementation restriction, not a promise
that arbitrary response bounds will be feasible. Invalid symmetry names and
unsupported objective/constraint combinations raise errors at construction.

Fixed-point grids are not convex: averaging mirrored integer indices can produce
half integers. Reusing the same integer variable for each mirrored pair is valid
and is how ``symmetry="even"`` is implemented; no averaging is performed by the
designer. The convex averaging argument concerns optimality only. Consequently
imposing even tap symmetry may worsen an integer optimum, even for an otherwise
reflection-invariant design. Select it explicitly
when this implementation restriction is desired; it is never inferred from the
frequency grid.

Fixed-point complex coefficients
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Set ``fractional_bits=F`` together with ``coefficient_domain=CoefficientDomain.COMPLEX``.
Both components are optimized jointly on the same grid:

.. math::

   h_n=2^{-F}\left(u_n+jv_n\right),\qquad u_n,v_n\in\mathbb{Z},\qquad F\geq0.

For example:

.. code-block:: python

   import pyomo.environ as pyo
   from fird import CoefficientDomain
   from fird.designer import FIRDesigner
   from fird.objective import ResponseLeastSquaresObjective

   designer = FIRDesigner(
       0, ResponseLeastSquaresObjective([0], 0.31 + 0.46j),
       coefficient_domain=CoefficientDomain.COMPLEX, fractional_bits=3,
   )
   # Enforce a signed four-bit format, including three fractional bits.
   for component in designer.coefficient_components(0):
       designer.problem.constraints.add(pyo.inequality(-1, component, 0.875))
   designer.solve(assert_optimal=True)
   h = designer.get_impulse_response()  # complex NumPy array
   h_fixed = designer.get_impulse_response(apytypes=True)  # APyCFixedArray

The grid applies to actual coefficients, including gain, before frequency-response
normalization. This is integer optimization, not rounding a continuous solution.
``fractional_bits`` specifies grid spacing only; it does not bound the integer
range. To enforce a signed component format with :math:`I` integer bits including
the sign bit, add physical bounds on each component:

.. math::

   -2^{I-1}\leq\operatorname{Re}h_n,\operatorname{Im}h_n
   \leq2^{I-1}-2^{-F}.

APyTypes export chooses a shared format wide enough for both components. Sampled
least squares and the analytic dispersion objective give MIQP models, while
quadratic response bounds give MIQCP models; SCIP is selected automatically.
The linear polygon minimax method with linear constraints gives a MILP and uses
HiGHS. Symmetry, period, known cascades, and gain normalization retain their usual
semantics. Separate real/imaginary precisions and complex
hardware costs remain unsupported.

Convexity inspection
--------------------

``is_convex()`` returns a Python Boolean for the current model, including active
custom objectives and constraints. It recognizes affine and convex quadratic
minimization objectives, concave maximization objectives, affine equalities,
and quadratic inequalities with the appropriate curvature. Fixed variables
are substituted; unfixed integer/binary variables return ``False``.
Unsupported nonlinear expressions also return ``False``, even if mathematically
convex. Quadratic semidefiniteness uses floating-point eigenvalue tolerances.
This conservative inspection does not solve the model or test feasibility.

For autocorrelation magnitude modes, power least squares returns ``True`` before custom
nonconvex additions. Magnitude minimax returns ``False`` for the overall
quasiconvex bisection problem, although each fixed-error feasibility problem
is convex. Convexity refers to the optimized autocorrelations; spectral
factorization is a subsequent recovery step. :class:`~fird.farrow.FarrowDesigner` and :class:`~fird.joint.JointFIRDesigner`
provide the same model inspection method.

.. _fir-magnitude-design:

Magnitude-only FIR design
-------------------------

Use ``symmetry="none"`` with real or complex coefficients and set ``phase`` to
a :class:`~fird.magnitude.Phase` member or its lowercase string value.
For example, ``phase=Phase.MINIMUM`` and ``phase="minimum"`` are equivalent.
The designer's ``phase`` property returns the enum member. Omitting ``phase``
keeps ordinary tap optimization and leaves the property at ``None``.

.. py:class:: fird.magnitude.Phase

   Import this enum with ``from fird import Phase``.

   - ``UNRESTRICTED`` (``"unrestricted"``) permits any phase that satisfies
     the magnitude specifications.
   - ``MINIMUM`` (``"minimum"``) requires all zeros to lie strictly inside
     the unit circle.

The autocorrelation formulation recovers the same causal spectral factor in
both modes, with an additional zero check for minimum phase. The order refers
to the returned filter, not its autocorrelation.

Pass a :class:`~fird.magnitude.MagnitudeFormulation` member or its lowercase
string value to ``magnitude_formulation``. For example, ``"taps"`` and
``MagnitudeFormulation.TAPS`` select the same model.

.. py:class:: fird.magnitude.MagnitudeFormulation

   Import this enum with ``from fird import MagnitudeFormulation``.

   - ``AUTO`` (``"auto"``, the default) selects ``TAPS`` when ``fractional_bits``
     or native ``bounds`` are supplied and ``AUTOCORRELATION`` otherwise.
   - ``AUTOCORRELATION`` (``"autocorrelation"``) optimizes autocorrelations and
     recovers continuous taps by spectral factorization.
   - ``TAPS`` (``"taps"``) optimizes bounded taps and their autocorrelations
     together, with optional fixed-point precision.

The designer's ``magnitude_formulation`` property returns the resolved enum
member, or ``None`` when no magnitude phase mode was selected.

For example::

    from fird import MagnitudeFormulation, Phase
    from fird.designer import FIRDesigner
    from fird.objective import PiecewiseLinearMagnitudeMinimaxObjective

    designer = FIRDesigner(
        20,
        PiecewiseLinearMagnitudeMinimaxObjective(
            [0, 0.3, 0.5, 1], [1, 1, 0, 0], weights=[1, 5],
        ),
        symmetry="none",
        phase=Phase.MINIMUM,
    )
    assert designer.phase is Phase.MINIMUM
    assert designer.magnitude_formulation is MagnitudeFormulation.AUTOCORRELATION

As in :ref:`Wu et al. <ref-wu1998>`, equations (1.5)-(1.6), optimization uses
normalized autocorrelations rather than taps:

.. math::

   P\left(f\right)=\left|\frac{H\left(f\right)}{g}\right|^2
   =r_0+2\operatorname{Re}\left(\sum_{k=1}^{N}r_k e^{-j\pi f k}\right).

``problem.Autocorrelation`` exposes the real parts. For complex taps,
``problem.AutocorrelationImag`` stores the imaginary parts at positive lags.
Their sine terms allow different magnitudes at opposite frequencies. In the
autocorrelation formulation there are no tap variables, and
``coefficient_components`` raises an error.
Returned coefficients retain the configured positive gain.

The standalone magnitude minimax objective uses bisection on feasibility
problems, with an absolute/relative bracket tolerance of :math:`10^{-7}`:
the stopping width is at most :math:`10^{-7}\max\left(1,t\right)` in weighted amplitude
units. Solver feasibility tolerances also apply. Power least squares is a
quadratic problem in autocorrelations, with weights applied once. The default
solver is HiGHS for linear autocorrelation minimax feasibility and SCIP for
power least squares. Adding a :class:`~fird.constraint.PowerLeastSquaresConstraint`
makes each minimax feasibility problem quadratically constrained, so the
default solver switches to SCIP. Tap-formulation
subproblems are generally nonconvex mixed-integer quadratically constrained models.
Explicit solver selections are retained. The final minimax solver result is
the feasible upper-bracket problem; its problem bounds describe the amplitude
bracket. ``objective_value`` is evaluated on the recovered taps in the original
objective's units, including when solve-time scaling is requested.

``spectral_floor=1e-8`` bounds normalized power away from zero over the entire
frequency range. It is an explicit regularization and may limit stopband
attenuation. Minimum phase requires a strictly positive floor; unrestricted
phase permits zero. Exact unit-circle zeros and the zero filter cannot be
strictly minimum phase. Spectral factorization uses an FFT-based homomorphic
method with refinement and verifies the recovered autocorrelation, magnitude
masks, power-error bounds, and minimax error. Failure to recover an accurate factor or to verify
strict minimum phase raises an error instead of returning an unchecked design.

An initial positivity grid is refined at stationary points obtained from the
derivative of the power polynomial in :math:`x=\cos\left(\pi f\right)` for real
taps, or the unit-circle stationary points of the two-sided trigonometric
polynomial for complex taps. This checks between
grid points, with numerical root and solver tolerances; it is not an exact
arithmetic certificate. Magnitude masks and error objectives still apply only
at their supplied design points. Check a separate dense grid without claiming
a continuous-frequency mask certificate.

Both formulations require explicit ``symmetry="none"``,
fixed gain, unit period, and no cascade. Only standalone
magnitude/power or L2-energy objectives, and magnitude mask, power-error or L2-radius
constraints are supported. L2 uses physical energy from lag-zero autocorrelation.
Compound or nested objectives, tap symmetry, coefficient
L1 norms, hardware costs, and mixed full-response specifications are rejected.
For real taps, magnitude is even in frequency; specifying :math:`\left[0,1\right]` is
sufficient. Negative-frequency samples are accepted and retain their weights.
For complex taps, specify each band of interest explicitly. For example,
``MagnitudeMinimaxObjective([-0.5, 0.5], [0.2, 1.0])`` requests two
different magnitudes without specifying either phase.
Existing signed zero-phase amplitude and full complex-response APIs are unchanged.

Fixed-point magnitude design
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The ``"taps"`` formulation requires finite :class:`~fird.bound.Bound` endpoints
for real coefficients, or finite :class:`~fird.bound.ComplexBound` endpoints on both components,
for every physical tap, in causal order. It supports continuous taps or
``fractional_bits=F`` for integer grid indices exposed as ``problem.Coefficients``.
There is no spectral-factor recovery or post-design coefficient rounding.
With physical taps on the selected grid, the model imposes

.. math::

   r_k=\frac{1}{g^2}\sum_{n=0}^{N-k}\overline{h_n}h_{n+k}.

These nonconvex quadratic equalities connect coefficient constraints to the
normalized magnitude model, following the autocorrelation definition in
:ref:`ref-wu1998`, equation (1.5). Bounds are rounded inward to the physical
grid; gain normalization does not change that grid. ``coefficient_components``
exposes physical tap expressions for additional custom Pyomo constraints.
``get_impulse_response(apytypes=True)`` exports fixed-point taps as APyTypes.

For example::

    from fird import MagnitudeFormulation, Phase
    from fird.bound import Bound
    from fird.designer import FIRDesigner
    from fird.objective import PowerLeastSquaresObjective

    designer = FIRDesigner(
        2, PowerLeastSquaresObjective([0, 0.3, 0.75, 1], [1, 0.81, 0.09, 0.01]),
        symmetry="none", phase=Phase.MINIMUM, fractional_bits=2,
        bounds=Bound(lower=0, upper=1),
        magnitude_formulation=MagnitudeFormulation.TAPS,
        minimum_phase_radius=0.95,
    )

``phase=Phase.MINIMUM`` adds a real Schur step-up recursion with reflection
coefficients :math:`k_m\in\left[-1,1\right]`, initialized by :math:`a_{0,0}=1`:

.. math::

   a_{m,0}=1,\quad a_{m,m}=k_m,\quad
   a_{m,i}=a_{m-1,i}+k_m a_{m-1,m-i}\quad\left(1\leq i<m\right),
   \qquad h_i=h_0\rho^i a_{N,i}.

For complex taps, the reflected term uses
:math:`k_m\overline{a_{m-1,m-i}}` and :math:`\left|k_m\right|\leq 1`.
See :ref:`ref-smith2007`, the Schur-Cohn stability test and step-up recursion.
The parameter ``minimum_phase_radius`` supplies :math:`\rho`, default
:math:`0.999999`, strictly between zero and one. The closed reflection interval
allows roots on the unit circle before radius scaling; scaling moves them
inside it. This margin can exclude otherwise strictly minimum-phase grid
solutions. The leading tap must be nonzero; either sign is allowed.
The continuous tap path imposes a normalized leading magnitude of at least
:math:`10^{-8}`. Returned taps are independently checked for strict minimum phase.
``phase=Phase.UNRESTRICTED`` omits the recursion and radius restriction.

SCIP is selected automatically for the tap formulation. Tight finite bounds
are useful: these are nonconvex models and global optimization can be expensive.
``is_convex()`` returns ``False`` for unfixed integer taps or nonconvex links.
Check solver termination before reading results; interrupted or infeasible
solves leave magnitude results unavailable. The power floor still uses
stationary-point refinement, while response masks remain sampled.
See :ref:`sphx_glr_examples_fixedpointmagnitude.py`.

See :ref:`sphx_glr_examples_minimumphase.py` and
:ref:`sphx_glr_examples_magnitudeonly.py`.

.. _solver-scaling:

Numerical scaling at solve time
-------------------------------

Solvers work with finite precision and stop when their feasibility and
optimality criteria are satisfied. These criteria can include absolute
tolerances on constraint residuals and objective gaps. A small objective value
therefore does not by itself imply equally accurate coefficients. In
particular, least-squares objectives and quadratic minimax epigraphs use squared
error: small changes in the coefficients can produce much smaller changes in
the objective. Gain normalization, small specification weights, and integration
over narrow bands can reduce the objective's numerical magnitude further.

For a simple illustration, suppose the objective is
:math:`J\left(x\right)=\left(x-a\right)^2`, whose exact minimum is zero. If an absolute objective
error of :math:`\epsilon=10^{-6}` is accepted, a coefficient error as large
as :math:`\left|x-a\right|=\sqrt{\epsilon}=10^{-3}` is consistent with that criterion.
This example explains why an apparently negligible squared-error objective can
still fail a coefficient-recovery test. For a general filter problem, the
relationship also depends on the response basis, weights, and conditioning.

All designers and coefficient-bound solvers accept ``objective_scale`` and
``constraint_scale`` as keyword arguments to ``solve()``. Both default to one
and must be finite and positive. For example:

.. code-block:: python

   result = designer.solve(objective_scale=1e6, constraint_scale=100)

For objective :math:`J`, the solver minimizes :math:`s_o J`. Every active
constraint :math:`l\leq c\left(x\right)\leq u` becomes
:math:`s_c l\leq s_c c\left(x\right)\leq s_c u`, including equalities, auxiliary
constraints, user-added constraints, and constraints in joint-filter blocks.
Variable bounds, fixed values, and integer grids retain their original units.
The factors apply to the complete objective and all active constraint equations;
individual specification weights still control tradeoffs between objectives.

Multiplying the entire objective by a positive constant preserves its
minimizers and the relative weights of its terms. It makes small objective
differences larger in the solver's numerical units. In the simple example
above, solving with :math:`s_o=10^6` and the same absolute objective criterion
corresponds to :math:`J\leq\frac{\epsilon}{s_o}=10^{-12}`, or
:math:`\left|x-a\right|\leq10^{-6}`. Nonlinear objective reformulations can also introduce
auxiliary constraint residuals, so both feasibility and optimality tolerances
can influence the returned coefficient accuracy.

Constraint scaling addresses the corresponding issue for feasibility. If the
solver accepts an absolute violation :math:`\epsilon` of
:math:`s_c c\left(x\right)\leq s_c u`, that corresponds to an original-unit violation
of :math:`\frac{\epsilon}{s_c}`. Scaling both sides preserves the feasible set;
changing a specification's error limit would change that set. Equalities and
both endpoints of ranged constraints are scaled in the same way. The factor
also applies to auxiliary constraints introduced by objective composition,
such as the envelopes of minimax objectives.

These are illustrations of absolute tolerance effects, not accuracy guarantees:
solvers also use relative criteria, presolve, and internal scaling. Uniform
objective scaling does not improve the mathematical conditioning of the
response basis, and a single constraint factor does not balance differently
sized rows against each other. Choose factors that bring the relevant
objective differences and residuals into a useful numerical range; excessively
large factors can introduce numerical difficulties. Check solver termination,
coefficient accuracy when known, and response constraints in their original
units. Solver-specific tolerance settings remain available through a configured
solver instance.

For squared-error minimax models, scaling does not change the distinction
between squared model units and reported amplitude units.

Scaling is temporary: expressions are restored after each solve, including
when the solver raises an exception. Repeated solves do not accumulate factors.
``objective_value`` retains its documented units, and coefficient-bound solvers
export physical endpoints, including those derived from global solver bounds.
Raw solver results (objective values, objective bounds, and duals) refer to the
scaled model. Divide raw objective values and bounds by ``objective_scale``
before comparing them with unscaled model expressions.

Typical tolerances and FIR approximation errors
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Representative defaults are :math:`10^{-6}` for SCIP's ``numerics/feastol``
and :math:`10^{-7}` for HiGHS' ``primal_feasibility_tolerance`` and
``dual_feasibility_tolerance``. HiGHS' ``mip_abs_gap`` defaults to
:math:`10^{-6}` in objective units. These are different tests: a feasibility
tolerance concerns constraint residuals, dual feasibility concerns optimality
conditions, and an absolute MIP gap concerns the difference between incumbent
and global objective bounds. None directly specifies FIR passband ripple or
stopband attenuation. Consult the :ref:`SCIP parameter reference
<ref-scip-parameters>` and :ref:`HiGHS option reference <ref-highs-options>`
for defaults and definitions for the installed solver version.

Consider a unity-normalized FIR response with a zero stopband target and unit
weight. A stopband attenuation of :math:`A_s` dB requires an amplitude bound
:math:`\delta_s=10^{-\frac{A_s}{20}}`. A quadratic response constraint uses
:math:`\left|\frac{H\left(f\right)}{g}\right|^2\leq\delta_s^2`, so an 80 dB stopband limit has squared
right-hand side :math:`10^{-8}`, already below :math:`10^{-6}`.

To illustrate the consequence, suppose an unscaled quadratic constraint
accepts an absolute residual :math:`\epsilon=10^{-6}`. Its amplitude could
then be as large as :math:`\sqrt{\delta_s^2+\epsilon}`:

.. list-table:: Illustration of a residual in squared-magnitude units
   :header-rows: 1

   * - Required attenuation
     - Amplitude limit :math:`\delta_s`
     - Squared limit :math:`\delta_s^2`
     - Attenuation at the illustrated residual limit
   * - 40 dB
     - :math:`10^{-2}`
     - :math:`10^{-4}`
     - 39.96 dB
   * - 60 dB
     - :math:`10^{-3}`
     - :math:`10^{-6}`
     - 56.99 dB
   * - 80 dB
     - :math:`10^{-4}`
     - :math:`10^{-8}`
     - 59.96 dB
   * - 100 dB
     - :math:`10^{-5}`
     - :math:`10^{-10}`
     - 60.00 dB

This table is residual arithmetic, not a prediction of a solver's returned
filter or a universal 60 dB limit. With ``constraint_scale=1e6``, the same
absolute residual criterion would correspond to :math:`10^{-12}` in the
original squared units. The 80 dB example would then give approximately
80.00 dB instead of 59.96 dB. Internal solver scaling can change the effect.
Linear amplitude or polygon constraints have residuals in amplitude units
instead: in this simplified comparison, they admit an additional
:math:`\frac{\epsilon}{s_c}` in the relevant linear projection, rather than in its
square. Polygon conservatism still applies separately.

The same distinction matters in a passband. With a unity target, a complex
response-error limit :math:`\delta_p=10^{-3}` gives approximately
:math:`\pm0.0087` dB magnitude ripple near unity, since
:math:`20\log_{10}\left(1\pm\delta_p\right)\approx\pm8.686\delta_p`.
Its quadratic error bound is only :math:`10^{-6}`. An added squared residual
of :math:`10^{-6}` would enlarge the error radius to approximately
:math:`1.414\times10^{-3}`, corresponding to about :math:`\pm0.0123` dB.
A complex error circle bounds phase error too; a signed-amplitude
specification has its existing zero-phase amplitude meaning.

Least-squares values also depend on sample count and weights. For unit
weights and :math:`M` samples, the RMS complex response error is
:math:`e_{\mathrm{RMS}}=\sqrt{\frac{J_{\mathrm{LS}}}{M}}`. For example,
:math:`J_{\mathrm{LS}}=10^{-6}` on 1000 samples corresponds to
:math:`e_{\mathrm{RMS}}\approx3.16\times10^{-5}` (a response-error level
of approximately :math:`-90` dB relative to unity). This does not guarantee
90 dB peak stopband attenuation. If the weights instead average the samples,
the objective is the mean squared error and its square root is the RMS error.
Scaling the objective changes neither interpretation. RMS error alone does
not control the largest passband or stopband deviation.

Evaluate the returned filter on a separate dense frequency grid and check
the required passband and stopband errors in their original units. Constraints
at sampled design points, even when scaled, do not certify every frequency;
a dense-grid check is also not a continuous-frequency certificate.

Solver logging
--------------

FIR designers, Farrow designers, and their coefficient-bound solvers accept
the same keyword-only ``log`` argument on ``solve()``::

    designer.solve()                         # quiet by default
    designer.solve(log=True)                 # progress to stdout
    designer.solve("scip_direct", log=True)  # same control for each solver
    designer.solve(log=True, verbose=True)  # include individual fixings

    with open("solver.log", "w", encoding="utf-8") as stream:
        designer.solve(log=stream)

    import logging

    logger = logging.getLogger("fird.solver")
    logger.setLevel(logging.INFO)
    logger.addHandler(logging.StreamHandler())
    designer.solve(log=logger)

``log=False`` suppresses solver progress, including when a configured solver
has native output enabled. ``log=True`` enables normal progress output to
stdout. A writable text stream receives the progress instead; fird does not
close caller-owned streams. A ``logging.Logger`` receives progress lines as
INFO records, subject to its logger and handler filters.

Local progress uses the same destination. At normal verbosity, fird reports
model size, tightened coefficient intervals, fixed coefficients and binary
variables, and SPT digit requirements. Construction diagnostics are retained
on the model and reported when ``solve()`` has a logging destination.
Bound solvers report the start and resulting endpoint of every bound run.
These are model construction reductions; solver presolve statistics appear
in the native solver output.

The keyword-only ``verbose`` argument defaults to False. With ``verbose=True``,
local messages also include each changed coefficient interval and individual
variable fixing. Summary messages use INFO and individual details use DEBUG.
Intervals and variable values use the model's coefficient grid units.
For a logger destination, enable DEBUG on the logger and its handlers to see
these details. ``verbose`` controls local detail; ``log=False`` keeps output
disabled even with ``verbose=True``. Native solver output retains its normal
progress level.

The requested output routing and native logging options apply only during
the solve. Supplied solver logging settings are restored afterward, including
when solving raises an exception. Other solver options, such as time limits,
are not changed by logging control. Native logging switches are adapted for
HiGHS, SCIP, Gurobi, CPLEX, CBC, and GLPK; Pyomo's ``tee`` routing is used for
solver output. Additional Pyomo solvers use the same ``log`` argument and
their normal Pyomo progress output.

For :class:`~fird.bound.BoundSolver` and
:class:`~fird.bound.FarrowBoundSolver`, one destination receives every endpoint
solve. Lines such as ``[fird] minimum FilterTap[0]`` identify the coefficient
and optimization direction. ``log=False`` suppresses these labels too.
Python warnings, including missing sharing bounds, are controlled separately
through the ``warnings`` module.

Adaptive passband gain
----------------------

For fixed-point FIR complexity minimization, pass ``unity_gain=False`` to
:class:`~fird.designer.FIRDesigner`. The default True fixes the gain,
including when ``gain`` differs from one. With adaptation,
one shared multiplier :math:`s\in\left[\frac{2}{3},\frac{4}{3}\right]` scales the supplied ``gain``
:math:`g`; the effective gain is :math:`gs`. For example::

    from fird.bound import BoundSolver
    from fird.constraint import PiecewiseLinearConstraint
    from fird.designer import FIRDesigner
    from fird.objective import SPTTermObjective

    specification = PiecewiseLinearConstraint(
        [0, 0.25, 0.55, 1], [1, 1, 0, 0], [0.08, 0.08], points=41
    )
    settings = dict(fractional_bits=8, gain=2, unity_gain=False)
    bound_solver = BoundSolver(10, specification, **settings)
    bound_solver.solve()
    designer = FIRDesigner(
        10, SPTTermObjective(), specification,
        bounds=bound_solver.to_bound(), **settings
    )
    designer.solve()
    h = designer.get_impulse_response()  # actual fixed-point coefficients
    effective_gain = designer.gain
    normalized_h = h / effective_gain  # for comparing with specifications

Linear response constraints impose
:math:`gs\left(D-\delta\right)\leq H_R\leq gs\left(D+\delta\right)`.
Thus stopband tolerances also scale, even where the target is zero. Quadratic
constraints bound the integral of :math:`W\left(\frac{H_R}{gs}-D\right)^2`; the model multiplies
through by :math:`s^2` and remains quadratic, selecting SCIP automatically.
Nyquist constraints impose the exact center tap :math:`\frac{gs}{m}` on the coefficient
grid, without rounding the adaptive target. Their zero taps remain zero.

Coefficient bounds, L1 limits, nonzero counts, order, CSD/SPT terms, and shared
adder costs continue to apply to actual coefficients. Returned coefficients
retain the optimized gain and their specified fractional precision. A separate
gain-correction multiplier is not included in the hardware cost.

Adaptation currently supports coefficient and complexity objectives, including
their weighted sums and minimax combinations. Response error minimization is
unsupported and raises ValueError, including when nested in a compound
objective. Nonnegative integer ``fractional_bits`` is required. This option
currently applies to FIR designs and :class:`~fird.bound.BoundSolver`.

Exporting FIR coefficients
--------------------------

Use :meth:`~fird.designer.FIRDesigner.write_coe` to write a real filter for
AMD FIR Compiler. For other FPGA formats, see :doc:`export`. For example::

    from fird.designer import FIRDesigner
    from fird.objective import LinearObjective

    designer = FIRDesigner(2, LinearObjective([0, 1], [1, 0], [1, 1]), fractional_bits=2)
    designer.solve(assert_optimal=True)
    designer.write_coe("lowpass.coe")
    designer.write_coe("lowpass_integer.coe", integer=True)

The first file contains the physical taps ``0.25, 0.5, 0.25``. The second
contains the grid indices ``1, 2, 1``. For :math:`F` fractional bits, each
integer represents :math:`2^F h_n`. The file does not record the binary
point, so account for this scale in the implementation. Continuous designs
support only the first form.

Use :meth:`~fird.designer.FIRDesigner.write_txt` for decimal text with the
same choice of physical taps or grid indices. For fixed-point designs,
:meth:`~fird.designer.FIRDesigner.write_mif` and
:meth:`~fird.designer.FIRDesigner.write_mem` write grid indices directly
to memory files.

All four methods preserve gain and include all symmetry copies in causal order.
They do not insert zeros for the period or include a known cascade.
To export another tap sequence, such as a joint design's response view, pass
it to :func:`~fird.export.write_coe`. For complex taps, write separate files::

    from fird.export import write_coe

    taps = complex_designer.get_impulse_response()
    write_coe("real.coe", taps.real)
    write_coe("imag.coe", taps.imag)

API
---

.. automodule:: fird.designer
   :members:
   :exclude-members: OptSolver, Symmetry, MagnitudeFormulation, Phase, CoefficientDomain
   :undoc-members:
   :show-inheritance:
