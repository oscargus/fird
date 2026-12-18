Constraint
==========

Constraints specify limits a design must meet independently of its
:doc:`objective`. All FIR constraints derive from :class:`~fird.constraint.Constraint`.

**Signed amplitude and flatness**

* :class:`~fird.constraint.LinearConstraint` bounds signed amplitude at specified frequencies.
* :class:`~fird.constraint.PiecewiseLinearConstraint` bounds sampled error around
  linear targets in each band.
* :class:`~fird.constraint.FunctionLinearConstraint` samples one callable for
  targets and tolerances across all bands.
* :class:`~fird.constraint.PiecewiseFunctionConstraint` allows a different
  target and tolerance function in each band.
* :class:`~fird.constraint.RaisedCosineLinearConstraint` limits sampled
  amplitude error against a raised cosine.
* :class:`~fird.constraint.FlatnessConstraint` sets successive amplitude
  derivatives to zero at one frequency.
* :class:`~fird.constraint.CICDroopLinearConstraint` limits peak CIC compensation
  error at the design samples.

**Magnitude and group delay**

* :class:`~fird.constraint.MagnitudeBoundsConstraint` bounds sampled magnitude
  without specifying phase.
* :class:`~fird.constraint.PiecewiseLinearMagnitudeBoundsConstraint` interpolates
  magnitude limits between band endpoints.
* :class:`~fird.constraint.PowerLeastSquaresConstraint` and
  :class:`~fird.constraint.PiecewiseLinearPowerLeastSquaresConstraint` limit
  the weighted sum of squared power errors.
* :class:`~fird.constraint.GroupDelayBoundsConstraint` sets lower and upper
  limits on sampled group delay.
* :class:`~fird.constraint.GroupDelayRippleConstraint` limits peak-to-peak
  variation in group delay or delay error.

**Pointwise complex response error**

* :class:`~fird.constraint.ResponseErrorConstraint` bounds the weighted distance
  to a complex target at each design frequency.
* :class:`~fird.constraint.FractionalDelayConstraint` bounds error relative to
  an ideal fractional delay.
* :class:`~fird.constraint.DifferentiatorConstraint` bounds error relative to
  a delayed differentiator.

**Squared response error**

* :class:`~fird.constraint.ResponseLeastSquaresConstraint` limits the weighted
  sum of squared complex errors over the design samples.
* :class:`~fird.constraint.PiecewiseQuadraticConstraint` bounds integrated
  squared error for piecewise-linear band targets.
* :class:`~fird.constraint.FunctionQuadraticConstraint` bounds integrated
  squared error for targets specified by callable functions.
* :class:`~fird.constraint.CICDroopQuadraticConstraint` bounds integrated
  squared CIC compensation error.
* :class:`~fird.constraint.RaisedCosineLeastSquaresConstraint` limits the sum
  of weighted squared errors for a delayed raised-cosine target.
* :class:`~fird.constraint.RaisedCosineQuadraticConstraint` and
  :class:`~fird.constraint.RootRaisedCosineQuadraticConstraint` limit
  analytically integrated squared amplitude error.
* :class:`~fird.constraint.ChromaticDispersionConstraint` bounds integrated
  squared dispersion compensation error plus optional regularization.

**Time response and Nyquist conditions**

* :class:`~fird.constraint.StepResponseConstraint` bounds the unit-step
  response at specified sample indices.
* :class:`~fird.constraint.NyquistConstraint` sets the center tap and forces
  zeros at the other decision instants.
* :class:`~fird.constraint.NyquistRippleConstraint` limits ripple in the
  sampled Nyquist alias sum.

**Coefficients and implementation cost**

* :class:`~fird.constraint.L1CoefficientsConstraint` bounds the sum of absolute
  coefficient values.
* :class:`~fird.constraint.L2CoefficientsConstraint` bounds the Euclidean norm
  of the coefficients.
* :class:`~fird.constraint.MaxNonzeroCoefficientsConstraint` limits the number
  of nonzero independent coefficients.
* :class:`~fird.constraint.HammingDistanceConstraint` limits bit changes
  between successive coefficients.
* :class:`~fird.constraint.SPTTermConstraint` limits nonzero signed digits
  in total, per coefficient, or both.
* :class:`~fird.constraint.ComplexityConstraint` bounds the weighted sum of
  adder and register counts.
* :class:`~fird.constraint.SharingConstraint` limits the combined count of
  shared multiplier adders and structural adders.

See :doc:`/frequency-units` for local Nyquist units and optional physical sample rates.

Signed-amplitude limits
-----------------------

:class:`~fird.constraint.LinearConstraint` limits the gain-normalized signed
zero-phase amplitude at explicitly supplied frequencies:

.. math::

   \left|H_R\left(f_i\right)-D_i\right|\leq\delta_i.

Frequencies are normalized to Nyquist. The amplitude convention removes linear
phase and, for antisymmetric filters, the factor :math:`-j`. Negative targets
are supported. These limits apply at the supplied samples; check a separate
dense grid for peaks between them. A zero deviation imposes an exact sampled
equality, subject to solver feasibility tolerances.

:class:`~fird.constraint.PiecewiseLinearConstraint` samples bands specified by
endpoint pairs in ``bounds``. Supply one ``desired_values`` entry per endpoint
and one constant ``deviations`` entry per band. Targets interpolate linearly
within a band; repeat endpoint values for a constant target. ``points`` is a
sample count per band, including endpoints, and defaults to 100. It accepts a
single integer or a sequence of counts, each at least two. Supply the bands
in frequency order without overlap. Touching bands keep both specifications
at the shared endpoint; gaps remain unspecified. For example:

.. code-block:: python

   from fird.constraint import PiecewiseLinearConstraint

   limits = PiecewiseLinearConstraint(
       [0, 0.3, 0.5, 1],
       [1, 1, 0, 0],
       [0.01, 0.001],
       points=[201, 301],
   )

This bounds passband amplitude between :math:`0.99` and :math:`1.01`, and
stopband amplitude between :math:`-0.001` and :math:`0.001`, at the design
samples. See :ref:`sphx_glr_examples_interpolatedfir.py` and
:ref:`sphx_glr_examples_multistageinterpolation.py` for stage and cascade limits.

:class:`~fird.constraint.FunctionLinearConstraint` uses one callable across all
bands and the same ``points`` sampling control. The callable takes a scalar
frequency and returns ``(desired, deviation)``; a scalar return value uses
deviation one. For example,
``FunctionLinearConstraint([0, 0.3], lambda f: (1 - f**2, 0.01), points=301)``
samples a curved target. Optimization and plotting both use the samples stored
at construction. Use
:class:`~fird.constraint.PiecewiseFunctionConstraint` for separate callables
per band; that class names its sample-count argument ``sample_number``.

Linear amplitude constraints convert to minimax objectives with
``limits.to_objective()`` using inverse-deviation weights, normalized so the
largest deviation has weight one. Conversion requires finite, strictly
positive deviations; retain exact equalities as separate constraints.
:class:`~fird.constraint.PiecewiseLinearConstraint` converts to
:class:`~fird.objective.PiecewiseLinearObjective` with the same band endpoints
and sample counts. Conversions of callable specifications retain the sampled
values in each band without evaluating the functions again. In both cases,
plots keep the bands separate even when they share an endpoint.
See :ref:`linear programming foundations <ref-rabiner1972>` for FIR design
with simultaneous time- and frequency-domain constraints.

Raised-cosine amplitude limits
------------------------------

:class:`~fird.constraint.RaisedCosineLinearConstraint` bounds absolute
amplitude error at each of the ``points`` samples from DC to Nyquist.
By contrast, :class:`~fird.constraint.RaisedCosineQuadraticConstraint`
and :class:`~fird.constraint.RootRaisedCosineQuadraticConstraint` bound
one integral over normalized frequency and take no sample count.
For example, ``RootRaisedCosineQuadraticConstraint(0.25, 0.001, sps=4)``
limits the squared-error integral to :math:`0.001`; it does not guarantee
a peak tolerance. Each converts to its matching objective with
``to_objective()``, preserving rolloff and samples per symbol.

Group-delay limits
------------------

:class:`~fird.constraint.GroupDelayBoundsConstraint` sets lower and upper
delays on the supplied grid. Bounds on residual delay can use a common free
offset or a reference frequency. :class:`~fird.constraint.GroupDelayRippleConstraint`
instead limits the peak-to-peak variation in samples, optionally after
subtracting a desired delay profile. For example, to keep total delay between
:math:`7.9` and :math:`8.1` samples while approximately preserving plant
magnitude, pass these independently to :class:`~fird.designer.FIRDesigner`:

.. code-block:: python

   total_constraints = GroupDelayBoundsConstraint(f_pass, 7.9, 8.1)
   designed_constraints = MagnitudeBoundsConstraint(f_pass, lower=0.98, upper=1.02)

For compensation with unspecified latency, use
``GroupDelayRippleConstraint(f_pass, max_peak_to_peak=0.2)`` instead. See
:ref:`fir-group-delay` for the formulation and solver considerations.

Magnitude-only masks
--------------------

:class:`~fird.constraint.MagnitudeBoundsConstraint` imposes independent lower
and upper magnitude masks without a phase target. Scalars, arrays and callables
receiving the frequency grid are accepted. Endpoints are specified in
gain-normalized amplitude units and squared internally in the autocorrelation
model. Bounds whose squares overflow, or positive bounds whose squares
round to zero, are rejected at construction. See :ref:`fir-magnitude-design`
and :ref:`ref-wu1998`, equation (1.3).

When combined with delay specifications, the same mask acts directly on
the fixed-gain FIR tap response. A positive lower magnitude is then
generally nonconvex. Use ``designed_constraints`` to keep the magnitude
mask on the equalizer alone, or ``total_constraints`` for the cascade.

:class:`~fird.constraint.PiecewiseLinearMagnitudeBoundsConstraint` accepts
paired frequency ``bounds`` and corresponding ``lower`` and ``upper`` endpoint
arrays (or scalar masks), with ``points`` samples per band, default 100.
Interpolation is in amplitude before squaring. For example,
``PiecewiseLinearMagnitudeBoundsConstraint([0, 0.3, 0.5, 1],
lower=[0.98, 0.98, 0, 0], upper=[1.02, 1.02, 0.01, 0.01])`` specifies passband
and stopband masks and leaves the transition unspecified. All mask guarantees
are sampled, subject to numerical solver and factorization tolerances.

For a single power-error budget in a :ref:`magnitude phase mode <fir-magnitude-design>`,
use :class:`~fird.constraint.PowerLeastSquaresConstraint`. For target powers
:math:`P_i`, weights :math:`W_i`, gain :math:`g`, and bound :math:`B`, it imposes

.. math::

   \sum_i W_i \left(\left|\frac{H\left(f_i\right)}{g}\right|^2-P_i\right)^2 \leq B.

:class:`~fird.constraint.PiecewiseLinearPowerLeastSquaresConstraint` interpolates
targets in power and uses one weight per band. Both copies of shared edges
count in the sum. Increasing a band's sample count increases its contribution
unless the weights are adjusted. Plots show the target, not a pointwise mask.

Complex-response error bounds
-----------------------------

:class:`~fird.constraint.ResponseErrorConstraint` imposes sampled circular bounds

.. math::

   W_i\left|\frac{H\left(f_i\right)}{g}-D_i\right|\leq\delta_i.

Targets, weights, and bounds broadcast to the frequency grid. A zero target
gives a magnitude limit. For example, ``ResponseErrorConstraint(frequencies, 0, 1.1)``
limits magnitude to :math:`1.1` at those points. ``method="linear"`` uses a
conservative inscribed polygon; the default quadratic formulation is exact at
the grid points. Neither method guarantees bounds between points.

:meth:`~fird.constraint.ResponseErrorConstraint.to_objective` preserves the
relative tolerances. For positive bounds, the converted minimax weights are
:math:`W_i\frac{\max_j\delta_j}{\delta_i}`. Bounding this objective at the
largest original tolerance recovers the original sampled limits. Uniform
bounds, including all-zero bounds, leave the original weights unchanged.
When zero and positive bounds are mixed, conversion raises :exc:`ValueError`:
keep exact equalities as separate constraints and convert the positive bounds
only. The fractional-delay and differentiator conversions follow the same rule.

See :ref:`Liang et al. <ref-complex2006>`, equations (11)-(12), for the equivalent
second-order cone formulation of circular complex-error bounds. fird's default
method expresses these bounds as real quadratic inequalities.

:class:`~fird.constraint.ResponseLeastSquaresConstraint` bounds the sampled
weighted squared-error sum. For a delayed raised-cosine target, use
:class:`~fird.constraint.RaisedCosineLeastSquaresConstraint`. Its
:meth:`~fird.constraint.RaisedCosineLeastSquaresConstraint.to_objective` method and
:meth:`~fird.objective.RaisedCosineLeastSquaresObjective.to_constraint` preserve
the pulse parameters, design frequencies, and energy weights.

:class:`~fird.constraint.ChromaticDispersionConstraint`
bounds the analytic chromatic-dispersion error integral, including any
coefficient-energy regularization. Objective/constraint conversion preserves
the target, weights, method, and applicable integration parameters.

:class:`~fird.constraint.FractionalDelayConstraint` is the corresponding
convenience wrapper for the target
:math:`D(f)=\exp\left[-j\pi f\tau\right]`. Pass ``frequency_range``, total
``delay`` in samples, ``error_bound``, and the number of uniformly spaced
``points``. For an order-:math:`N` centered FIR with fractional offset
:math:`\mu`, use ``delay=N / 2 + mu``. Its
:meth:`~fird.constraint.FractionalDelayConstraint.to_objective` method returns
a matching :class:`~fird.objective.FractionalDelayObjective`.

:class:`~fird.constraint.DifferentiatorConstraint` bounds the weighted
complex error for the same derivative target as
:class:`~fird.objective.DifferentiatorObjective`.

:class:`~fird.constraint.FlatnessConstraint` imposes exact zero derivatives
of the signed zero-phase amplitude at a frequency normalized to Nyquist.
For example, ``FlatnessConstraint(0, order=4)`` sets derivatives one through
four to zero at DC; symmetry may already enforce some of them. Set the
response value separately, for example with ``LinearConstraint([0], [1], [0])``.
These are hard linear equalities, subject to solver feasibility tolerances,
and introduce no error variable. They cannot be converted to an objective.
Fixed-point coefficients can make exact flatness infeasible. With a known
cascade, select the designed or total scope explicitly; see
:ref:`fir-constraint-scope` and :ref:`sphx_glr_examples_flatness.py`.

:class:`~fird.constraint.L1CoefficientsConstraint` bounds the absolute sum of
the complete impulse response by default, counting symmetry pairs
twice and an even-order filter's center tap once. For example,
``L1CoefficientsConstraint(128, whole_filter=True)`` limits an integer-tap
semi-digital FIR DAC to 128 unit sources. The bound includes coefficient
gain, excludes cascade filters, and is unaffected by zeros inserted through
``period``. Conversion with ``to_objective()`` preserves the option.
Set ``whole_filter=False`` to count independent coefficients once.

:class:`~fird.constraint.L2CoefficientsConstraint` bounds the L2 radius of
physical taps. For example, ``L2CoefficientsConstraint(2, whole_filter=True)``
imposes :math:`\sum_n\left|h_n\right|^2\leq4` on the complete impulse response.
The default counts the full impulse response; set ``whole_filter=False`` to
count independent coefficients once. Complex taps contribute
both squared components, and continuous and fixed-point grids are supported.
Gain, symmetry, period, and cascade conventions match
:class:`~fird.objective.L2CoefficientsObjective`. Conversion in either direction
preserves the counting option; the objective reports squared energy, whereas
the constraint constructor and ``to_constraint`` accept a radius. See
:ref:`L2 coefficient energy <coefficient-l2>` for equations and a regularization example.

Use :class:`~fird.constraint.NyquistRippleConstraint` for a sampled
bound on the alias sum rather than exact zeros at the decision instants.
A joint design can bind either Nyquist specification to a symmetric
subfilter or to an overall FIR expression. For example,
``stage.constraint(NyquistConstraint(2))`` constrains the stage, while
``pulse.constraint(NyquistRippleConstraint(rate, grid, 0.01))`` constrains
the matched pulse. One does not imply the other. See
:ref:`sphx_glr_examples_reconfigurablenyquist.py`.

.. _Constraints:

See :ref:`linear programming foundations <ref-rabiner1972>` for joint
time- and frequency-domain specifications. For
:class:`~fird.constraint.NyquistConstraint` and prescribed zero coefficients,
see :ref:`Nyquist and prescribed-zero FIR design <ref-nyquist1985>`.
Related sparsity applications and algorithms are discussed in
:ref:`sparse half-band-like designs <ref-halfband2007>` and
:ref:`LP-based sparsity heuristics <ref-sparse2010>`.

:class:`~fird.constraint.PiecewiseQuadraticConstraint` limits the analytically integrated
weighted squared response error defined by
:class:`~fird.objective.PiecewiseQuadraticObjective`. For example,
``PiecewiseQuadraticConstraint([0, 0.3], [1], bound=0.001)`` bounds the passband
squared-error integral. Band endpoints, desired values, and weights follow
the objective's conventions, including endpoint interpolation. Weights enter
once; the bound is on the integral, not on pointwise amplitude error or RMS.

Convert an objective with ``objective.to_constraint(bound)``, or obtain an
equivalent objective with ``constraint.to_objective()``. For example:

.. code-block:: python

   from fird.designer import FIRDesigner
   from fird.objective import L1CoefficientsObjective, PiecewiseQuadraticObjective

   error_limit = PiecewiseQuadraticObjective([0, 0.3, 0.5, 1], [1, 0]).to_constraint(0.001)
   designer = FIRDesigner(20, L1CoefficientsObjective(), error_limit)

Bounds must be finite and nonnegative. Nonconstant quadratic constraints
select SCIP automatically, giving QCQP models for continuous coefficients
and MIQCP models when integer or binary variables are present. Gain, period,
symmetry, and the objective's constant-magnitude cascade restriction apply.

:class:`~fird.constraint.PiecewiseFunctionConstraint` specifies pointwise
amplitude limits using one callable per band (or one shared callable).
Each callable returns ``(desired, deviation)``; a scalar desired value uses
deviation one. Set ``sample_number`` to an integer applied to every band or
a sequence with one count per band (default 100). Counts must be at least two.
The spacing is :math:`\frac{u-l}{N-1}`, where :math:`l,u` are the band endpoints and :math:`N` is the sample count in each band.
Limits hold at the sampled frequencies, including both endpoints. For example:

.. code-block:: python

   from fird.constraint import PiecewiseFunctionConstraint

   limits = PiecewiseFunctionConstraint(
       [0, 0.3, 0.5, 1],
       [lambda f: (1 - f**2, 0.01), lambda f: (0, 0.001)],
       sample_number=[301, 501],
   )

With positive deviations, ``limits.to_objective()`` returns a
:class:`~fird.objective.PiecewiseFunctionObjective` with inverse-deviation
weights and the same samples. For an integrated squared-error bound instead, use
:class:`~fird.constraint.FunctionQuadraticConstraint` with ``bounds``,
``function``, and ``bound``. Sampling and interpolation follow
:class:`~fird.objective.FunctionQuadraticObjective`. Functions return
``(desired, weight)`` or a scalar target with weight one. Conversions through
``to_constraint`` and ``to_objective`` preserve the interpolated specification.

See :ref:`quadratic optimization <ref-quadratic2004>` for the continuous QCQP
framework and :ref:`constrained least-squares FIR design <ref-cls1996>` for
integrated-error minimization with amplitude constraints.

:class:`~fird.constraint.ComplexityConstraint` bounds the weighted sum of
SPT multiplier adders, structural adders, and word registers. For example,
``ComplexityConstraint(20, adder_weight=1, register_weight=0.25)`` imposes
:math:`A+\frac{R}{4}\leq20`. Both weights default to one; setting the register
weight to zero omits variables and constraints used only for register cost.
See :class:`~fird.objective.ComplexityObjective` for the folded direct-form
hardware model, coefficient requirements, and symmetry conventions.

Pass a :class:`~fird.sharing.SharingConfig` as ``sharing`` on
:class:`~fird.constraint.ComplexityConstraint` to select sharing method,
candidate spaces, and multiplier depth. A zero adder weight omits the graph.

:class:`~fird.constraint.SharingConstraint` limits the total shared
multiplier and structural adders without register cost. Convert from
:class:`~fird.objective.SharingObjective` using
``objective.to_constraint(bound)``, or back with ``constraint.to_objective()``.
The integer budget asserts existence of an implementation within the chosen
search space. See :doc:`sharing` for all methods, requirements, and depth semantics.

:class:`SPTTermConstraint(max_terms=None, per_coefficient_terms=None) <fird.constraint.SPTTermConstraint>` limits
nonzero canonical signed digits. Supply a total budget, per-coefficient limits
(a scalar or sequence in center-out order), or both. Fixed-point precision and
finite bounds are required. See :doc:`objective` for the shared digit model
and :ref:`sphx_glr_examples_minimumsptdesign.py` for an example.

For complex taps, ``component="both"`` sums the total real and imaginary digit
counts. Per-coefficient limits apply independently to each selected component;
use ``component="real"`` and ``component="imag"`` in separate constraints for
different budgets. See :ref:`complex-spt` for equations and counting conventions.

Plotting specifications
-----------------------

Magnitude masks draw lower and upper limits at the design samples. The
piecewise mask joins samples only within each band. For complex error bounds,
use different axes for the frequency view and the complex-plane view:

.. code-block:: python

   from fird.constraint import ResponseErrorConstraint

   limit = ResponseErrorConstraint([-0.5, 0.5], [1j, -1j], 0.1, weights=[1, 2])
   limit.plot(ax_frequency, component="magnitude_bounds")
   limit.plot_region(1, ax=ax_complex)

The first plot shows the lower and upper magnitudes of each error disk;
it does not show the phase restriction. The second plot is a disk boundary centered at :math:`-j` with radius
:math:`0.05`. With the linear method it is the inscribed polygon actually
used by the solver. Least-squares constraints instead plot their objective's
target: the bound on total squared error is not a pointwise tolerance.

.. inheritance-diagram:: fird.constraint
   :parts: 1
   :top-classes: fird.constraint.Constraint

Unit-step response
------------------

Use :class:`~fird.constraint.StepResponseConstraint` to bound the signed,
gain-normalized step of a real FIR, including a known real cascade and
zero insertion. For example, ``StepResponseConstraint(range(25), upper=1.05)``
caps overshoot for a unit final value without restricting individual taps.
Supply both sides for an envelope, or equal bounds for an exact value. See :ref:`sphx_glr_examples_stepovershoot.py`.

API
---

.. automodule:: fird.constraint
   :members:
   :exclude-members: ABC, abstractmethod, magnitude_response, Symmetry
   :undoc-members:
   :show-inheritance:
