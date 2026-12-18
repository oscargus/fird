Objective
=========

An objective tells the designer what to minimize. Choose a response-error
objective to fit a target, or a coefficient or hardware objective to reduce
implementation cost. Use a :doc:`constraint` for a limit that must be met.
All FIR objectives derive from :class:`~fird.objective.Objective`.

**Peak signed-amplitude error**

* :class:`~fird.objective.LinearObjective` minimizes the largest weighted
  signed-amplitude error at specified frequencies.
* :class:`~fird.objective.PiecewiseLinearObjective` minimizes sampled peak
  error against linear targets in each band.
* :class:`~fird.objective.FunctionLinearObjective` minimizes sampled peak
  error using a callable that supplies targets and weights.
* :class:`~fird.objective.PiecewiseFunctionObjective` allows a different
  target and weight function in each band.
* :class:`~fird.objective.CICDroopLinearObjective` minimizes peak CIC
  compensation error at the design samples.

**Magnitude, power, and group delay**

* :class:`~fird.objective.MagnitudeMinimaxObjective` minimizes peak weighted
  magnitude error without specifying phase.
* :class:`~fird.objective.PiecewiseLinearMagnitudeMinimaxObjective` minimizes
  peak error against magnitude targets interpolated between band endpoints.
* :class:`~fird.objective.PowerLeastSquaresObjective` minimizes the weighted
  sum of squared power-response errors at the design samples.
* :class:`~fird.objective.PiecewiseLinearPowerLeastSquaresObjective` fits
  linearly interpolated power targets by weighted least squares.
* :class:`~fird.objective.GroupDelayMinimaxObjective` minimizes the largest
  weighted group-delay error.
* :class:`~fird.objective.GroupDelayRippleObjective` minimizes peak-to-peak
  variation in group delay or delay error.

**Peak complex response error**

* :class:`~fird.objective.ResponseMinimaxObjective` minimizes the largest
  weighted distance to a complex target on the design grid.
* :class:`~fird.objective.FractionalDelayObjective` minimizes peak error
  relative to an ideal fractional delay.
* :class:`~fird.objective.DifferentiatorObjective` minimizes peak error
  relative to a delayed differentiator.

**Squared response error**

* :class:`~fird.objective.ResponseLeastSquaresObjective` minimizes the weighted
  sum of squared complex errors over the design samples.
* :class:`~fird.objective.PiecewiseQuadraticObjective` minimizes integrated
  squared error for piecewise-linear band targets.
* :class:`~fird.objective.FunctionQuadraticObjective` minimizes integrated
  squared error for a target interpolated from samples of a callable.
* :class:`~fird.objective.CICDroopQuadraticObjective` minimizes integrated
  squared CIC compensation error.
* :class:`~fird.objective.ChromaticDispersionObjective` minimizes integrated
  squared dispersion compensation error plus optional regularization.

**Pulse shaping and step response**

* :class:`~fird.objective.RaisedCosineLinearObjective` minimizes sampled peak
  amplitude error for a raised-cosine target.
* :class:`~fird.objective.RootRaisedCosineLinearObjective` minimizes sampled
  peak amplitude error for a root-raised-cosine target.
* :class:`~fird.objective.RaisedCosineQuadraticObjective` minimizes integrated
  squared amplitude error for a raised-cosine target.
* :class:`~fird.objective.RootRaisedCosineQuadraticObjective` minimizes
  integrated squared amplitude error for a root-raised-cosine target.
* :class:`~fird.objective.RaisedCosineLeastSquaresObjective` fits a delayed
  raised-cosine response by sampled complex least squares.
* :class:`~fird.objective.StepResponseObjective` minimizes peak weighted
  unit-step response error at specified sample indices.

**Coefficients and implementation cost**

* :class:`~fird.objective.FilterOrderObjective` finds the lowest feasible
  FIR order for the specified symmetry and length parity.
* :class:`~fird.objective.L1CoefficientsObjective` minimizes the sum of
  absolute coefficient values.
* :class:`~fird.objective.L2CoefficientsObjective` minimizes coefficient
  energy, the squared Euclidean norm of the coefficients.
* :class:`~fird.objective.MaxNonzeroCoefficientsObjective` minimizes the
  number of nonzero independent coefficients.
* :class:`~fird.objective.HammingDistanceObjective` minimizes bit changes
  between successive coefficients.
* :class:`~fird.objective.SPTTermObjective` minimizes the number of nonzero
  signed digits in the independent coefficients.
* :class:`~fird.objective.ComplexityObjective` minimizes the weighted sum of
  adder and register counts.
* :class:`~fird.objective.SharingObjective` minimizes the combined count of
  shared multiplier adders and structural adders.

**Combining objectives**

* :class:`~fird.objective.CompoundObjective` minimizes a weighted sum of
  objective expressions.
* :class:`~fird.objective.MinimaxObjective` minimizes the largest of the
  component objective expressions.

See :doc:`/frequency-units` for local Nyquist units and optional physical sample rates.

Reading the desired response
----------------------------

Call ``target_response(frequencies)`` on a response objective or its matching
response-error constraint to obtain the target, without solving or plotting.
The result uses the specification's native units: signed zero-phase amplitude,
magnitude, power, or complex response. It excludes weights and error limits.
Specifications that only bound coefficients, hardware costs, or a magnitude
interval do not have a unique response target.

Analytic targets such as :class:`~fird.objective.DifferentiatorObjective` can
be evaluated on an independent grid. Explicit sample arrays support lookup at
design samples, not interpolation. Piecewise linear targets interpolate within
each band and return NaN in gaps. At a shared edge, a bandwise lookup uses the
later band. For :class:`~fird.farrow.FarrowMinimaxObjective`, pass frequencies
and delays separately; for its default delay target also supply the designer's
``base_delay``. The result has one row per frequency and one column per delay.

Sampled signed-amplitude objectives
-----------------------------------

:class:`~fird.objective.LinearObjective` minimizes weighted peak error on an
explicit frequency grid:

.. math::

   J=\max_i W_i\left|H_R\left(f_i\right)-D_i\right|.

Here :math:`H_R` is the gain-normalized signed zero-phase amplitude, and
frequencies are normalized to Nyquist. For antisymmetric filters, the amplitude
convention also removes the factor :math:`-j`. Weights multiply amplitude error;
larger weights give the corresponding frequencies greater importance.
The objective and reported value use weighted amplitude units. Check a
separate dense grid for peaks between design samples.

:class:`~fird.objective.PiecewiseLinearObjective` specifies band endpoint pairs
in ``bounds`` and one ``desired_values`` entry per endpoint. Targets interpolate
linearly within each band. Supply the bands in frequency order without overlap;
adjacent bands may share an endpoint. Repeat target values for a constant band.
``weights`` supplies one constant weight per band, defaulting to one. For example:

.. code-block:: python

   from fird.objective import PiecewiseLinearObjective

   error = PiecewiseLinearObjective(
       [0, 0.3, 0.5, 1],
       [1, 1, 0, 0],
       [1, 10],
       points=[201, 301],
   )
   limits = error.to_constraint(0.01)

This gives stopband error ten times the passband weight. The converted
constraint permits passband deviation :math:`0.01` and stopband deviation
:math:`0.001` at the stored samples. Conversion divides the bound by each
weight and requires finite, strictly positive weights. The resulting
:class:`~fird.constraint.PiecewiseLinearConstraint` keeps the original bands
and sample counts, so its plot leaves the transition between bands blank.

``points`` specifies samples per band, including both endpoints; it defaults
to 100. Supply one integer for every band or a sequence of counts. Gaps
contribute no error, and touching bands keep both endpoint specifications.
These are sample counts, not continuous-frequency guarantees. See
:ref:`linear programming FIR design <ref-rabiner1972>` for background.

:class:`~fird.objective.FunctionLinearObjective` uses the same sampling controls
with one callable shared across all bands. The callable receives a scalar
frequency and returns ``(desired, weight)``; a scalar return value uses weight
one. For example,
``FunctionLinearObjective([0, 0.3], lambda f: (1 - f**2, 2), points=301)``
approximates a curved signed-amplitude target. Optimization and constraint
conversion use stored samples, while plotting evaluates the target again.
The ``weight`` returned here multiplies amplitude error. In
:class:`~fird.objective.FunctionQuadraticObjective`, weights instead enter
the squared-error integral once.

Use :class:`~fird.objective.PiecewiseFunctionObjective` when the bands need
different functions, including different targets at the same band edge:

.. code-block:: python

   from fird.objective import PiecewiseFunctionObjective

   error = PiecewiseFunctionObjective(
       [0, 0.3, 0.5, 1],
       [lambda f: (1 - f**2, 1), lambda f: (0, 10)],
       sample_number=[301, 501],
   )
   limits = error.to_constraint(0.01)

The functions are sampled only at construction. The resulting
:class:`~fird.constraint.PiecewiseFunctionConstraint` uses those samples
with tolerances :math:`0.01` and :math:`0.001`, respectively. Both plots
leave the transition blank.

.. _fir-group-delay:

Group delay and cascade compensation
------------------------------------

Group-delay specifications operate on phase slope, in **output-clock
samples**, not on phase or complex-amplitude error. For a known plant
:math:`C` and designed equalizer :math:`E`, the total delay is
:math:`\tau_C\left(f\right)+\tau_E\left(f\right)`. With no cascade, a
measured plant delay curve can instead be subtracted from the desired total
delay before passing the target to the FIR objective.

* :class:`~fird.objective.GroupDelayMinimaxObjective` minimizes
  :math:`\max_i w_i\left|\tau_i-d_i\right|`. For a fixed latency, supply that
  latency as ``desired_delay``. With ``free_offset=True``, one common offset
  is fitted as well. With ``reference_frequency``, the delay at the specified
  frequency is subtracted instead; it need not be a design point.
* :class:`~fird.objective.GroupDelayRippleObjective` minimizes the full
  peak-to-peak spread of :math:`\tau_i-d_i`. For unit weights this is twice
  the minimax error with a free offset. Neither criterion penalizes a common
  latency in this case. Reported, converted, and compound costs use unsquared
  delay units.
* Use :class:`~fird.constraint.GroupDelayBoundsConstraint` or
  :class:`~fird.constraint.GroupDelayRippleConstraint` for a hard limit
  independent of the objective. Set a meaningful ``min_magnitude``: delay is
  undefined at a null. This lower magnitude applies to the selected response,
  including the reference sample. It does not impose unity magnitude.

For tap positions :math:`p_n` including the period, define the tap moment
:math:`M\left(f\right)=\sum_n p_n h_n e^{-j\pi f p_n}`. The phase derivative
can be evaluated without phase unwrapping (see :ref:`Smith <ref-smith2007>`):

.. math::

   \tau_E\left(f\right) =
   -\frac{1}{\pi}\frac{d}{df}\arg E\left(f\right)
   =\frac{\operatorname{Re}\left(M\left(f\right)
        \overline{E\left(f\right)}\right)}{\left|E\left(f\right)\right|^2}.

Here :math:`E` and :math:`M` use the same coefficient gain. For a known IIR
the numerator delay adds and the denominator delay subtracts. Hard intervals
are multiplied by the positive response power. When an unknown error or
offset multiplies power, an auxiliary variable equals that power, so the
constraints remain quadratic but are generally **nonconvex**. Real and
complex FIR taps, including fixed-point taps, are supported with fixed gain.
A nonzero coefficient warm start can help a local nonlinear solver; local
termination does not establish a global optimum.

For phase compensation with real FIR taps, use ``symmetry="none"``.
Real symmetric or antisymmetric taps add constant delay wherever their
response is nonzero and cannot cancel the plant's delay variation.

Check :meth:`~fird.designer.FIRDesigner.group_delay` on an independent grid;
the sampled constraints give no between-sample guarantee. See
:ref:`sphx_glr_examples_iirphaseequalizer.py` for direct ripple minimization
with a near-unity magnitude mask on the FIR alone.

Sampled pulse-shaping targets
-----------------------------

:class:`~fird.objective.RaisedCosineLinearObjective` and
:class:`~fird.objective.RootRaisedCosineLinearObjective` minimize sampled peak
signed-amplitude error against raised-cosine and nonnegative square-root
raised-cosine targets. Both accept ``rolloff`` in :math:`\left[0,1\right]`,
positive integer ``sps`` (samples per symbol, default 2), and ``points``
(default 1000). Sampling covers the full Nyquist interval with unit weights.
The transition endpoints :math:`\frac{1-\alpha}{s}` and
:math:`\frac{1+\alpha}{s}` need not coincide with samples. Zero rolloff gives
a rectangular target. Any transition portion above Nyquist is excluded.

For example, ``RootRaisedCosineLinearObjective(0.25, sps=4, points=2001)``
constructs a sampled minimax criterion. By comparison,
:class:`~fird.objective.RaisedCosineQuadraticObjective` and
:class:`~fird.objective.RootRaisedCosineQuadraticObjective` integrate squared
amplitude error analytically and take no sample-count argument. See
:ref:`sphx_glr_examples_raisedcosine.py` for pulse-shaping designs.

Optimizing the response of one filter and optimizing decisions at the
receiver are different problems. Compare RRC fits with an
:ref:`orthogonal matched pair <sphx_glr_examples_orthogonalpulse.py>`, or
compare RC and flipped-exponential pulses under a
:ref:`sampling offset <sphx_glr_examples_nyquisttiming.py>`.
The :ref:`fractionally spaced equalizer <sphx_glr_examples_fractionalspacedequalizer.py>`
varies receiver tap spacing, whereas the
:ref:`faster-than-Nyquist example <sphx_glr_examples_fasterthannyquist.py>`
varies the interval between transmitted symbols.

Magnitude-only objectives
-------------------------

:class:`~fird.objective.MagnitudeMinimaxObjective` minimizes weighted peak
amplitude-magnitude error with either :class:`~fird.magnitude.Phase` mode.
:class:`~fird.objective.PowerLeastSquaresObjective` minimizes weighted squared
power error. The latter expects power targets, not magnitudes; these are
different criteria. See :ref:`fir-magnitude-design` and :ref:`ref-wu1998`.

:class:`~fird.objective.PiecewiseLinearMagnitudeMinimaxObjective` and
:class:`~fird.objective.PiecewiseLinearPowerLeastSquaresObjective` accept
``bounds`` as paired band endpoints and ``desired_values`` at each endpoint,
with constant ``weights`` per band. ``points`` gives samples per band (default
100, including both endpoints); gaps remain unspecified. Power targets are
interpolated in power, magnitude targets in amplitude. Shared endpoints retain
both specifications. Magnitude minimax ``to_constraint(bound)`` preserves the
sampled weighted amplitude tolerances as lower and upper magnitude masks.
For piecewise targets, the resulting
:class:`~fird.constraint.PiecewiseLinearMagnitudeBoundsConstraint` clips the
lower limit at zero at each sample and plots each band separately.

For power least squares, ``to_constraint(bound)`` limits the sum over all
samples, not the error at each frequency. It returns a
:class:`~fird.constraint.PowerLeastSquaresConstraint` or, for a band specification,
a :class:`~fird.constraint.PiecewiseLinearPowerLeastSquaresConstraint`.

Full complex-response objectives
--------------------------------

See :ref:`Liang et al. <ref-complex2006>`, equations (4)-(5), for constrained
complex least-squares and minimax criteria. Their Section III gives real-variable
SOCP formulations; the quadratic methods below express the errors directly as
real sums of squares.

:class:`~fird.objective.RaisedCosineLeastSquaresObjective` fits a delayed
raised-cosine target on a specified frequency grid. Use it when the phase of
a nonconstant cascade matters, as in the
:ref:`transmit/receive example <sphx_glr_examples_transmitreceive.py>`.

:class:`~fird.objective.ResponseLeastSquaresObjective` minimizes the sampled sum

.. math::

   J_{\mathrm{LS}}=\sum_i W_i\left|\frac{H\left(f_i\right)}{g}-D_i\right|^2.

Targets may be complex arrays or callables receiving the frequency grid.
Weights are positive, enter once, and may include quadrature weights when an
approximate integral is desired. Both real and complex coefficients are supported.

:class:`~fird.objective.ResponseMinimaxObjective` minimizes peak weighted complex
error. Its quadratic method minimizes a nonnegative squared-error epigraph:

.. math::

   \min t,\qquad
   W_i^2\left[\left(\operatorname{Re}E_i\right)^2+
   \left(\operatorname{Im}E_i\right)^2\right]\leq t,
   \qquad E_i=\frac{H\left(f_i\right)}{g}-D_i.

A standalone designer reports :math:`\sqrt{t}` in amplitude units. Within
weighted sums or :class:`~fird.objective.MinimaxObjective`, the quadratic
expression contributes :math:`t`, in squared-error units. With ``method="linear"``,
an inscribed polygon gives a conservative approximation in amplitude units
throughout; ``projection_count`` controls its angular resolution.
See :ref:`finite-angle complex approximation <ref-complex1987>`.
All sampled specifications require independent checks between design points.

:class:`~fird.objective.FractionalDelayObjective` is a convenience wrapper for
the common target :math:`D(f)=\exp\left[-j\pi f\tau\right]`. Pass an increasing
``frequency_range``, total ``delay`` in samples, and the number of uniformly
spaced ``points``. For an order-:math:`N` centered FIR with fractional offset
:math:`\mu`, use ``delay=N / 2 + mu``. Its
:meth:`~fird.objective.FractionalDelayObjective.to_constraint` method returns a
matching :class:`~fird.constraint.FractionalDelayConstraint`.

:class:`~fird.objective.DifferentiatorObjective` minimizes the sampled peak
complex error for an integer or fractional derivative. See
:ref:`sphx_glr_examples_differentiators.py` for three designs.

Chromatic-dispersion compensation
---------------------------------

:class:`~fird.objective.ChromaticDispersionObjective` implements the
:ref:`analytic least-squares formulation of Eghbali et al. <ref-chromatic-dispersion2014>`.
For Nyquist-normalized frequency :math:`f`, target delay :math:`\tau`, and signed
dispersion parameter :math:`K`, the desired compensator is

.. math::

   D\left(f\right)=\exp\left[jK\left(\pi f\right)^2-j\tau\pi f\right],\qquad
   K=\frac{D_{\mathrm{fiber}}\lambda^2z}{4\pi cT^2}.

Here :math:`D_{\mathrm{fiber}}` is the fiber dispersion in SI units,
:math:`\lambda` is wavelength, :math:`z` is distance, :math:`c` is the speed of
light, and :math:`T` is the sampling period. The dispersion parameter may have
either sign. The default target delay is half the physical FIR order.

The objective retains the constant target energy and uses the paper's normalization:

.. math::

   J=\frac12\int_l^u\left|\frac{H\left(f\right)}{g}-D\left(f\right)\right|^2\,\mathrm{d}f
     +\epsilon\sum_n\left|\frac{h_n}{g}\right|^2.

``bounds`` supplies the integration endpoints; ``regularization`` supplies
:math:`\epsilon\geq0`, which defaults to zero. Gram and cross terms are
integrated in closed form using complex error functions. SciPy supplies the
special functions; numerical quadrature and frequency sampling are not used
to build this objective. The resulting quadratic expression can be combined
with sampled response constraints. Cascades and adaptive gain are unsupported.
Internally a Gram factorization and linear auxiliary variables expose a
diagonal sum of squares, preserving convexity recognition in quadratic solvers.

With a symmetric integration band and the default centered delay, the centered
target :math:`e^{jK\left(\pi f\right)^2}` is even: both its real part
:math:`\cos\left(K\left(\pi f\right)^2\right)` and imaginary part :math:`\sin\left(K\left(\pi f\right)^2\right)` are even.
The continuous optimum can therefore use ordinary complex tap symmetry when
the remaining constraints preserve reversal. Set ``symmetry="even"`` explicitly;
see :ref:`fir-complex-symmetry` for the conditions and fixed-point caveat.

For :math:`c=\frac{h}{g}`, angular frequency :math:`\omega=\pi f`, and physical tap
positions :math:`p_n`, the quadratic criterion is

.. math::

   J=c^H\left(Q+\epsilon I\right)c-2\operatorname{Re}\left(c^Hd\right)+C,
   \qquad C=\frac{\Omega_2-\Omega_1}{2\pi},

.. math::

   Q_{nm}=\frac{1}{2\pi}\int_{\Omega_1}^{\Omega_2}
       e^{j\left(p_n-p_m\right)\omega}\,\mathrm{d}\omega,
   \qquad
   d_n=\frac{1}{2\pi}\int_{\Omega_1}^{\Omega_2}
       e^{jK\omega^2+j\left(p_n-\tau\right)\omega}\,\mathrm{d}\omega.

With :math:`\Delta=\Omega_2-\Omega_1`, :math:`\bar\Omega=\frac{\Omega_1+\Omega_2}{2}`,
and the normalized convention :math:`\operatorname{sinc}\left(x\right)=\frac{\sin\left(\pi x\right)}{\pi x}`,

.. math::

   Q_{nm}=\frac{\Delta}{2\pi}
       e^{j\left(p_n-p_m\right)\bar\Omega}
       \operatorname{sinc}\left(\frac{\left(p_n-p_m\right)\Delta}{2\pi}\right).

For nonzero :math:`K`, complete the square with
:math:`s=\sqrt{-jK}` and :math:`r_n=p_n-\tau` to obtain

.. math::

   d_n=\frac{e^{-j\frac{r_n^2}{4K}}}{4\sqrt{\pi}\,s}
       \left[
       \operatorname{erf}\left(s\Omega_2-\frac{jr_n}{2s}\right)
       -\operatorname{erf}\left(s\Omega_1-\frac{jr_n}{2s}\right)
       \right].

The implementation evaluates an equivalent scaled complementary-error-function
form to avoid cancellation. At zero dispersion, it uses the exact limit

.. math::

   d_n=\frac{\Delta}{2\pi}e^{jr_n\bar\Omega}
       \operatorname{sinc}\left(\frac{r_n\Delta}{2\pi}\right).

For even or odd tap symmetry, let :math:`T` expand the independent normalized
complex taps :math:`x` to the full vector, :math:`c=Tx`. Substitution into the
paper's quadratic criterion, equations (6) and (10), gives the reduced form

.. math::

   Q_s=T^T\left(Q+\epsilon I\right)T,\qquad d_s=T^Td,\qquad
   J=x^HQ_sx-2\operatorname{Re}\left(x^Hd_s\right)+C.

The centered basis consists entirely of cosines for even tap symmetry or
:math:`-j` times sines for odd tap symmetry, so :math:`Q_s` is real, including
on asymmetric integration bands. Writing :math:`x=a+jb` separates the criterion:

.. math::

   J=a^TQ_sa+b^TQ_sb
     -2a^T\operatorname{Re}d_s-2b^T\operatorname{Im}d_s+C.

The implementation factors this smaller real matrix before constructing the
solver expressions. It removes the mixed real/imaginary quadratic terms and
approximately halves the factor variables and linking equalities. The full-tap
regularization is preserved, including the multiplicity of mirrored pairs.

See :ref:`sphx_glr_examples_chromaticdispersion.py` for compensation on
:math:`\left[-0.8,0.8\right]` with magnitude limited to :math:`1.1` at design points outside
that band. Convert the objective to an analytic error bound with
``objective.to_constraint(bound)``; the bound includes regularization when enabled.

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

:class:`~fird.objective.L1CoefficientsObjective` minimizes the absolute sum of
the full impulse response by default: symmetry pairs count twice, and an
even-order filter's center tap counts once. For complex taps the objective and
its corresponding constraint sum tap magnitudes, not the absolute values of
the real and imaginary parts separately. For real taps this counts unit current sources
in a semi-digital FIR DAC when ``fractional_bits=0``; see
:ref:`sphx_glr_examples_semidigitalfir.py`. Coefficient gain is included in
the cost. Cascades and zeros inserted by ``period`` do not add to it.
``to_constraint(bound)`` preserves this counting option.
Set ``whole_filter=False`` to count each independent coefficient once.

.. _coefficient-l2:

:class:`~fird.objective.L2CoefficientsObjective` minimizes squared tap energy:

.. math::

   J_2=\left\lVert h\right\rVert_2^2
      =\sum_i m_i\left|h_i\right|^2
      =\sum_i m_i\left(a_i^2+b_i^2\right).

With the default ``whole_filter=True``, symmetry pairs have multiplicity
:math:`m_i=2` and an unpaired center has :math:`m_i=1`. Set ``whole_filter=False``
for unit multiplicities. Unsymmetric taps
always count once. This includes actual coefficient gain and fixed-point
scaling, excludes a known cascade, and is unaffected by period-inserted zeros.
It supports real and complex coefficients, all tap symmetries, and continuous
or fixed-point grids. Magnitude-only designs use the gain-scaled lag-zero
autocorrelation, which equals full tap energy.

The reported objective and all compound/minimax expressions use energy
units. Minimizing energy alone gives the same optimum as minimizing its square
root; in weighted sums, this implements quadratic regularization. For example:

.. code-block:: python

   from fird.objective import L2CoefficientsObjective, ResponseLeastSquaresObjective

   energy = L2CoefficientsObjective(whole_filter=True)
   objective = ResponseLeastSquaresObjective([-0.5, 0.5], [1, 1]) + 0.01 * energy
   radius_limit = energy.to_constraint(2)
   recovered_energy = radius_limit.to_objective()

:meth:`~fird.objective.L2CoefficientsObjective.to_constraint` takes an L2 radius,
so the bound above permits energy up to :math:`4`.
:meth:`~fird.constraint.L2CoefficientsConstraint.to_objective` recovers the
tap-energy objective and preserves ``whole_filter``. To cap energy at
:math:`E`, pass :math:`\sqrt{E}`. Continuous quadratic objectives use HiGHS;
integer quadratic objectives and nonconstant quadratic constraints select SCIP.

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
:math:`\max\{\left(h-1\right)^2,h^2\}` imposes :math:`\left(h-1\right)^2\leq t` and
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
The spacing in each band is :math:`\frac{u-l}{N-1}`, where :math:`l,u` are the band endpoints and :math:`N` is the sample count. Targets and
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
pulse-shaping targets on :math:`\left[0,1\right]`. Both accept ``rolloff`` in :math:`\left[0,1\right]`, a positive
integer ``sps`` (default 2).
Both integrate the exact amplitude target analytically and take no sampling
parameters. For example, ``RootRaisedCosineQuadraticObjective(0.25, sps=4)``.
Zero rolloff gives an exact rectangular target. The integration stops at
Nyquist even if the transition extends above it.

On the transition interval, let :math:`l=\frac{1-\alpha}{s}` and
:math:`x=\frac{\pi s\left(f-l\right)}{2\alpha}`, where :math:`\alpha` is ``rolloff`` and
:math:`s` is ``sps``. The raised-cosine target is
:math:`\frac{1+\cos x}{2}`; its nonnegative square root is
:math:`\cos\left(\frac{x}{2}\right)` because :math:`0\leq x\leq\pi`. Products with the FIR
sine/cosine basis and the squared target have closed-form trigonometric
integrals. These produce a quadratic polynomial in the coefficient variables,
including the exact constant error term. Converting to a constraint preserves
the analytic target.

The integrated-error APIs are named :class:`~fird.objective.PiecewiseQuadraticObjective` and
:class:`~fird.constraint.PiecewiseQuadraticConstraint`. The former ``QuadraticObjective`` and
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

For complex taps, :class:`~fird.objective.MaxNonzeroCoefficientsObjective` and
:class:`~fird.constraint.MaxNonzeroCoefficientsConstraint` default to
``count_mode="combined"``: a tap contributes one if either component is nonzero.
With ``count_mode="separate"``, a tap with two nonzero components contributes
two. A purely real or purely imaginary tap contributes one in either mode.
Mirrored FIR taps count only once per independent pair.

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

.. _complex-spt:

Complex SPT digit counts
^^^^^^^^^^^^^^^^^^^^^^^^

The same SPT objective and constraint classes support fixed-point complex taps.
``component="both"`` (the default) sums digits in both real components;
``component="real"`` or ``"imag"`` selects only that component. For complex taps,

.. math::

   h_n=2^{-F}\sum_b2^b\left(d^{\left(R\right)}_{n,b}+j d^{\left(I\right)}_{n,b}\right),
   \qquad d^{\left(R\right)}_{n,b},d^{\left(I\right)}_{n,b}\in\{-1,0,1\},

.. math::

   J_{\mathrm{SPT}}=\sum_{n,b}
       \left(\left|d^{\left(R\right)}_{n,b}\right|+\left|d^{\left(I\right)}_{n,b}\right|\right).

Nonadjacency is imposed separately on each component. This extends the
:ref:`existing SPT formulation <ref-spt2001>` to the component representation;
it is a digit count, not a complex multiplier, adder, or sharing cost model.
FIR symmetry pairs count once, including conjugate pairs. Zero center components
contribute no digits. Farrow counts local taps, including symmetry copies,
and supports different branch precisions and selected fixed-point branches.

``max_terms`` limits the sum over selected components. In contrast,
``per_coefficient_terms`` applies independently to each selected component:
with ``component="both"``, a limit of two allows up to two real digits and two
imaginary digits in each tap. An FIR sequence has one entry per independent tap,
reused for both selected components. Farrow sequences retain their existing
branch/local-tap shape and are likewise reused. Use separate constraints with
different ``component`` selectors to specify different limits on each part.
Conversions between objectives and constraints preserve the selector.

Every selected unfixed component needs finite native bounds and fixed-point
precision. Use :class:`~fird.bound.ComplexBound` or
:class:`~fird.bound.FarrowComplexBound`, either manually or from a bound solver's
``to_bound()``; see :doc:`bound`. Bounds are applied before digit models are built,
and tighter intervals reduce digit widths. Retain the original response
constraints alongside exported intervals. See
:ref:`sphx_glr_examples_complexspt.py` for an end-to-end example.

Sharing methods
---------------

:class:`~fird.objective.SharingObjective` selects CSD pattern sharing,
topologically ordered adder graphs, or unordered hypergraphs through
:class:`~fird.sharing.SharingConfig`. Use ``ComplexityObjective(sharing=...)``
to include register cost. See :doc:`sharing` for candidate-space restrictions,
depth limits, hardware accounting, and examples.

Plotting targets
----------------

Use ``objective.plot(ax)`` to overlay a target on a response
whose axis uses the specification frequency units. See :doc:`/frequency-units`. Sampled magnitude and power targets are shown as points;
piecewise targets connect points only within the same band. Set
``plot_db=True`` for :math:`20\log_{10} A` for magnitude or :math:`10\log_{10} P`
for power.

For sampled complex targets, select ``component="real"``, ``"imag"``,
``"magnitude"`` (the default), or ``"phase"`` (principal angle in radians).
:class:`~fird.objective.ChromaticDispersionObjective` instead plots its analytic
phase without wrapping. If the delay is implicit, pass ``physical_order``
including the expansion due to the tap period.

CIC droop compensation
----------------------

:class:`~fird.objective.CICDroopLinearObjective` minimizes the sampled peak
cascade error; :class:`~fird.objective.CICDroopQuadraticObjective` minimizes
its integrated square, using numerical quadrature for the CIC-weighted moments.
Passband and stopband edges use the output Nyquist frequency. The stopband
objective weight defaults to zero: this ignores it, rather than bounding it.

.. figure:: ../_static/structures/cic.svg
   :alt: Integrators precede downsampling; combs and a compensation FIR follow it.

   Decimation example: the combs and designed compensation FIR run at the
   lower sample rate. Here :math:`R` is the decimation factor, :math:`N` the
   number of integrator/comb pairs, and :math:`M` the low-rate comb delay.
   The CIC stages are fixed; only the FIR taps are optimized.

To preserve the CIC attenuation at stopband design points, add a
:class:`~fird.constraint.CICDroopLinearConstraint` with a stopband: by default
it limits the compensator amplitude to unity. Choose
``stopband_response="cascade"`` to limit the combined response instead.
:class:`~fird.constraint.CICDroopQuadraticConstraint` sets independent limits
on band integrals and does not guarantee a pointwise peak.

Solver scaling
--------------

For numerical conditioning, use ``designer.solve(objective_scale=...)`` to
scale the complete objective temporarily, including weighted sums and minimax
combinations. This preserves specification weights and reported objective units.
The solve-time ``constraint_scale`` similarly scales active constraint equations.
See :ref:`solver-scaling`.

Unit-step response
------------------

Use :class:`~fird.objective.StepResponseObjective` to minimize peak weighted
step error at chosen causal output samples. For example,
``StepResponseObjective(range(14, 25), 1)`` minimizes the worst settling
error across those eleven samples. Convert it to a two-sided envelope with
``to_constraint(bound)``. See :ref:`sphx_glr_examples_stepovershoot.py`.

API
---

.. inheritance-diagram:: fird.objective
   :parts: 1
   :top-classes: fird.objective.Objective

.. automodule:: fird.objective
   :members:
   :exclude-members: ABC, abstractmethod, magnitude_response, pairwise, deepcopy, Symmetry
   :undoc-members:
   :show-inheritance:
