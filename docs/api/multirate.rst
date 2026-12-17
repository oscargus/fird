Multirate FIR signal paths
==========================

Build a signal path from filters and rate changes, then fit the desired
transfer and any selected aliases. Both designers can share coefficients
across paths and sample rates.

**Objectives**

* :meth:`~fird.multirate.MultirateComponentMinimaxDesigner.add_response`
  on the minimax designer includes a sampled transfer in the common peak
  error across all paths and settings.
* :meth:`~fird.multirate.MultirateComponentQuadraticDesigner.add_response`
  on the quadratic designer adds a sampled transfer to the least-squares
  fit, with optional weights per frequency.
* :doc:`FIR objectives <objective>` bound to registered stages or coefficient
  banks can be added to the path objective through ``stage_objective``.

**Constraints**

Both designers support the following constraints:

* :meth:`~fird.multirate.MultirateComponentMinimaxDesigner.add_response_bound`
  limits sampled response error or alias leakage independently of the objective.
* :meth:`~fird.multirate.MultirateComponentMinimaxDesigner.add_alias_cancellation`
  requires identical relative impulse responses across input phases without
  prescribing their shape.
* :meth:`~fird.multirate.MultirateComponentMinimaxDesigner.add_perfect_reconstruction`
  requires every input phase to reproduce the input with a specified delay
  and gain.
* :doc:`FIR constraints <constraint>` apply to registered stages or coefficient
  banks through ``stage_constraints``.

**Designers**

* :class:`~fird.multirate.MultirateComponentMinimaxDesigner` minimizes the
  largest absolute error across the real and imaginary response components.
* :class:`~fird.multirate.MultirateComponentQuadraticDesigner` minimizes the
  weighted sum of squared complex response errors.

**Building blocks**

* :class:`~fird.multirate.MultirateSignal` starts a path at a single input.
  Use the designer's :meth:`~fird.multirate.MultirateComponentMinimaxDesigner.input_signal`
  to access registered stages.
* :meth:`~fird.multirate.MultirateComponentMinimaxDesigner.coefficient`
  creates a continuous or fixed-point coefficient that multiple stages can share.
* :meth:`~fird.multirate.MultirateSignal.fir` applies an FIR filter at the
  current sample rate.
* :meth:`~fird.multirate.MultirateSignal.farrow` applies a Farrow filter
  at a fixed setting on the local clock.
* :meth:`~fird.multirate.MultirateSignal.delay` delays a path by a specified
  number of local samples.
* :meth:`~fird.multirate.MultirateSignal.downsample` keeps one sampling phase
  and discards the others.
* :meth:`~fird.multirate.MultirateSignal.upsample` inserts zeros between
  samples on a faster clock.
* :meth:`~fird.multirate.MultirateSignal.filter_bank` combines analysis and
  synthesis filters with a common rate-change factor across channels.

See :doc:`/frequency-units` for local Nyquist units and optional physical sample rates.

Each signal operation returns a new path; reusing a path creates a branch. Unlike
coefficient upsampling in :ref:`fir-interconnections`, rate changes act on signals.
Sampling phases are offsets on the faster clock. Addition aligns local
sample indices, not filter group delays.

For example, route every third input sample through a low-rate FIR and add a
delayed full-rate bypass. Inspect all alias transfers, not just row zero::

    from fird.multirate import MultirateSignal

    x = MultirateSignal()
    low_rate = x.downsample(3, phase=1).fir([2, -1])
    output = x.delay(2) + low_rate.upsample(3, phase=2)
    transfers = output.alias_responses([0.0, 0.25, 0.5])

For a low-level sampled response expression, use ``output.alias_components(f, alias)``
to obtain separate real and imaginary expressions. By default these are affine in the
unknown taps and can be compared with a complex target, including a fractional
delay, without imposing perfect reconstruction.

Both component designers accept ``add_response_bound(path, frequencies, desired, limit)``
independently of ``add_response``. The default quadratic method bounds complex
error magnitude. The linear method uses an inscribed polygon; the box method
bounds each component separately and is not a magnitude ceiling. Limits may
vary by sample. For an alias ceiling, select the alias index and set the target
to zero. Bounds use DTFT amplitude, not tone gain, and apply only on the
given grid. See :ref:`sphx_glr_examples_rationalconversion.py` for a rational
converter fitted under a hard sampled alias ceiling.

The :ref:`sphx_glr_examples_reconfigurablenyquist.py` example replaces a
stopband minimax objective with a bound on the same response and minimizes
the L1 norms of shared coefficient banks instead.

For example, solve a two-channel bank for its synthesis filters without
assuming quadrature-mirror symmetry or writing solver constraints::

    from fird.multirate import MultirateComponentQuadraticDesigner

    design = MultirateComponentQuadraticDesigner()
    synthesis = [[design.coefficient() for _ in range(2)] for _ in range(2)]
    bank = x.filter_bank([[1, 1], [1, -1]], synthesis, factor=2)
    design.add_perfect_reconstruction(bank, delay=1)
    design.solve()
    filters = [design.tap_values(taps) for taps in synthesis]

See :ref:`sphx_glr_examples_filterbanks.py` for executable critically sampled
and oversampled designs with independent time-domain reconstruction checks.

Both designers support exact requirements alone (a feasibility solve with
objective value zero), or together with sampled response objectives. Use
``design.add_alias_cancellation(bank)`` when the transfer should be alias-free
but its gain and shape should remain available for response fitting. This
differs from penalizing alias leakage at selected frequencies in
:ref:`sphx_glr_examples_multiratefir.py`.

Reconstruction matches a delayed, scaled impulse at every input phase and
every lag, subject to solver tolerance. Alias cancellation alone requires
identical relative impulse responses across phases without prescribing their
shape. Both specifications require equal input and output rates. Internal
rates may differ.

For joint design, start the path with ``MultirateSignal(allow_bilinear=True)``.
Each stage still takes real affine taps, but the overall path may contain
products of two unknowns. Polynomial degree above two is rejected. This
option does not select a solver: bilinear constraints generally require a
nonconvex solver such as SCIP, not HiGHS. Squaring a bilinear response error
can produce a quartic objective. The
:ref:`sphx_glr_examples_jointtworatefarrow.py` example instead minimizes a
sampled peak component error with linear inequalities on auxiliary taps
and bilinear equalities defining those taps.

To reuse the taps of a variable cascade in another stage, pass its ordered
tap expressions to
:meth:`~fird.multirate.MultirateComponentMinimaxDesigner.materialize_taps`
(also available on the quadratic designer). It ties each quadratic tap to
a continuous variable using one defining equality. Reuse that returned
tuple, for example in forward and reversed order for a matched cascade.
The definition and downstream products are each at most quadratic; the
original stage coefficients remain coupled throughout the solve. For a
multiphase path, select the intended input phase and preserve its lag
spacing rather than treating all phase rows as a single FIR.

An adjustable stage uses the polynomial branch order and local tap offsets of
:class:`~fird.farrow.FarrowDesigner`. For each numeric setting, build the path
with the same branch variables and add its response errors to one objective.
The setting is held constant during each response evaluation; this is not a
model of a sample-varying delay control. At half rate, a change of one input
sample corresponds to half a local sample. See
:ref:`sphx_glr_examples_multiratefarrow.py` for a joint fit and an independent
check between design settings.

Unequal input and output rates
------------------------------

For a repeating block of :math:`P` input samples and :math:`Q` output
samples, the output/input rate is :math:`R=\frac{Q}{P}`. These block lengths
include internal switching periods; they need not be the smallest integers
expressing the endpoint rate ratio.

- :meth:`~fird.multirate.MultirateSignal.alias_responses` takes frequencies
  normalized to **output Nyquist**. At output frequency :math:`f`, row
  :math:`r` multiplies the input DTFT at :math:`Rf+\frac{2r}{P}` modulo two.
  Both designers use this convention in their sampled objectives.
- :meth:`~fird.multirate.MultirateSignal.image_responses` takes frequencies
  normalized to **input Nyquist**. For a unit input tone at :math:`u`, row
  :math:`s` is its complex output amplitude at
  :math:`\frac{u}{R}+\frac{2s}{Q}` modulo two. For a matched pair of input
  and output frequencies, the tone gain equals the DTFT transfer divided by
  :math:`R`. For example, an unfiltered decimator preserves tone amplitude
  even though each alias DTFT term includes the reciprocal decimation factor.
- :meth:`~fird.multirate.MultirateSignal.polyphase_response` instead uses
  **block-clock Nyquist** and returns one matrix per frequency, with output
  phases as rows and input phases as columns. The block clock advances once
  per :math:`P` input or :math:`Q` output samples.

See :ref:`sphx_glr_examples_rationalconversion.py` for a 3:2 converter design,
image and alias plots, and direct measurements of two tones folding together.

Single-rate stages and signal-flow diagrams
-------------------------------------------

Pass an :class:`~fird.expression.FIRExpression` directly to
:meth:`~fird.multirate.MultirateSignal.fir`. Physical gain and leading delay
are preserved on the **local** clock. For example::

    from fird.expression import FIRDelay

    slow = x.downsample(2).fir(FIRDelay(3, gain=2))
    output = slow.upsample(2) + x
    diagram = output.to_graphviz()
    diagram.render("multirate-path", format="svg")

For fixed-point scalar design, pass ``fractional_bits=F`` to either designer
or to an individual ``design.coefficient(...)`` call. The solver optimizes an
integer directly; the returned expression, tap values, initial value and
bounds are in physical units. Grid spacing is :math:`2^{-F}`, not a word
length. Start with a continuous designer and specify precision on selected
coefficients to mix continuous and quantized taps. For a registered FIR
stage, set precision on its coefficient bank instead.

Register tunable stages once with either multirate designer using
``stages={"prototype": prototype}``. Build paths from ``design.input_signal()``.
Reusing a view or its coefficient bank across paths and rates shares the same
unknowns, including bounds and fixed-point grids. Bind existing stage or bank
constraints through ``stage_constraints``; an optional ``stage_objective`` adds
its value to the path objective. All specifications are solved in one model.
See :ref:`sphx_glr_examples_rationalconversion.py` for a local DC constraint
combined with an end-to-end alias bound.

A bare FIR expression in ``add_response`` or ``add_response_bound`` denotes
its physical causal transfer at the stage clock. In contrast, a native FIR
specification bound with ``view.constraint(...)`` retains its existing gain
normalization and frequency convention. Use ``design.tap_values(prototype)``
to read physical causal taps, including delay, spacing and known cascade.
The low-level ``MultirateSignal(designer=joint)`` remains available for an
existing :class:`~fird.joint.JointFIRDesigner`.

Graphviz diagrams expand embedded FIR expressions, share common upstream
signals, and show rate changes, sampling phases, and Farrow settings.
Notebook and gallery SVG display uses the same optional Graphviz dependencies
as :ref:`fir-interconnections`. See :ref:`sphx_glr_examples_jointtworatefarrow.py`.

For a design without explicit Pyomo calls, allocate bounded coefficients with
:class:`~fird.multirate.MultirateComponentMinimaxDesigner`. Add one path,
frequency vector, and complex target vector per setting. All settings share
one peak component error. To also suppress an alias transfer, add that alias
index explicitly with zero targets. The designer selects the solver, checks
termination, and returns the achieved sampled peak.

Use :class:`~fird.multirate.MultirateComponentQuadraticDesigner` with the same
paths and settings for sampled least squares instead. Its objective sums
weighted squared complex errors across all calls, including any explicitly
selected aliases. It does not divide by the number of samples. See
:ref:`sphx_glr_examples_multiratefir.py`. Switching the joint two-rate Farrow
fit to this designer changes the optimization criterion: the returned value
is no longer the peak component error.

API
---

Designers
^^^^^^^^^

.. autoclass:: fird.multirate.MultirateComponentMinimaxDesigner
   :members:
   :inherited-members:

.. autoclass:: fird.multirate.MultirateComponentQuadraticDesigner
   :members:
   :inherited-members:

Other
^^^^^

.. autoclass:: fird.multirate.MultirateSignal
   :members:
