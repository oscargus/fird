Farrow filter design
====================

A Farrow filter varies its delay by combining fixed FIR branches. Choose a
:class:`~fird.farrow.FarrowObjective` to minimize and use
:class:`~fird.farrow.FarrowConstraint` instances for requirements the design
must meet.

**Objectives**

* :class:`~fird.farrow.FarrowMinimaxObjective` minimizes peak weighted
  complex response error on a specified frequency-delay grid.
* :class:`~fird.farrow.FarrowUniformMinimaxObjective` minimizes the same
  peak error on uniformly spaced frequencies and delays.
* :class:`~fird.farrow.FarrowLeastSquaresObjective` minimizes the weighted
  sum of squared complex errors over the grid.
* :class:`~fird.farrow.FarrowStopbandEnergyObjective` minimizes weighted
  stopband energy integrated over frequency and delay.
* :class:`~fird.farrow.FarrowCoefficientObjective` minimizes the L1 norm,
  squared L2 norm, or nonzero tap count of selected branches.
* :class:`~fird.farrow.FarrowFilterOrderObjective` minimizes the sum or
  maximum of the selected branch orders.
* :class:`~fird.farrow.FarrowSPTTermObjective` minimizes the number of
  nonzero signed digits in selected branches.
* :class:`~fird.farrow.FarrowComplexityObjective` minimizes the weighted
  sum of adder and register counts across selected branches.

**Constraints**

* :class:`~fird.farrow.FarrowMinimaxConstraint` bounds weighted complex
  response error at each point on a specified frequency-delay grid.
* :class:`~fird.farrow.FarrowUniformMinimaxConstraint` applies pointwise
  error bounds on uniformly spaced frequencies and delays.
* :class:`~fird.farrow.FarrowLeastSquaresConstraint` bounds the weighted
  sum of squared complex errors over the grid.
* :class:`~fird.farrow.FarrowStopbandEnergyConstraint` bounds weighted
  stopband energy integrated over frequency and delay.
* :class:`~fird.farrow.FarrowDCConstraint` sets the normalized DC gain
  for every delay, not just the sampled delays.
* :class:`~fird.farrow.FarrowFixedCoefficientConstraint` fixes one tap
  by branch and local tap index.
* :class:`~fird.farrow.FarrowCoefficientConstraint` bounds the L1 norm,
  L2 norm, or nonzero tap count of selected branches.
* :class:`~fird.farrow.FarrowFilterOrderConstraint` limits the sum or
  maximum of the selected branch orders.
* :class:`~fird.farrow.FarrowSPTTermConstraint` limits nonzero signed
  digits in total, per tap, or both.
* :class:`~fird.farrow.FarrowComplexityConstraint` bounds the weighted
  sum of adder and register counts across selected branches.

**Designer**

* :class:`~fird.farrow.FarrowDesigner` jointly optimizes all FIR branches
  for the chosen objective and constraints.

**Bound solver**

* :class:`~fird.bound.FarrowBoundSolver` finds the feasible range of
  each branch tap, with separate real and imaginary ranges for complex taps.

The Farrow response is a polynomial in the variable delay :math:`\mu`:

.. math::

   H\left(f,\mu\right)=\sum_{p=0}^{P}\mu^p
     \sum_{n=0}^{L_p-1} c_{p,n}\exp\left(-j\pi f\left(n+o_p\right)\right).

Frequency is normalized to Nyquist, and delays are in samples. ``lengths``
specifies the number of taps in each branch, so the polynomial order is
``len(lengths)-1``. Branches may have different lengths and parity.
``tap_offsets`` specifies integer starting positions on the physical tap axis.
By default, :math:`o_p=\left\lfloor\frac{\max_q L_q-L_p}{2}\right\rfloor`.
For example, lengths ``[9, 7, 5]`` get offsets ``[0, 1, 2]`` and share a
center at sample four. If the length difference is odd, the shorter branch
is centered half a sample earlier. Pass explicit zeros for left alignment.

.. figure:: ../_static/structures/farrow.svg
   :alt: Three parallel FIR branches weighted by successive powers of delay.

   A second-order Farrow filter. Changing :math:`\mu` changes the output
   without changing the branch coefficients; branch offsets are included in each FIR.

The default desired response is :math:`D\left(f,\mu\right)=\exp\left[-j\pi f\left(\tau_0+\mu\right)\right]`, where :math:`\tau_0` is ``base_delay``. The
default ``base_delay`` is half the largest occupied tap index. Thus the delay
grid supplies the variable part, not the complete filter delay. Symmetry is
optional; ``symmetry="alternating"`` imposes even/odd symmetry on even/odd
polynomial branches, respectively. Symmetry is local to each branch.
You can also pass :class:`~fird.symmetry.Symmetry` members, including
``Symmetry.ALTERNATING``, or mix members and strings in a branch sequence.
The designer stores a tuple of resolved members, using ``Symmetry.NONE``
for branches with no imposed symmetry.

Uniform sampled grids can be specified directly with
:class:`~fird.farrow.FarrowUniformMinimaxObjective` and
:class:`~fird.farrow.FarrowUniformMinimaxConstraint`. For example,
``FarrowUniformMinimaxObjective(0.6, frequency_points=45, delay_points=11)``
samples frequencies from zero to 0.6 and delays from -0.5 to 0.5. Use
``delay_bounds=0.25`` for a symmetric quarter-sample range, or pass two
endpoints to either axis for an asymmetric interval.
Assign to ``frequency_points``, ``delay_points``, ``frequency_bounds``, or
``delay_bounds`` to change the grid before constructing the next designer.
Resizing an axis preserves constant sample data but rejects arrays that vary
along that axis rather than silently interpolating them. Existing solver models
are not rebuilt by editing a specification.

Basic use
---------

.. code-block:: python

   import numpy as np
   from fird.bound import FarrowBound
   from fird.designer import FarrowDesigner
   from fird.farrow import (
       FarrowMinimaxObjective,
       FarrowDCConstraint,
   )

   objective = FarrowMinimaxObjective(
       np.linspace(0, 0.6, 25), np.linspace(-0.5, 0.5, 9)
   )
   designer = FarrowDesigner(
       [5, 3, 3], objective,
       FarrowDCConstraint(), bounds=FarrowBound(lower=-2, upper=2),
       tap_offsets=[0, 1, 1], symmetry="alternating",
   )
   designer.solve(assert_optimal=True)
   branches = designer.get_subfilters()  # a tuple of different-length arrays
   h = designer.get_impulse_response(0.25)  # total target delay = 2.25
   H = designer.frequency_response([0, 0.3, 0.6], [-0.5, 0, 0.5])

See :ref:`sphx_glr_examples_farrowcomplexity.py` for an error-versus-complexity
example, including a separate validation grid.

``solve(objective_scale=..., constraint_scale=...)`` applies temporary
:ref:`numerical scaling <solver-scaling>` to every objective type and active
constraint equation while preserving reported objective units.

Complex taps
------------

Pass a :class:`~fird.domain.CoefficientDomain` member or its lowercase string
value to ``coefficient_domain``. Use ``CoefficientDomain.COMPLEX`` or ``"complex"``
to optimize continuous or fixed-point complex subfilter taps with sampled
minimax, least-squares, and response-error-bound specifications.
Frequencies may range over :math:`\left[-1,1\right]`; specify both sides when needed.
``get_subfilters()`` and ``get_impulse_response(delay)`` return complex arrays.
``coefficient_components(subfilter, tap)`` returns the real and imaginary Pyomo
expressions in actual coefficient units. For complex designs use that method
instead of ``coefficient(...)``. Ordinary even/odd branch symmetry applies to
both components. Analytic energy specifications, DC/fixed-tap helper constraints, and hardware
costs are not yet supported in this mode.
Use ``Norm.L2`` with :class:`~fird.farrow.FarrowCoefficientObjective` for tap
energy or :class:`~fird.farrow.FarrowCoefficientConstraint` for a radius bound.
Native component bounds use :class:`~fird.bound.FarrowComplexBound`.
SPT digit objectives and budgets support real and imaginary components separately.
The :class:`~fird.bound.FarrowBoundSolver` can compute separate real and imaginary
component intervals; see :doc:`bound`.

Use ``symmetry="conjugate"`` for conjugate symmetry in all branches, or put
``"conjugate"`` in selected entries of the branch-symmetry sequence:

.. math::

   c_{p,L_p-1-n}=\overline{c_{p,n}}.

Real components are even and imaginary components are odd about each branch's
center. An odd-length branch has a real center tap. These are linear constraints
for either continuous or fixed-point components. Different branch centers do
not automatically give conjugate symmetry of the combined impulse response;
align lengths and offsets when that is required. See :ref:`fir-complex-symmetry`
and :ref:`Bruekers' thesis <ref-bruekers2009>` for the symmetry distinctions.

``fractional_bits`` has the same meaning as for real designs: an integer applies
to every branch and a sequence selects precision per branch. Both components of
a complex tap share that branch's grid:

.. math::

   c_{p,n}=2^{-F_p}\left(u_{p,n}+jv_{p,n}\right),\qquad u_{p,n},v_{p,n}\in\mathbb{Z}.

For example, ``coefficient_domain=CoefficientDomain.COMPLEX, fractional_bits=[8, None, 6]``
uses fixed-point components in branches zero and two, and continuous components
in branch one. Grid indices for both components are exposed on ``problem``;
``coefficient_components(...)`` returns scaled physical expressions for custom
component bounds. Precision controls grid spacing, not word length. Sampled
least-squares objectives select SCIP for MIQP models; polygon minimax models
with only linear constraints use HiGHS for MILP. See :doc:`designer` for signed
component word-length bounds and solver details.

``FarrowDesigner.solve(..., log=...)`` supports the same :doc:`solver logging
interface <designer>` as FIR designs and bound solvers: quiet by default,
or progress to stdout, a text stream, or a logger.

Error specifications and objectives
-----------------------------------

See :ref:`convex variable-filter design <ref-farrow2005>` and
:ref:`unequal-order Farrow subfilters <ref-farrow2003>` for related formulations.

Frequency and delay arrays define a Cartesian grid. Desired values, weights,
and error bounds broadcast to ``(len(frequencies), len(delays))``. A 1D array
varies along delay; use ``values[:, None]`` for frequency-dependent data.
Desired values may also be a callable of frequency-column and delay-row arrays,
returning a complex array with the same broadcast rules. The default models
fractional delay; explicit desired values can describe other variable filters.

:class:`~fird.farrow.FarrowMinimaxObjective` minimizes the largest weighted complex error,
:math:`\max_{i,k}W_{i,k}\left|E_{i,k}\right|`, where
:math:`E_{i,k}=\frac{H\left(f_i,\mu_k\right)}{g}-D_{i,k}` and :math:`g` is ``gain``.
The default quadratic method introduces a nonnegative variable :math:`t` and
convex constraints

.. math::

   W_{i,k}^2 \left|E_{i,k}\right|^2 \leq t,\qquad t\geq0.

The reported ``objective_value`` is :math:`\sqrt{t}`, in amplitude units. As with
other squared-error formulations, very small errors may require tighter solver
feasibility tolerances. Supply a configured Pyomo solver to control tolerances,
time limits, and gaps.

The optional ``method="linear"`` uses an inscribed regular polygon. It is
based on :ref:`finite-angle complex-error approximation <ref-complex1987>` and is
conservative: satisfying the polygon guarantees the circular error bound at
each design point. Increasing ``projection_count`` reduces conservatism;
the worst radial factor is :math:`\frac{1}{\cos\left(\frac{\pi}{K}\right)}`, where :math:`K` is ``projection_count``. This formulation is
an LP, or a MILP for integer coefficients.

:class:`~fird.farrow.FarrowMinimaxConstraint` imposes a hard error bound with the same two
methods. Its bounds have amplitude units and apply after weighting. Multiple
instances can describe different bands or delay regions. Convert a minimax
objective into a hard bound with ``objective.to_constraint(bound)``.
The uniform objective returns a uniform constraint whose grid can be edited
independently.

:class:`~fird.farrow.FarrowLeastSquaresObjective` minimizes the sampled sum :math:`\sum_{i,k}W_{i,k}\left|E_{i,k}\right|^2`.
Here energy weights enter once; it is a sum rather than an integral.
:class:`~fird.farrow.FarrowStopbandEnergyObjective` analytically integrates :math:`W\left|\frac{H\left(f,\mu\right)}{g}\right|^2` over
paired frequency bands and a delay interval, with constant weights per band.

Their corresponding hard bounds are
:class:`~fird.farrow.FarrowLeastSquaresConstraint` and
:class:`~fird.farrow.FarrowStopbandEnergyConstraint`. Both accept a finite
nonnegative ``bound`` on the whole weighted sum or integral, in squared-error
or energy units. These bounds are not pointwise amplitude bounds. Convert with
``objective.to_constraint(bound)`` or ``constraint.to_objective()``; grid or band
definitions, targets, and weights are preserved. For example,
``FarrowStopbandEnergyObjective([0.75, 1]).to_constraint(0.001)`` limits analytic
stopband energy while another objective is minimized. Quadratic constraints
select SCIP automatically for both continuous and fixed-point coefficients.

For example::

   from fird.farrow import FarrowStopbandEnergyObjective

   energy = FarrowStopbandEnergyObjective([0.75, 1], (-0.5, 0.5))
   passband = FarrowMinimaxObjective(
       np.linspace(0, 0.3, 25), np.linspace(-0.5, 0.5, 9)
   ).to_constraint(0.08)
   designer = FarrowDesigner(
       [7, 5, 3], energy, [passband, FarrowDCConstraint()],
       tap_offsets=[0, 1, 2], symmetry="alternating",
   )

Sampled response specifications do not guarantee bounds between design
frequencies or delays. Check the optimized filter on an independent, denser
grid. High polynomial orders and narrow bands can also produce ill-conditioned
models; scale the delay parameter sensibly.

Coefficient controls and complexity
-----------------------------------

``fractional_bits`` accepts a single integer, None for continuous coefficients, or a
sequence specifying each branch independently. Fixed-point coefficients are
optimized on their grids, rather than quantized after optimization.
``gain`` scales actual coefficients while normalizing response specifications
by that gain. Bounds and coefficient norms apply to the actual coefficients.

:class:`~fird.bound.FarrowBound` from ``fird.bound``, passed as ``bounds=...``, bounds selected branches using scalars or
one scalar/local-tap array per selected branch, and
:class:`~fird.farrow.FarrowFixedCoefficientConstraint` fixes an individual local tap.
:class:`~fird.farrow.FarrowDCConstraint` requires unity DC gain for every delay through exact
polynomial coefficient identities; its optional gain changes that target.

Use :doc:`FarrowBoundSolver <bound>` to compute individual feasible coefficient
ranges and export them with ``to_bound()`` as reusable per-tap bounds.

.. py:class:: fird.norm.Norm

   Select the coefficient measure for :class:`~fird.farrow.FarrowCoefficientObjective`
   and :class:`~fird.farrow.FarrowCoefficientConstraint`. The members are
   ``L1`` (``"l1"``, the default), ``L2`` (``"l2"``), and ``NONZERO`` (``"nonzero"``).
   ``Norm.L0`` is an alias for ``Norm.NONZERO``; both have the value ``"nonzero"``.

Pass a :class:`~fird.norm.Norm` member or its lowercase string value. Both
classes store the enum member and preserve it when converting between
objectives and constraints::

    from fird import Norm
    from fird.farrow import FarrowCoefficientObjective

    objective = FarrowCoefficientObjective("l2", subfilters=[0, 2])
    assert objective.norm is Norm.L2
    assert objective.to_constraint(2).norm is Norm.L2

:class:`FarrowCoefficientObjective(Norm.L1) <fird.farrow.FarrowCoefficientObjective>` minimizes :math:`\sum_{p,n}\left|c_{p,n}\right|` over selected branches.
:class:`FarrowCoefficientObjective(Norm.NONZERO) <fird.farrow.FarrowCoefficientObjective>` minimizes :math:`\sum_{p,n}\mathbf{1}_{c_{p,n}\ne0}` using
binary indicators. A selected tap needs finite bounds only if it can be either
zero or nonzero. A fixed tap or an interval excluding zero determines the
indicator without a fallback. A mirrored pair shares one indicator but contributes two taps when
active; an unpaired center contributes one. This is not a hardware-specific
multiplier or adder cost. Both objectives support ``subfilters=[...]`` and
``to_constraint(bound)``; the corresponding explicit constraint is
:class:`~fird.farrow.FarrowCoefficientConstraint`. The :math:`\ell_1` objective is a sparsity surrogate,
whereas the nonzero objective counts taps directly.

For complex taps, the nonzero objective and budget accept
``count_mode="combined"`` (default) or ``count_mode="separate"``. The first
counts active local taps; the second counts their nonzero real and imaginary
components. For example, a conjugate pair with both components nonzero
costs two units combined and four separately. Neither mode charges for the
zero imaginary component of a conjugate-symmetric center tap.

:class:`FarrowCoefficientObjective(Norm.L2) <fird.farrow.FarrowCoefficientObjective>`
minimizes :math:`\sum_{p,n}\left|c_{p,n}\right|^2` over selected branches.
This is squared L2 energy of actual physical taps, including gain, both complex
components, and every symmetry copy. Branch offsets and zero padding do not
change the sum. Continuous, fixed-point, and mixed-precision branches are
supported. ``subfilters=[...]`` selects branches for one combined energy sum.
The matching :class:`~fird.farrow.FarrowCoefficientConstraint` uses an L2 radius:
``FarrowCoefficientConstraint(2, Norm.L2)`` caps energy at :math:`4`.
``objective.to_constraint(radius)`` and ``constraint.to_objective()`` preserve
the norm and selected branches. As for :ref:`FIR L2 norms <coefficient-l2>`,
the objective reports energy and the constraint accepts its square root.

:class:`~fird.farrow.FarrowFilterOrderObjective` minimizes subfilter orders.
Use ``aggregation="total"`` for their sum (the default), or
``aggregation="maximum"`` for the largest order. ``subfilters`` optionally
selects branches. Supplied lengths are upper bounds, and selected branches
require finite :class:`~fird.bound.FarrowBound` endpoints for binary links.
For branches without symmetry, order is the last nonzero local tap index.
For symmetric or antisymmetric branches, it is the order after removing equal
outer zero padding, retaining length parity. Zero branches have order zero.
Tap offsets and polynomial order are excluded. Returned arrays retain their
supplied lengths and delays. Both aggregation options use linear constraints
with binary nonzero indicators; add response constraints to specify performance.
Use :class:`FarrowFilterOrderConstraint(12) <fird.farrow.FarrowFilterOrderConstraint>`
to limit the sum of subfilter orders to 12 while optimizing another objective.
Its optional ``subfilters`` selects branches; ``aggregation="maximum"`` instead
limits each selected branch to order 12. The constraint uses the same order
definitions and finite coefficient bounds as the objective. Calling
:meth:`~fird.farrow.FarrowFilterOrderObjective.to_constraint` preserves the
objective's aggregation and branch selection.

:class:`~fird.farrow.FarrowComplexityObjective` and
:class:`~fird.farrow.FarrowComplexityConstraint` combine CSD multiplier adders,
structural adders, and registers over selected branches. Both accept
``adder_weight=1``, ``register_weight=1``, and optional ``subfilters``.
For example, ``FarrowComplexityConstraint(30, register_weight=0.25)`` limits
:math:`\sum_p A_p+\frac{1}{4}\sum_p N_p\leq30`.
Symmetric and antisymmetric branches use the folded hardware model of
:class:`~fird.objective.ComplexityObjective`; branches without symmetry use
all local taps independently with no pre-adders. Zero branches cost zero.
Branches use separate delay lines. Registers are summed branch orders using the conventions of
:class:`~fird.farrow.FarrowFilterOrderObjective`. Tap offsets, interbranch
combining adders, delay-parameter multipliers, and pipeline registers are
excluded. Positive adder weight requires fixed-point precision, supporting
mixed fractional-bit counts; finite coefficient bounds are required on
selected branches. Zero register weight omits order variables and their
constraints, unless another component requires them. Zero adder weight omits
CSD variables and permits continuous branches. Objective/constraint conversion
preserves weights and selection.

.. warning::

   With zero adder weight and positive register weight,
   :class:`~fird.farrow.FarrowComplexityObjective` minimizes a positive multiple
   of total subfilter order. Prefer
   :class:`~fird.farrow.FarrowFilterOrderObjective` with ``aggregation="total"``
   and the same ``subfilters`` selection. Constructing a register-only
   complexity objective emits a ``UserWarning``.

SCIP is selected for quadratic constraints and mixed-integer quadratic
objectives. HiGHS is selected for LP, MILP, and continuous QP designs. Both are
installed with fird. An explicit solver overrides this selection. SCIP
instances created by the designer are quiet to avoid native output-capture
problems on Windows; pass a configured solver instance to change logging.

The public ``problem`` exposes the Pyomo model for application-specific
extensions. ``problem.coefficients[p,n]`` is an integer grid index when the
branch has fractional bits. ``designer.coefficient(p,n)`` returns the physical
coefficient expression and should normally be used in custom constraints.
Farrow objectives and constraints are separate from single-FIR specifications.

Signed-power-of-two terms
-------------------------

:class:`FarrowSPTTermObjective(subfilters=None) <fird.farrow.FarrowSPTTermObjective>` minimizes the nonzero CSD digits of
selected local taps, counting symmetry copies separately. Every selected branch
requires fixed-point precision and finite bounds on unfixed taps; unselected
branches can remain continuous and unbounded. Mixed precisions are supported: :math:`c_{p,n}=2^{-F_p}q_{p,n}` with :math:`q_{p,n}\in\mathbb{Z}`.

:class:`~fird.farrow.FarrowSPTTermConstraint` limits total and/or per-tap counts. Per-tap limits accept a
scalar for all selected taps, or a sequence with one scalar/local-tap array per
selected branch, in selection order. For example::

    from fird.bound import FarrowBound
    from fird.farrow import (
        FarrowDesigner, FarrowMinimaxConstraint,
        FarrowSPTTermObjective, FarrowSPTTermConstraint,
    )

    designer = FarrowDesigner(
        [5, 3], FarrowSPTTermObjective(),
        [
            FarrowMinimaxConstraint([0, 0.3, 0.6], [-0.5, 0, 0.5], 0.2),
            FarrowSPTTermConstraint(
                max_terms=12, per_coefficient_terms=[2, [1, 2, 1]]
            ),
        ],
        bounds=FarrowBound(lower=-2, upper=2), fractional_bits=[8, 7],
    )

Objective-to-constraint conversion preserves the branch selection. Nonzero
signed digits are nonadjacent. Bounds and per-tap budgets use the same
possible-value statistics as FIR designs to tighten intervals and fix taps.

For complex branches, ``component="both"`` adds real and imaginary digit counts;
``"real"`` and ``"imag"`` select one part. A per-tap limit applies independently
to each selected component. Conversions preserve both the branch selection and
the component selector. Use :class:`~fird.bound.FarrowComplexBound` for finite
component intervals, including bounds exported by
:class:`~fird.bound.FarrowBoundSolver`. See :ref:`complex-spt` for the shared
component formulation and its distinction from complex hardware costs.

API
---

.. automodule:: fird.farrow

Designer
^^^^^^^^

.. autoclass:: fird.farrow.FarrowDesigner
   :members:

Objectives
^^^^^^^^^^

.. inheritance-diagram:: fird.farrow.FarrowMinimaxObjective
   fird.farrow.FarrowLeastSquaresObjective
   fird.farrow.FarrowStopbandEnergyObjective
   fird.farrow.FarrowCoefficientObjective
   fird.farrow.FarrowFilterOrderObjective
   fird.farrow.FarrowComplexityObjective
   fird.farrow.FarrowSPTTermObjective
   :parts: 1
   :top-classes: fird.farrow.FarrowObjective

.. autoclass:: fird.farrow.FarrowObjective
   :members:
   :show-inheritance:

.. autoclass:: fird.farrow.FarrowUniformMinimaxObjective
   :show-inheritance:

.. autoclass:: fird.farrow.FarrowMinimaxObjective
   :members:
   :show-inheritance:

.. autoclass:: fird.farrow.FarrowLeastSquaresObjective
   :members:
   :show-inheritance:

.. autoclass:: fird.farrow.FarrowStopbandEnergyObjective
   :members:
   :show-inheritance:

.. autoclass:: fird.farrow.FarrowCoefficientObjective
   :members:
   :show-inheritance:

.. autoclass:: fird.farrow.FarrowFilterOrderObjective
   :members:
   :show-inheritance:

.. autoclass:: fird.farrow.FarrowComplexityObjective
   :members:
   :show-inheritance:

.. autoclass:: fird.farrow.FarrowSPTTermObjective
   :members:
   :show-inheritance:

Constraints
^^^^^^^^^^^

.. inheritance-diagram:: fird.farrow.FarrowMinimaxConstraint
   fird.farrow.FarrowLeastSquaresConstraint
   fird.farrow.FarrowStopbandEnergyConstraint
   fird.farrow.FarrowFixedCoefficientConstraint
   fird.farrow.FarrowDCConstraint
   fird.farrow.FarrowCoefficientConstraint
   fird.farrow.FarrowFilterOrderConstraint
   fird.farrow.FarrowComplexityConstraint
   fird.farrow.FarrowSPTTermConstraint
   :parts: 1
   :top-classes: fird.farrow.FarrowConstraint

.. autoclass:: fird.farrow.FarrowConstraint
   :members:
   :show-inheritance:

.. autoclass:: fird.farrow.FarrowUniformMinimaxConstraint
   :show-inheritance:

.. autoclass:: fird.farrow.FarrowMinimaxConstraint
   :members:
   :show-inheritance:

.. autoclass:: fird.farrow.FarrowLeastSquaresConstraint
   :members:
   :show-inheritance:

.. autoclass:: fird.farrow.FarrowStopbandEnergyConstraint
   :members:
   :show-inheritance:

.. autoclass:: fird.farrow.FarrowFixedCoefficientConstraint
   :members:
   :show-inheritance:

.. autoclass:: fird.farrow.FarrowDCConstraint
   :members:
   :show-inheritance:

.. autoclass:: fird.farrow.FarrowCoefficientConstraint
   :members:
   :show-inheritance:

.. autoclass:: fird.farrow.FarrowFilterOrderConstraint
   :members:
   :show-inheritance:

.. autoclass:: fird.farrow.FarrowComplexityConstraint
   :members:
   :show-inheritance:

.. autoclass:: fird.farrow.FarrowSPTTermConstraint
   :members:
   :show-inheritance:
