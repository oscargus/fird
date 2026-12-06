Farrow filter design
====================

``FarrowDesigner`` jointly optimizes all subfilters in

.. math::

   H(f,\mu)=\sum_{p=0}^{P}\mu^p
     \sum_{n=0}^{L_p-1} c_{p,n}\exp(-j\pi f(n+o_p)).

Frequency is normalized to Nyquist, and delays are in samples. ``lengths``
specifies the number of taps in each branch, so the polynomial order is
``len(lengths)-1``. Branches may have different lengths and parity.
``tap_offsets`` specifies integer starting positions on the physical tap axis.
The default offsets are zero, meaning left alignment. For example, lengths
``[9, 7, 5]`` with offsets ``[0, 1, 2]`` share a center at sample four.

The default desired response is ``exp(-1j*pi*f*(base_delay + mu))``. The
default ``base_delay`` is half the largest occupied tap index. Thus the delay
grid supplies the variable part, not the complete filter delay. Symmetry is
optional; ``symmetry="alternating"`` imposes even/odd symmetry on even/odd
polynomial branches, respectively. Centers are determined by lengths and
offsets, so choosing physically aligned centers is the caller's responsibility.

Basic use
---------

.. code-block:: python

   import numpy as np
   import pyomo.environ as pyo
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
   pyo.assert_optimal_termination(designer.solve())
   branches = designer.get_subfilters()  # a tuple of different-length arrays
   h = designer.get_impulse_response(0.25)  # total target delay = 2.25
   H = designer.frequency_response([0, 0.3, 0.6], [-0.5, 0, 0.5])

See :ref:`sphx_glr_examples_farrowcomplexity.py` for an error-versus-complexity
example, including a separate validation grid.

Error specifications and objectives
-----------------------------------

Frequency and delay arrays define a Cartesian grid. Desired values, weights,
and error bounds broadcast to ``(len(frequencies), len(delays))``. A 1D array
varies along delay; use ``values[:, None]`` for frequency-dependent data.
Desired values may also be a callable of frequency-column and delay-row arrays,
returning a complex array with the same broadcast rules. The default models
fractional delay; explicit desired values can describe other variable filters.

``FarrowMinimaxObjective`` minimizes the largest weighted complex error,
``max(W * abs(H-D))``. The default quadratic method introduces a nonnegative
variable ``t`` and the convex constraints ``W**2 * abs(H-D)**2 <= t``.
The reported ``objective_value`` is ``sqrt(t)``, in amplitude units. As with
other squared-error formulations, very small errors may require tighter solver
feasibility tolerances. Supply a configured Pyomo solver to control tolerances,
time limits, and gaps.

The optional ``method="linear"`` uses an inscribed regular polygon. It is
conservative: satisfying the polygon guarantees the circular error bound at
each design point. Increasing ``projection_count`` reduces conservatism;
the worst radial factor is ``1/cos(pi/projection_count)``. This formulation is
an LP, or a MILP for integer coefficients.

``FarrowResponseConstraint`` imposes a hard error bound with the same two
methods. Its bounds have amplitude units and apply after weighting. Multiple
instances can describe different bands or delay regions. Convert a minimax
objective into a hard bound with ``objective.to_constraint(bound)``.

``FarrowLeastSquaresObjective`` minimizes the sampled sum ``sum(W*abs(H-D)**2)``.
Here energy weights enter once; it is a sum rather than an integral.
``FarrowStopbandEnergyObjective`` analytically integrates ``W*abs(H)**2`` over
paired frequency bands and a delay interval, with constant weights per band.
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

``fractional_bits`` accepts a single integer, None for real coefficients, or a
sequence specifying each branch independently. Fixed-point coefficients are
optimized on their grids, rather than quantized after optimization.
``gain`` scales actual coefficients while normalizing response specifications
by that gain. Bounds and coefficient norms apply to the actual coefficients.

``FarrowBound`` from ``fird.bound``, passed as ``bounds=...``, bounds selected branches using scalars or
one scalar/local-tap array per selected branch, and
``FarrowFixedCoefficientConstraint`` fixes an individual local tap.
``FarrowDCConstraint`` requires unity DC gain for every delay through exact
polynomial coefficient identities; its optional gain changes that target.

Use :doc:`FarrowBoundSolver <bound>` to compute individual feasible coefficient
ranges and export them with ``to_bound()`` as reusable per-tap bounds.

``FarrowCoefficientObjective("l1")`` minimizes the sum of absolute coefficients.
``FarrowCoefficientObjective("nonzero")`` minimizes nonzero tap count using
binary indicators. The latter requires finite coefficient bounds on the selected
branches. It counts symmetric copies separately, so it is not a hardware-specific
multiplier or adder cost. Both objectives support ``subfilters=[...]`` and
``to_constraint(bound)``; the corresponding explicit constraint is
``FarrowCoefficientNormConstraint``. The L1 objective is a sparsity surrogate,
whereas the nonzero objective counts taps directly.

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

API
---

.. automodule:: fird.farrow
   :members:
   :exclude-members: ABC, abstractmethod, OptSolver
   :show-inheritance:

Signed-power-of-two terms
-------------------------

``FarrowSPTTermObjective(subfilters=None)`` minimizes the nonzero CSD digits of
selected local taps, counting symmetry copies separately. Every selected branch
requires fixed-point precision and finite bounds on unfixed taps; unselected
branches can remain continuous and unbounded. Mixed precisions are supported.

``FarrowSPTTermConstraint(max_terms=None, per_coefficient_terms=None,
subfilters=None)`` limits total and/or per-tap counts. Per-tap limits accept a
scalar for all selected taps, or a sequence with one scalar/local-tap array per
selected branch, in selection order. For example::

    from fird.bound import FarrowBound
    from fird.farrow import (
        FarrowDesigner, FarrowResponseConstraint,
        FarrowSPTTermObjective, FarrowSPTTermConstraint,
    )

    designer = FarrowDesigner(
        [5, 3], FarrowSPTTermObjective(),
        [
            FarrowResponseConstraint([0, 0.3, 0.6], [-0.5, 0, 0.5], 0.2),
            FarrowSPTTermConstraint(
                max_terms=12, per_coefficient_terms=[2, [1, 2, 1]]
            ),
        ],
        bounds=FarrowBound(lower=-2, upper=2), fractional_bits=[8, 7],
    )

Objective-to-constraint conversion preserves the branch selection. Nonzero
signed digits are nonadjacent. Bounds and per-tap budgets use the same
possible-value statistics as FIR designs to tighten intervals and fix taps.
