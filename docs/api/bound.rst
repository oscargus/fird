Coefficient bounds
==================

Bound solvers find the feasible range of each coefficient by minimizing
and maximizing it separately while preserving the design constraints and
variable domains.

**FIR filters and coefficient banks**

* :class:`~fird.bound.BoundSolver` bounds each independent coefficient of
  a single FIR filter, counting symmetry pairs once.
* :class:`~fird.joint.JointFIRBoundSolver` bounds each independent bank
  coefficient under the combined constraints of all filter views.

**Farrow and fast FIR branches**

* :class:`~fird.bound.FarrowBoundSolver` bounds every local tap in each
  Farrow branch, including symmetry copies.
* :class:`~fird.fastfir.FastFIRBoundSolver` bounds the implemented branch
  taps of a fast parallel FIR using a solved real fixed-point prototype.

:class:`~fird.bound.BoundSolver` and :class:`~fird.bound.FarrowBoundSolver`
take the same constructor arguments as :class:`~fird.designer.FIRDesigner`
and :class:`~fird.farrow.FarrowDesigner`, respectively, except for ``objective``.
This includes gain, fixed-point precision, symmetry, and the relevant FIR
cascade/period or Farrow branch layout settings.

``solve(objective_scale=..., constraint_scale=...)`` supports temporary
:ref:`numerical scaling <solver-scaling>` for FIR, Farrow, and joint FIR
coefficient endpoints. Exported bounds retain physical coefficient units;
raw solver objective bounds use scaled units.

Their ``solve(..., log=...)`` methods use the common :doc:`solver logging
interface <designer>`: quiet by default, or output to stdout, a text stream,
or a logger. Enabled output includes a label for each endpoint solve.

:class:`Bound(lower=..., upper=...) <fird.bound.Bound>` accepts scalars or arrays in physical
coefficient units. FIR designers apply these directly as variable bounds,
rounding fixed-point endpoints inwards. NaN, infinity, and omitted endpoints
leave that side unbounded. Bounds excluding zero fix the corresponding sparsity
indicator to one; zero intervals fix it to zero. Other sparsity links use each
finite endpoint, falling back to ``bigM`` only for unbounded sides. This also
applies to the nonzero-count objective. Independent coefficients are counted
once, including symmetry-related copies.

For a physical interval :math:`\left[l_i,u_i\right]` and :math:`F` fractional bits,
write :math:`c_i=2^{-F}q_i` with :math:`q_i\in\mathbb{Z}`. Native integer
bounds are

.. math::

   L_i=\left\lceil2^F l_i\right\rceil,\qquad U_i=\left\lfloor2^F u_i\right\rfloor,
   \qquad L_i\leq q_i\leq U_i.

There are :math:`N_i=\max\left(0,U_i-L_i+1\right)` grid values before applying an SPT
limit. If :math:`N_i=1`, the coefficient is fixed to :math:`L_i2^{-F}`.
A sign-definite interval, :math:`l_i>0` or :math:`u_i<0`, forces the sparsity
indicator to one. The interval :math:`\left[0,0\right]` forces it to zero. For an indicator
:math:`z_i\in\left\{0,1\right\}`, the linking bounds are
:math:`L_i z_i\leq q_i\leq U_i z_i`. FIR and joint designs use ``bigM`` only
for a missing endpoint when the tap can be either zero or nonzero. A fixed
tap or a bound that rules out zero needs no fallback, and a finite endpoint
is never clipped to ``bigM``. This also applies to coefficient endpoint solves.
Farrow uses branch-specific precision :math:`F_p` and requires both endpoints
when the nonzero indicator cannot be determined; it does not invent a limit.

Fixed-point intervals containing only one grid value fix that coefficient.
The utility ``fird.util.coefficient_value_statistics`` reports grid-value
counts, signs, extrema, and optional SPT-limited counts. See
:ref:`sphx_glr_examples_minimumsptdesign.py` for visualizing these statistics.

:meth:`~fird.bound.Bound.plot_values` scatters the candidate values at each tap,
with the same ``whole`` and ``num_coefficients`` options as
:meth:`~fird.bound.Bound.plot`. Supply the final design's ``fractional_bits``
explicitly and optionally limit ``max_spt_terms``. Both endpoints must be finite
at every plotted tap after symmetry is applied. ``max_points`` limits the total
number of dots, including mirrored taps, to 100000 by default; oversized sets
raise :class:`ValueError` before enumeration. For example::

    coefficient_bounds.plot(ax, whole=False, color="0.8")
    points = coefficient_bounds.plot_values(
        ax, whole=False, fractional_bits=8, max_spt_terms=2, s=12, color="C0"
    )

The returned :class:`~matplotlib.collections.PathCollection` supports further
styling. Empty candidate sets add no dots. These candidates describe individual
coefficient intervals; arbitrary combinations may violate response constraints.
For :class:`~fird.bound.ComplexBound`, call ``real.plot_values(...)`` and
``imag.plot_values(...)`` on the component bounds separately.

:meth:`~fird.bound.Bound.plot_digit_options` summarizes the same candidates in
a matrix of coefficients and physical digit weights. A ring marks a forced
canonical signed digit (including zero); blank rows have no candidates.
Use the component bounds separately for complex taps.
Numbered arrows appear above linked markers. Within a row and group number,
matching arrows switch together and opposite arrows switch oppositely.
Group numbers start over for each coefficient;
they never imply a relation between taps or between real and imaginary parts.
The designers enforce these relations on the sign indicators by default,
using the local integer bounds and applicable SPT term limit. Set
``digit_correlations=False`` on the designer to disable the extra fixings and
equalities, or on the plot to hide the labels without hiding forced rings.

For adaptive-gain FIR designs, use ``unity_gain=False`` with the same ``gain``
and ``fractional_bits`` in both :class:`~fird.bound.BoundSolver` and the final
designer. Each endpoint solve then ranges over the shared gain multiplier
:math:`s\in\left[\frac{2}{3},\frac{4}{3}\right]`. Feed these actual coefficient endpoints directly to
``coefficient_value_statistics``; do not divide them by the nominal or adapted
gain before counting CSD/SPT values. Bounds computed at fixed gain can exclude
adaptive solutions. Interval statistics count candidate grid values and do
not encode correlations with other coefficients or the shared gain; retain
the original constraints in the final design.

FIR example::

    from fird.bound import BoundSolver
    from fird.constraint import PiecewiseLinearConstraint

    specification = PiecewiseLinearConstraint(
        [0, 0.25, 0.55, 1], [1, 1, 0, 0], [0.08, 0.08], points=101
    )
    bound_solver = BoundSolver(10, specification)
    results = bound_solver.solve()
    lower, upper = bound_solver.get_bounds()
    coefficient_bounds = bound_solver.to_bound()

The arrays contain the independent coefficients in center-out order, matching
:class:`~fird.bound.Bound`. Pass the exported object to :class:`FIRDesigner(..., bounds=coefficient_bounds) <fird.designer.FIRDesigner>`.
The antisymmetric center, when present, is
included with a zero interval. See
:ref:`sphx_glr_examples_coefficientbounds.py` for a plot and reuse in a design.

Complex component bounds
------------------------

Both bound solvers accept a :class:`~fird.domain.CoefficientDomain` member or
its lowercase string value. For ``CoefficientDomain.COMPLEX``, they minimize
and maximize each component separately, for continuous or fixed-point taps:

.. math::

   l_n^{\left(R\right)}=\min\operatorname{Re}h_n,\quad
   u_n^{\left(R\right)}=\max\operatorname{Re}h_n,\quad
   l_n^{\left(I\right)}=\min\operatorname{Im}h_n,\quad
   u_n^{\left(I\right)}=\max\operatorname{Im}h_n.

For example:

.. code-block:: python

    from fird import CoefficientDomain
    from fird.bound import BoundSolver
    from fird.constraint import ResponseErrorConstraint

    bound_solver = BoundSolver(
        0,
        ResponseErrorConstraint([0], 0.25 - 0.5j, 0.3),
        coefficient_domain=CoefficientDomain.COMPLEX, fractional_bits=3, gain=2,
    )
    results = bound_solver.solve()
    real_lower, real_upper = bound_solver.get_bounds(component="real")
    imag_lower, imag_upper = bound_solver.get_bounds(component="imag")

Complex designs require an explicit ``component`` argument to ``get_bounds``;
omitting it raises ``ValueError``. Existing real designs retain the no-argument
call, or may select ``component="real"`` explicitly. Selecting an imaginary
component in a real design is an error. Returned arrays are copies.

FIR results use independent causal tap order for ``symmetry="none"`` and
center-out order for ``"even"``, ``"odd"``, or ``"conjugate"``. Both component
symmetries and fixed zero centers remain enforced throughout endpoint solves.
Farrow results are tuples of arrays in branch and local-tap order, including
symmetry copies, and preserve unequal lengths and mixed branch precisions.
Offsets do not add padded entries. See :ref:`fir-complex-symmetry` for the
distinction between ordinary and conjugate symmetry.

For FIR, there are four endpoint solves per represented complex tap, including
fixed components. For Farrow, only the first tap of each mirrored pair needs
optimization: an even mirror copies its interval, and an odd mirror maps
:math:`\left[l,u\right]` to :math:`\left[-u,-l\right]`. An antisymmetric
center has zero bounds without an endpoint solve. If every component is such
a center, one minimum/maximum pair is retained to check feasibility.
The ``results`` list contains all solved real-component minimum/maximum
pairs first, followed by all imaginary-component pairs in the same tap order.
Every endpoint uses the same feasible set; a failure clears the complete bounds,
so neither component can be read from an incomplete solve. Values are physical
coefficients, including gain and fixed-point scaling.

The resulting intervals describe a component box, not a magnitude disk, and
do not preserve correlations between taps or components. Retain the original
response constraints when reusing them. ``to_bound()`` exports both components
through :class:`~fird.bound.ComplexBound` or
:class:`~fird.bound.FarrowComplexBound`, suitable for the corresponding complex
designer's ``bounds`` argument. Padding is applied to both component intervals.
Unsymmetric real FIR endpoints
can also be computed, but cannot be exported as a symmetric :class:`~fird.bound.Bound` object.

For manual component intervals, use two real bound objects:

.. code-block:: python

    from fird.bound import Bound, ComplexBound

    component_bounds = ComplexBound(
        real=Bound(lower=-1, upper=0.75),
        imag=Bound(lower=-0.5, upper=0.5),
    )

``FarrowComplexBound(real=FarrowBound(...), imag=FarrowBound(...))`` uses
branch-local bounds and independent branch selections for the two components.
Omitting one component leaves it unbounded. Both components use the designer's
fractional precision (per branch for Farrow); endpoints round inwards to the
grid and singleton intervals fix variables. Complex bound containers require
complex designers; passing real-only bounds to a complex designer is rejected
rather than applying them silently to only one component. FIR component arrays
use the independent tap order described above. For conjugate symmetry,
:meth:`~fird.bound.BoundSolver.to_bound` records even symmetry for the real
component and odd symmetry for the imaginary component.

Plotting FIR bounds
-------------------

:meth:`~fird.bound.Bound.plot` draws intervals and endpoint markers on a
:class:`~matplotlib.axes.Axes`. Use ``whole=True`` (the default) for the full
impulse response, or ``whole=False`` for independent coefficients in
center-out order. For example::

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2)
    coefficient_bounds.plot(axes[0], whole=False)
    coefficient_bounds.plot(axes[1], whole=True)

:class:`~fird.bound.Bound` stores ``odd_length`` and ``symmetry`` metadata.
Manual bounds default to an odd number of taps with even symmetry. Set
``odd_length=False`` for an even tap count and ``symmetry="odd"`` for
antisymmetry. With ``symmetry="none"``, both plot modes show all taps in
causal order without mirroring. :meth:`~fird.bound.BoundSolver.to_bound` records the solver's
actual settings. Antisymmetric intervals are mirrored with swapped, negated
endpoints; an odd-length antisymmetric center is shown at zero.

Array bounds determine the number of independent coefficients. For scalar
bounds, specify it with ``num_coefficients`` when plotting. One-sided bounds
show their finite endpoints; unbounded endpoints are omitted. Plotting uses
physical coefficient values and leaves axes labels to the caller.

Farrow bounds
-------------

Farrow example::

    from fird.bound import FarrowBound, FarrowBoundSolver
    from fird.farrow import (
        FarrowDCConstraint,
        FarrowMinimaxConstraint,
    )

    bound_solver = FarrowBoundSolver(
        [5, 3, 3],
        [
            FarrowDCConstraint(),
            FarrowMinimaxConstraint([0, 0.3, 0.6], [-0.5, 0, 0.5], 0.25),
        ],
        bounds=FarrowBound(lower=-2, upper=2),
        tap_offsets=[0, 1, 1], symmetry="alternating",
    )
    results = bound_solver.solve()
    lower, upper = bound_solver.get_bounds()
    coefficient_bounds = bound_solver.to_bound()

Each Farrow result is a tuple of arrays, in polynomial branch order and then
local tap order. Unequal branch lengths are preserved; leading/trailing offset
padding is not included. The exported :class:`~fird.bound.FarrowBound`
contains per-tap bounds for every branch, including symmetric copies. Pass it
to :class:`FarrowDesigner(..., bounds=coefficient_bounds) <fird.farrow.FarrowDesigner>`. To supply bounds manually,
:class:`FarrowBound(lower=..., upper=..., subfilters=...) <fird.bound.FarrowBound>` accepts scalars or one
scalar/local-tap array per selected branch. Endpoints are optional; NaN and
infinite entries leave that side unbounded. Nonzero complexity requires finite
bounds on every selected tap. Indicators are fixed to one for intervals
excluding zero and to zero for zero intervals. Farrow counts local taps,
including symmetric copies.

Plotting Farrow bounds
^^^^^^^^^^^^^^^^^^^^^^

:meth:`~fird.bound.FarrowBound.plot` shows each subfilter in a different color,
with default legend labels identifying its polynomial branch. A small
configurable x-offset separates overlapping intervals::

    fig, ax = plt.subplots()
    coefficient_bounds.plot(ax, x_offset=0.2, linewidth=3)
    ax.set(xlabel="Physical tap index", ylabel="Coefficient value")
    ax.legend()

``x_offset`` is the spacing between successive selected branches, centered on
each physical tap. Set it to zero to align intervals exactly. The displacement
is visual; physical offsets come from ``tap_offsets``, which
:meth:`~fird.bound.FarrowBoundSolver.to_bound` preserves automatically.
Override them with ``plot(..., tap_offsets=[...])``; zeros show local-tap
alignment. All local taps, including symmetric copies, are plotted.

Array endpoints determine unequal branch lengths. For scalar branch bounds,
provide ``lengths=[...]`` to the plot method. Lengths, physical offsets, and
endpoint entries follow ``subfilters`` selection order. Unbounded endpoints
are omitted, and one-sided intervals show their finite endpoints.

See :ref:`sphx_glr_examples_farrowcoefficientbounds.py` for aligned and
separated views of solved bounds for unequal-length branches.

Solving and exporting
---------------------

Both bound solvers return physical, unnormalized coefficient values, including for
fixed-point designs. Gain and precision must match when reusing the exported
bounds. Keep the original constraints as well: independently attained
endpoints do not describe the correlations between coefficients, so arbitrary
points in the coefficient box need not satisfy the original specification.
Sampled response constraints still apply only at the design samples.

``solve()`` performs two solves per optimized coefficient component and returns the results in
minimum/maximum order. Linear models, including MILP, select HiGHS; quadratic
constraints select SCIP. Pass a solver name or configured Pyomo solver to
override this choice. Every solve must terminate optimally. Infeasibility,
unbounded endpoints, time limits, and other failures raise ``RuntimeError``;
incomplete bounds cannot be exported. A new solve clears previously computed
bounds. Solver results collected so far remain available in ``results``.

Bounds are numerical and depend on solver tolerances. Where available, the
solver's global bounds are used in the enclosing direction rather than relying
only on the incumbent. ``to_bound(padding=1e-7)`` additionally expands
each endpoint by an absolute amount in physical coefficient units. Adjust
padding to your solver tolerances and scale, or set it to zero for raw bounds.

API
---

.. automodule:: fird.bound

BoundSolvers
^^^^^^^^^^^^

.. autoclass:: fird.bound.BoundSolver
   :members:
   :inherited-members:
   :show-inheritance:

.. autoclass:: fird.bound.FarrowBoundSolver
   :members:
   :inherited-members:
   :show-inheritance:

Bounds
^^^^^^

.. autoclass:: fird.bound.Bound
   :members:
   :inherited-members:
   :show-inheritance:

.. autoclass:: fird.bound.ComplexBound
   :members:
   :inherited-members:
   :show-inheritance:

.. autoclass:: fird.bound.FarrowBound
   :members:
   :inherited-members:
   :show-inheritance:

.. autoclass:: fird.bound.FarrowComplexBound
   :members:
   :inherited-members:
   :show-inheritance:
