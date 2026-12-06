Coefficient bounds
==================

:class:`~fird.bound.BoundSolver` and :class:`~fird.bound.FarrowBoundSolver` find the feasible range of every coefficient
by minimizing and maximizing it separately, keeping all constraints and
variable domains unchanged. They take the same constructor arguments as
:class:`~fird.designer.FIRDesigner` and :class:`~fird.farrow.FarrowDesigner`, respectively, except for ``objective``.
This includes gain, fixed-point precision, symmetry, and the relevant FIR
cascade/period or Farrow branch layout settings.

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
:math:`L_i z_i\leq q_i\leq U_i z_i`; unbounded sides use the fallback ``bigM``.
Farrow uses the same formulas with branch-specific precision :math:`F_p`.

Fixed-point intervals containing only one grid value fix that coefficient.
The utility ``fird.util.coefficient_value_statistics`` reports grid-value
counts, signs, extrema, and optional SPT-limited counts. See
:ref:`sphx_glr_examples_minimumsptdesign.py` for visualizing these statistics.

For adaptive-gain FIR designs, use ``unity_gain=False`` with the same ``gain``
and ``fractional_bits`` in both :class:`~fird.bound.BoundSolver` and the final
designer. Each endpoint solve then ranges over the shared gain multiplier
:math:`s\in[2/3,4/3]`. Feed these actual coefficient endpoints directly to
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

:class:`~fird.bound.Bound` stores ``odd_length`` and ``even_symmetry`` metadata.
Manual bounds default to an odd number of taps with even symmetry. Set
``odd_length=False`` for an even tap count, and ``even_symmetry=False`` for
antisymmetry. :meth:`~fird.bound.BoundSolver.to_bound` records the solver's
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
        FarrowResponseConstraint,
    )

    bound_solver = FarrowBoundSolver(
        [5, 3, 3],
        [
            FarrowDCConstraint(),
            FarrowResponseConstraint([0, 0.3, 0.6], [-0.5, 0, 0.5], 0.25),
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

``solve()`` performs two solves per coefficient and returns the results in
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

.. automodule:: fird.bound
   :members:
   :exclude-members: OptSolver, coefficient_value_statistics
   :inherited-members:
   :show-inheritance:
