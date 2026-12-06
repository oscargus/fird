Coefficient bounds
==================

``BoundSolver`` and ``FarrowBoundSolver`` find the feasible range of every coefficient
by minimizing and maximizing it separately, keeping all constraints and
variable domains unchanged. They take the same constructor arguments as
``FIRDesigner`` and ``FarrowDesigner``, respectively, except for ``objective``.
This includes gain, fixed-point precision, symmetry, and the relevant FIR
cascade/period or Farrow branch layout settings.

``Bound(lower=..., upper=...)`` accepts scalars or arrays in physical
coefficient units. FIR designers apply these directly as variable bounds,
rounding fixed-point endpoints inwards. NaN, infinity, and omitted endpoints
leave that side unbounded. Bounds excluding zero fix the corresponding sparsity
indicator to one; zero intervals fix it to zero. Other sparsity links use each
finite endpoint, falling back to ``bigM`` only for unbounded sides. This also
applies to the nonzero-count objective. Independent coefficients are counted
once, including symmetry-related copies.

Fixed-point intervals containing only one grid value fix that coefficient.
The utility ``fird.util.coefficient_value_statistics`` reports grid-value
counts, signs, extrema, and optional SPT-limited counts. See
:ref:`sphx_glr_examples_minimumsptdesign.py` for visualizing these statistics.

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
``Bound``. Pass the exported object to ``FIRDesigner(..., bounds=coefficient_bounds)``.
The antisymmetric center, when present, is
included with a zero interval. See
:ref:`sphx_glr_examples_coefficientbounds.py` for a plot and reuse in a design.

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
padding is not included. The exported ``FarrowBound``
contains per-tap bounds for every branch, including symmetric copies. Pass it
to ``FarrowDesigner(..., bounds=coefficient_bounds)``. To supply bounds manually,
``FarrowBound(lower=..., upper=..., subfilters=...)`` accepts scalars or one
scalar/local-tap array per selected branch. Endpoints are optional; NaN and
infinite entries leave that side unbounded. Nonzero complexity requires finite
bounds on every selected tap. Indicators are fixed to one for intervals
excluding zero and to zero for zero intervals. Farrow counts local taps,
including symmetric copies.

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
   :exclude-members: OptSolver
   :inherited-members:
   :show-inheritance:
