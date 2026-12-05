Coefficient bounds
==================

``Bounder`` and ``FarrowBounder`` find the feasible range of every coefficient
by minimizing and maximizing it separately, keeping all constraints and
variable domains unchanged. They take the same constructor arguments as
``FIRDesigner`` and ``FarrowDesigner``, respectively, except for ``objective``.
This includes gain, fixed-point precision, symmetry, and the relevant FIR
cascade/period or Farrow branch layout settings.

FIR example::

    from fird.bounder import Bounder
    from fird.constraint import PiecewiseLinearConstraint

    specification = PiecewiseLinearConstraint(
        [0, 0.25, 0.55, 1], [1, 1, 0, 0], [0.08, 0.08], points=101
    )
    bounder = Bounder(10, specification)
    results = bounder.solve()
    lower, upper = bounder.get_bounds()
    coefficient_bounds = bounder.to_constraint()

The arrays contain the independent coefficients in center-out order, matching
``CoefficientBoundConstraint``. The antisymmetric center, when present, is
included with a zero interval. See
:ref:`sphx_glr_examples_coefficientbounds.py` for a plot and reuse in a design.

Farrow example::

    from fird.bounder import FarrowBounder
    from fird.farrow import (
        FarrowCoefficientBoundConstraint,
        FarrowDCConstraint,
        FarrowResponseConstraint,
    )

    bounder = FarrowBounder(
        [5, 3, 3],
        [
            FarrowCoefficientBoundConstraint(-2, 2),
            FarrowDCConstraint(),
            FarrowResponseConstraint([0, 0.3, 0.6], [-0.5, 0, 0.5], 0.25),
        ],
        tap_offsets=[0, 1, 1], symmetry="alternating",
    )
    results = bounder.solve()
    lower, upper = bounder.get_bounds()
    coefficient_bounds = bounder.to_constraint()

Each Farrow result is a tuple of arrays, in polynomial branch order and then
local tap order. Unequal branch lengths are preserved; leading/trailing offset
padding is not included. The exported ``FarrowCoefficientBoundConstraint``
contains per-tap bounds for every branch, including symmetric copies.

Both bounders return physical, unnormalized coefficient values, including for
fixed-point designs. Gain and precision must match when reusing the exported
constraint. Keep the original constraints as well: independently attained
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
only on the incumbent. ``to_constraint(padding=1e-7)`` additionally expands
each endpoint by an absolute amount in physical coefficient units. Adjust
padding to your solver tolerances and scale, or set it to zero for raw bounds.

.. automodule:: fird.bounder
   :members:
   :exclude-members: OptSolver
   :inherited-members:
   :show-inheritance:
