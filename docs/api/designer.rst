Designer
========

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
one shared multiplier :math:`s\in[2/3,4/3]` scales the supplied ``gain``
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
:math:`gs(D-\delta)\leq H_R\leq gs(D+\delta)`.
Thus stopband tolerances also scale, even where the target is zero. Quadratic
constraints bound the integral of :math:`W(H_R/(gs)-D)^2`; the model multiplies
through by :math:`s^2` and remains quadratic, selecting SCIP automatically.
Nyquist constraints impose the exact center tap :math:`gs/m` on the coefficient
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

.. automodule:: fird.designer
   :members:
   :exclude-members: OptSolver
   :undoc-members:
   :show-inheritance:
