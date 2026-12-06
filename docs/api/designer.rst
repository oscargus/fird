Designer
========

Adaptive passband gain
----------------------

For fixed-point FIR complexity minimization, pass ``unity_gain=False`` to
:class:`~fird.designer.FIRDesigner`. The default True keeps the existing
fixed-gain behavior, including when ``gain`` differs from one. With adaptation,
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
