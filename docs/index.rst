fird
====

fird /fɜːrd/ is an open-source toolbox for optimizing FIR and Farrow filters with
continuous or fixed-point coefficients. It supports linear and quadratic
optimization, including mixed-integer designs, and nonlinear optimization of
FIR interconnections.

The key thing to note is that fird clearly separates :doc:`api/objective` and :doc:`api/constraint`.
Constraints specify requirements, while the objective describes what to
optimize. For example, minimize implementation complexity subject to a
frequency-response specification, or minimize approximation error for a given
implementation complexity. Check solver termination before using a solution.
In many papers, these two things are mixed up, where statements like the following (made up, but you hopefully get the idea) make things very arbitrary:

    their method reaches -80 dB with 40 multipliers, but our *much better* method reaches -70 dB with only 30 multipliers

With fird, you must decide: do you want to minimize the error with 40 multipliers,
or do you want to minimize the number of multipliers with a -70 dB error?
In fact, you can combine them as well, but will have to decide on the trade-off.
Optimality and feasibility are assessed for the specified model, within solver
tolerances. Sampled response specifications apply at the supplied design points.
And nothing prohibits you from trying both approaches and any intermediate ones and comparing the results.

There are constraints and objectives for both frequency-response specifications and implementation complexity.
You can combine constraints of different types, for example maximizing stopband
attenuation while bounding passband ripple and coefficient complexity.

Features
--------

Supported features
^^^^^^^^^^^^^^^^^^

- Linear-phase FIR filters with symmetric or antisymmetric coefficients.
- Continuous or fixed-point real or complex FIR taps with sampled full complex-response
  least-squares or minimax objectives, arbitrary phase targets, and sampled
  complex-error bounds. Complex designs may have independent taps or ordinary
  even/odd or conjugate tap symmetry; see :doc:`api/designer`.
- Analytic least-squares chromatic-dispersion compensation, with additional
  response constraints; see :class:`~fird.objective.ChromaticDispersionObjective`
  and :ref:`sphx_glr_examples_chromaticdispersion.py`.
- Weighted minimax objectives and response bounds specified by samples,
  functions, or piecewise linear specifications.
- Least-squares FIR design with analytically integrated :math:`W\left(f\right)E\left(f\right)^2`
  objectives, including linearly interpolated targets and weights; see
  :class:`~fird.objective.PiecewiseQuadraticObjective`.
- Quadratic FIR error-integral bounds and Farrow sampled squared-error or
  analytic stopband-energy bounds, with objective/constraint conversion.
- Compound FIR objectives using addition and finite nonnegative integer or
  float weights, for example ``error + 0.01 * complexity``; see
  :class:`~fird.objective.CompoundObjective`.
- Minimax optimization of multiple FIR objectives, including scaled objectives
  and weighted sums; see :class:`~fird.objective.MinimaxObjective`.
- Continuous coefficients or direct optimization on a fixed-point coefficient
  grid with a specified number of fractional bits.
- Coefficient gain scaling while keeping frequency specifications normalized
  to a unity-gain response.
- Coefficient bounds, fixed coefficient values, :math:`\ell_1` and :math:`\ell_2` coefficient norms, and
  nonzero coefficient-count objectives and constraints.
- Complex FIR and Farrow sparsity objectives and budgets count a tap once
  when either component is nonzero (default). Use ``count_mode="separate"``
  to count nonzero real and imaginary components separately.
- :doc:`Coefficient bound solvers <api/bound>` that minimize and maximize each FIR
  or Farrow coefficient under the supplied constraints and export reusable
  coefficient bounds.
- Signed-power-of-two term objectives and total/per-coefficient budgets with
  nonadjacent signed digits, for FIR and Farrow filters.
- Nyquist coefficient constraints for interpolation filters.
- Design of one stage of a multistage filter using the known cascade response
  for supported frequency specifications. Sampled FIR designs can include a
  known IIR numerator and denominator; see
  :ref:`sphx_glr_examples_iirphaseequalizer.py`.
- :ref:`Sampled FIR group-delay equalization <fir-group-delay>` with absolute
  or relative delay bounds, weighted minimax error, and peak-to-peak ripple.
  The equalizer can have its own magnitude mask independent of the total delay.
- Joint optimization of :ref:`fir-interconnections`, including
  cascades and aligned parallel branches, with coefficient warm starts.
- :doc:`Multirate FIR signal paths <api/multirate>` with internal sample-rate changes,
  rational sample-rate conversion, polyphase matrices, alias and image transfers,
  and exact alias-cancellation and reconstruction constraints for equal-rate endpoints.
- Plotting of FIR frequency objectives and constraints in Matplotlib figures.
- Export of fixed-point FIR coefficients as NumPy arrays or
  `APyTypes <https://apytypes.org/>`__ fixed-point arrays.
- Joint :doc:`Farrow filter design <api/farrow>` with different subfilter
  lengths, integer tap offsets, optional symmetry, and per-branch fractional-bit
  precision, including mixed continuous and fixed-point branches.
- Farrow specifications with complex desired responses and weights varying
  over a frequency-delay grid. Peak-error bounds use convex quadratic
  constraints or a conservative linear polygon approximation.
- Continuous or fixed-point complex Farrow taps for sampled response-error specifications,
  including mixed precision across branches.
  FIR and Farrow complex-response grids may include negative frequencies.
- Farrow objectives for peak complex error, sampled weighted least squares,
  analytically integrated stopband energy, :math:`\ell_1` and :math:`\ell_2` coefficient norms, and nonzero
  tap count.
- Exact Farrow DC-gain constraints valid for every delay, together with
  branch-specific coefficient bounds, fixed taps, and complexity limits.
- Minimum FIR order within a supplied upper bound, and minimum total or maximum
  Farrow subfilter order, using binary nonzero-coefficient indicators.
- Weighted FIR and Farrow hardware complexity from CSD multiplier adders,
  structural adders, and word registers, with symmetry folding.
- Joint FIR coefficient selection and CSD subexpression sharing, including
  adder budgets and a total-complexity variant with register costs.
- :doc:`Joint FIR design <api/joint>` with shared real or complex coefficient banks, partial
  sharing, coefficient-decimated views, and joint coefficient bounds.
- Automatic solver selection through Pyomo (HiGHS, SCIP, or optional IPOPT),
  with explicit solver selection and access to solver settings.
- Separate real and imaginary coefficient endpoints for complex FIR and Farrow
  designs, including fixed-point grids and symmetry; see :doc:`api/bound`.
- Native complex component bounds and SPT digit objectives and budgets for
  both components; see :ref:`complex-spt` and :ref:`sphx_glr_examples_complexspt.py`.

Response bounds based on samples must be checked between design points when
continuous-frequency or continuous-delay guarantees are required. FIR sparsity
controls count independent coefficients. L1 and L2 norms count the full impulse
response by default; ``whole_filter=False`` selects independent coefficients.
Farrow tap counts include symmetric
copies. These measures are not universal counts of hardware multipliers.
Analytic quadratic FIR objectives support only
constant-magnitude cascades; general cascade responses remain available for
the supported sampled FIR specifications.

Magnitude-only FIR designs accept a :class:`~fird.magnitude.Phase` member or
its string value (``"unrestricted"`` or ``"minimum"``). Complex taps can,
for example, pass a positive-frequency band and suppress its negative-frequency
mirror without specifying phase in either band. Sampled magnitude
masks, magnitude minimax error, and power least squares have separate
specifications, including piecewise-linear band helpers. These modes currently
support continuous real or complex taps through autocorrelation optimization, or continuous
and fixed-point taps with finite component bounds through a nonconvex
linked-tap formulation. Set ``magnitude_formulation`` to a
:class:`~fird.magnitude.MagnitudeFormulation` member or its string value
(``"auto"``, ``"autocorrelation"``, or ``"taps"``). Hardware objectives remain unsupported.
See :ref:`fir-magnitude-design` and
:ref:`the minimum-phase lowpass example <sphx_glr_examples_minimumphase.py>`.

Not yet supported
^^^^^^^^^^^^^^^^^

- Complex hardware-cost models beyond SPT digit counts.
- Semidefinite programming (SDP) formulations for enforcing FIR response bounds
  over continuous frequency bands without gridding, using positive
  trigonometric polynomials or equivalent linear matrix inequalities for
  suitable spectral masks.
- General nonzero-target analytic frequency-delay error integrals for Farrow
  filters; the analytic Farrow integral objective currently targets zero
  stopband response.
- Subexpression sharing across Farrow subfilters and hardware-cost models
  that account for such sharing.
- Automatic solver selection and hardware-cost modeling for bilinear multirate designs.

Outside the current scope
^^^^^^^^^^^^^^^^^^^^^^^^^

- Dedicated Pareto-front or lexicographic multi-objective optimization.
  Weighted sums and minimax combinations of FIR objectives are supported; use hard constraints to
  express requirements that must hold independently of objective weights.
- IIR filter design, including stability and implementation-structure choices.

All designer classes provide ``is_convex()`` for conservative recognition of
continuous linear/quadratic convex models, including active custom constraints.
Unfixed integer variables and unrecognized nonlinear expressions return
``False``. Autocorrelation magnitude minimax also returns ``False`` because it is quasiconvex;
its autocorrelation fixed-error feasibility subproblems are convex. The linked-tap
formulation is generally nonconvex. This check does not solve
the problem or determine feasibility.

Choosing an optimization solver
-------------------------------

fird uses `Pyomo <https://pyomo.readthedocs.io/>`__ to formulate optimization
models. The solver must support the objective, constraints, and variable types
in the model. HiGHS and SCIP are installed with fird; IPOPT is optional.
When no solver is supplied, any unfixed integer variable selects SCIP.
For continuous models, the choice depends on the objective and constraints:

.. list-table:: Solver choices for fird models
   :header-rows: 1
   :widths: 15 40 15 30

   * - Problem class
     - Typical design
     - Default
     - Other suitable solvers
   * - LP
     - Sampled linear minimax design with continuous coefficients
     - HiGHS
     - SCIP, CBC, GLPK, Gurobi, CPLEX
   * - MILP
     - Linear minimax design with fixed-point coefficients
     - SCIP
     - HiGHS, CBC, GLPK, Gurobi, CPLEX
   * - Convex QP
     - Least-squares objective, continuous variables, linear constraints
     - HiGHS
     - SCIP, Gurobi, CPLEX
   * - MIQP
     - Least-squares objective with fixed-point coefficients or binary sparsity indicators
     - SCIP
     - Gurobi, CPLEX
   * - Convex QCQP / MIQCP
     - Quadratic FIR/Farrow error or energy bounds, including quadratic minimax components
     - SCIP
     - Gurobi, CPLEX
   * - Continuous nonconvex quadratic or other nonlinear problem
     - Joint design with products of variable stage coefficients
     - IPOPT if available; otherwise SCIP
     - SCIP

LP denotes linear programming; QP has a quadratic objective and linear
constraints. QCQP additionally allows quadratic constraints. The mixed-integer
variants are MILP, MIQP, and MIQCP. Both fixed-point coefficient grids and binary
sparsity indicators introduce integer variables, so real-valued coefficients
alone do not guarantee a continuous model.

`HiGHS <https://ergo-code.github.io/HiGHS/stable/>`__ supports LP, MILP, and
continuous convex QP, but not MIQP or quadratic constraints. Use the ``highs``
Pyomo interface for QP rather than ``appsi_highs``. CBC and GLPK are options for
LP/MILP models, not the quadratic models above. For MIQP or quadratic
constraints, use a capable solver such as `SCIP <https://www.scipopt.org/>`__,
`Gurobi <https://docs.gurobi.com/projects/optimizer/en/current/concepts/modeling/constraints.html>`__,
or `CPLEX <https://www.ibm.com/docs/en/icos/22.1.1?topic=in-cplex-class>`__.

Farrow minimax design uses convex quadratic constraints by default, including
when all coefficients are continuous. Its ``method="linear"`` option instead
uses a conservative polygon approximation, giving an LP or MILP when the other
constraints are linear. The LP defaults to HiGHS and the MILP to SCIP.

The Pyomo interface names are ``highs``, ``scip_direct``, and ``ipopt``.
``scip_direct`` uses SCIP through PySCIPOpt; ``scip`` instead requires a separate
SCIP executable. Pyomo needs the ``ipopt`` executable on ``PATH``, not just the
IPOPT shared library. On Debian 13 (trixie), install
`coinor-ipopt <https://packages.debian.org/trixie/coinor-ipopt>`__;
``coinor-libipopt-dev`` supplies development files, not the executable.

Alternatively, from a fird checkout on Linux, use the
`AMPL solver module <https://dev.ampl.com/solvers/ipopt/index.html>`__::

    python -m pip install ".[ipopt]"
    python -m amplpy.modules install ipopt
    export PATH="$PATH:$(python -m amplpy.modules path)"
    ipopt -v

The pip extra installs the module installer; the second command installs the
solver. IPOPT seeks a local solution: on a nonconvex problem, successful
termination does not prove global optimality.

Pass a compatible solver name to ``designer.solve(...)`` to override
automatic selection, or supply a configured solver instance, for example::

    import pyomo.environ as pyo

    solver = pyo.SolverFactory("scip_direct")
    solver.options["display/verblevel"] = 0
    designer.solve(solver, max_time=60, assert_optimal=True)

With automatic solver selection, use
``designer.solve(max_time=60, assert_optimal=True)``.
The ``assert_optimal`` option defaults to ``False``. Set it to ``True`` to raise
:class:`RuntimeError` unless Pyomo reports optimal termination. Pyomo accepts
local as well as global optima. On success, the return value is unchanged.

``max_time`` sets a finite, positive limit in seconds for each solver invocation,
not a total budget for a design that invokes the solver repeatedly. It overrides
the solver's native time-limit option for that call. IPOPT measures CPU time;
GLPK accepts only whole seconds.

Always check termination before reading coefficients: a time-limited solve may have an
incumbent without proving optimality. Solver tolerances, coefficient scaling,
and ill-conditioned quadratic forms can affect numerical accuracy.

Alternative solvers require their own installation and, where applicable, a
license. See Pyomo's `solver installation guide
<https://pyomo.readthedocs.io/en/stable/getting_started/solvers.html>`__.
See :doc:`benchmarks` for measured FIR and Farrow comparisons, model definitions,
and timing methodology. Solver speed depends on the specification, precision,
and sparsity requirements; the benchmark page records unsupported models and
time limits separately from successful solve times.

See :doc:`references` for the literature behind the design and sharing methods.


Overview
--------

.. toctree::
    :maxdepth: 1

    api/index
    frequency-units
    plotting
    examples/index
    benchmarks
    references
    licenses
