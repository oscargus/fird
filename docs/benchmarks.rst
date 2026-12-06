Solver Benchmarks
=================

These benchmarks compare solver wall times (lower is better) for seven cases:

* A 32-tap continuous lowpass (LP).
* The same lowpass with 10 fractional coefficient bits (MILP).
* A 32-tap lowpass with at most 10 nonzero taps (MILP).
* A 16-tap lowpass minimizing integrated weighted squared error (QP).
* The same least-squares filter with 8 fractional coefficient bits (MIQP).
* A Farrow filter with continuous coefficients and subfilter lengths [5, 3, 3]
  minimizing peak complex error (QCQP).
* The same Farrow design with 6 fractional coefficient bits (MIQCP).

The Farrow cases use a Cartesian grid of 13 frequencies from zero to 0.6 times
Nyquist and five delays :math:`\mu\in\left[-0.5,0.5\right]` samples. Their subfilters have offsets
[0, 1, 1], alternating symmetry, exact unity DC gain, and coefficients bounded
by :math:`-2\leq c_{p,n}\leq2`. The default desired total delay is :math:`2+\mu` samples. These are quadratically constrained problems, distinct from the FIR QP
and MIQP cases, which have quadratic objectives and linear constraints.

Each bar is the median of three fresh solves. Model construction and solver
creation are excluded; transfer to the solver, optimization, and solution
loading are included. Each repetition uses a fresh model and solver, without
warm starts. Solver imports and process-wide initialization can still affect
timings. Defaults use each solver's tolerances and thread settings, so these
are practical interface timings rather than comparisons at identical numerical
accuracy. The JSON report includes objective values and software versions.

The default per-solve solver time limit is 30 seconds; Python overhead can
make wall time longer. Only runs terminating optimally contribute a plotted
timing. Unsupported problem classes, time limits, and errors are labeled
instead of being displayed as successful results. HiGHS is used for LP, MILP,
and continuous QP; CBC and GLPK only for LP/MILP. SCIP, Gurobi, and CPLEX are
also considered for quadratic constraints and mixed-integer quadratic designs
when installed and available. Axes have independent time scales.

Run all cases from the repository root::

    python benchmarks/run_benchmarks.py

Select cases, solvers, repetitions, and a time limit, for example::

    python benchmarks/run_benchmarks.py --solvers highs scip_direct --cases fir-qp fir-miqp farrow-continuous farrow-fixed --repeats 3 --time-limit 30

The runner writes ``benchmark_solvers.png`` and ``benchmark_solvers.json``.
Use ``--output path/stem`` to change their location. Plotting requires
Matplotlib, which is included in the documentation dependencies.

See Pyomo's `solver documentation <https://pyomo.readthedocs.io/en/stable/getting_started/solvers.html>`__ for more information about the available solvers.

.. image:: benchmark_solvers.png
   :alt: Solver Benchmarks
   :align: center

:download:`Download timings, objectives, statuses, and versions <benchmark_solvers.json>`.
