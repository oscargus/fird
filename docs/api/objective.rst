Objective
=========

.. _Objectives:

``QuadraticObjective(bounds, desired_values, weights=None)`` minimizes the exact
integral of ``W * error**2`` over the supplied bands. It takes no sampling-point
argument. Desired values and weights accept either one constant value per band
or two endpoint values per band for linear interpolation. Frequencies are
normalized so that Nyquist is 1, and gaps between bands are excluded.

For example, ``QuadraticObjective([0.5, 1], [0])`` minimizes the stopband error
integral from 0.5 to 1. Combine it with a ``LinearConstraint`` on the passband;
see :ref:`sphx_glr_examples_minimizestopbandenergy.py`.

Continuous designs select ``highs`` by default. Integer coefficients or binary
sparsity indicators select SCIP through ``scip_direct``. Install optional SCIP
support with ``pip install "fird[scip]"``; otherwise an MIQP solve reports this
installation command. Explicit solver choices override automatic selection.
General cascaded responses are currently unsupported; a cascade with constant
magnitude is supported.

.. inheritance-diagram:: fird.objective
   :parts: 1
   :top-classes: fird.objective.Objective

.. automodule:: fird.objective
   :members:
   :undoc-members:
   :show-inheritance:
