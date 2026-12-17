Utility functions
=================

Use these functions to inspect the coefficient values available on a
fixed-point grid with a signed-power-of-two digit budget.

``coefficient_value_statistics`` works with the candidate set

.. math::

   \mathcal{V}\left(l,u,F,K\right)=\left\{q2^{-F}:\ q\in\mathbb{Z},\quad
   \left\lceil2^F l\right\rceil\leq q\leq\left\lfloor2^F u\right\rfloor,\quad
   T_{\mathrm{CSD}}\left(q\right)\leq K\right\}.

Here :math:`T_{\mathrm{CSD}}\left(q\right)` is the number of nonzero CSD digits of
:math:`q`; omit the last condition when ``max_spt_terms`` is None. The
statistics include :math:`\left|\mathcal{V}\right|`, positive and negative counts,
whether :math:`0\in\mathcal{V}`, and attainable extrema. A unique candidate
can be fixed before solving. These are per-coefficient possibilities;
frequency-response constraints can still couple the coefficients.

Endpoints use actual coefficient units. For an adaptive-gain FIR design,
compute them with ``BoundSolver(..., unity_gain=False)`` using the final
design's ``gain`` and ``fractional_bits``. The statistics then cover the
adaptive coefficient range, including CSD/SPT limits, without normalizing the
coefficients by gain. The shared gain introduces additional correlations that
interval counts do not represent.

:func:`~fird.util.coefficient_values` returns the same candidates as a sorted
:class:`~numpy.ndarray`, useful for custom scatter plots or inspection. For example,
``coefficient_values(-1, 1, 2, max_spt_terms=1)`` returns
``[-1, -0.5, -0.25, 0, 0.25, 0.5, 1]``. Omit ``max_spt_terms`` to enumerate
all grid values. Enumeration skips empty subintervals on sparse grids and raises
:class:`ValueError` before allocation if the exact count exceeds ``max_values``
(100000 by default). Use the statistics function for larger candidate sets.

For coefficient-by-coefficient scatter plots with FIR symmetry and tap ordering,
use :meth:`~fird.bound.Bound.plot_values`.

API
---

.. automodule:: fird.util
   :members:
   :exclude-members: TypedDict, ceil, floor, lru_cache, Integral, Symmetry
   :undoc-members:
