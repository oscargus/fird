Utility functions
=================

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

.. automodule:: fird.util
   :members:
   :exclude-members: TypedDict, ceil, floor, lru_cache, Integral
   :undoc-members:
