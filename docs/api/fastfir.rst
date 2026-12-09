Fast parallel FIR realizations
==============================

Each branch pairs an input expression with a coefficient-phase expression.
Use :func:`~fird.fastfir.phases` separately for input/coefficient phases and
for the branch outputs in the recombination. Addition and subtraction are
binary operations; ``.delay()`` means one block delay. Verification compares
the resulting transfer matrix to causal convolution for arbitrary taps.

Use ``ffa2("+")`` (the default) or ``ffa2("-")`` for the sum and difference
forms. For fast FIR algorithms, see :ref:`ref-mou-duhamel1991`.
For minimum-SPT coefficient design on these architectures, see
:ref:`ref-gustafsson-wanhammar2004-polyphase`, who restate the two
recombination identities in equations (5) and (6).
For example, the difference-form preset is equivalent to the following definition
without a new designer or objective:

.. code-block:: python

    from fird.fastfir import FastFIR, phases

    x, y = phases(2)
    even, odd = phases(2)
    a, b, delta = phases(3)
    difference = FastFIR(
        parallelism=2,
        branches=((x, even), (y, odd), (x - y, even - odd)),
        outputs=(a + b.delay(), a + b - delta),
    )
    difference.verify()

A branch tuple identifies both operands; a repeated input expression denotes
a shared stream. :meth:`~fird.fastfir.FastFIR.multiplier_groups` reports sites
that can share multiplication logic for a specified implementation form.
These groups are not a discount on the SPT cost: the objective counts digits
per implemented tap, not adders in an optimized shared multiplier network.
:meth:`~fird.fastfir.FastFIR.processing_counts` counts pre/post arithmetic
only; provide solved taps to prune zero branches. A coefficient-phase sum is
computed at design time, not by a run-time pre-adder.

The :ref:`sphx_glr_examples_fastfirspt.py` example solves first for prototype
endpoints, then for branch endpoints under the same response constraints.
The second bounding step is optional: without it, the objective propagates
the prototype box through each branch tap expression. Reuse solved bounds
only when the final feasible set is contained in the bounding feasible set.

.. automodule:: fird.fastfir
   :members:
