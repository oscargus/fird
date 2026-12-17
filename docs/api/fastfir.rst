Fast parallel FIR realizations
==============================

A :class:`~fird.fastfir.FastFIR` describes how parallel branches combine
to implement an FIR filter. Start with a preset or use
:func:`~fird.fastfir.phases` to define a custom structure.

**Objective**

* :class:`~fird.fastfir.FastFIRObjective` minimizes the number of nonzero
  signed digits or nonzero taps in the implemented branches, excluding
  pre- and post-processing.

**Constraints**

:doc:`FIR constraints <constraint>`

**Designer**

* :class:`~fird.designer.FIRDesigner` optimizes the real prototype taps
  when the algorithm determines all branch taps from the prototype.
* :meth:`~fird.fastfir.FastFIR.phase_design` creates a
  :class:`~fird.fastfir.FastFIRDesign` with separate views of the
  implemented branches and each output phase.
* :meth:`~fird.fastfir.FastFIRDesign.designer` creates a
  :class:`~fird.joint.JointFIRDesigner` that applies the same constraints
  to every output phase, optionally enforcing identical impulse responses.
* :meth:`~fird.fastfir.FastFIRDesign.analyze` returns a
  :class:`~fird.fastfir.FastFIRAnalysis` that groups phases with identical
  impulse responses and reports their symmetries.

**Bound solver**

* :class:`~fird.bound.BoundSolver` finds the feasible range of each
  independent prototype coefficient.
* :class:`~fird.fastfir.FastFIRBoundSolver` uses the solved real fixed-point
  prototype model to find the feasible range of each implemented branch tap.

**Constructor shortcuts**

* :func:`~fird.fastfir.ffa2` builds a two-parallel filter with three
  subfilters. Use ``ffa2("+")`` (the default) for the sum form or
  ``ffa2("-")`` for the difference form.
* :func:`~fird.fastfir.ffa3` builds a three-parallel filter with six
  subfilters.
* :func:`~fird.fastfir.cook_toom3` builds a three-parallel Cook--Toom
  filter with five subfilters.

Defining a custom structure
---------------------------

Each branch pairs an input expression with a coefficient-phase expression.
Use :func:`~fird.fastfir.phases` separately for input/coefficient phases and
for the branch outputs in the recombination. Addition and subtraction are
binary operations; ``.delay()`` means one block delay. Verification compares
the resulting transfer matrix to causal convolution for arbitrary taps.

For fast FIR algorithms, see :ref:`ref-mou-duhamel1991`.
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

Coefficient expressions support multiplication by an integer and division by
a nonzero integer. For example, the following branch implements
:math:`\frac{E_0(z)+2E_1(z)}{4}`, with no run-time divider:

.. code-block:: python

    from fird.fastfir import phases

    x, _ = phases(2)
    e0, e1 = phases(2)
    branch = (x, (e0 + 2 * e1) / 4)

The divisor scales each tap; it does not decimate, truncate, or round the
impulse response. Symbolic verification uses exact rational weights.
When scaling is applied to an input or output **signal** instead, it appears
in the diagram and is counted as a constant scaler.

Fixed-point branch bounds retain the divided values in physical units.
For example, division by four can require two additional fractional bits.
For the SPT objective, a power-of-two denominator only shifts the digits;
an odd denominator must cancel exactly in each implemented tap for it to have
a finite binary signed-digit representation. The nonzero objective does not
impose that restriction.

Designing the implemented quotient
----------------------------------

:meth:`~fird.fastfir.FastFIR.phase_design` designs a single-rate implementation
from a real :class:`~fird.joint.FIRCoefficients` bank. By default, a branch
with fractional coefficient-phase weights gets independent **implemented**
taps. For example, the variable for :math:`\frac{E_0+E_1+E_2}{3}` is the
quotient itself, not a numerator followed by a divider. Undivided branches
remain tied to the prototype. The original prototype-based
:class:`~fird.fastfir.FastFIRObjective` and
:meth:`~fird.fastfir.FastFIR.branch_coefficients` retain their exact semantics.

The independent quotient inherits the prototype's fractional bits (or is
continuous) and its branch's structural symmetry and zeros. Precision sets
the grid, not a finite word length. Pass a bank in ``branch_banks`` to select
different fractional bits and physical bounds for a particular subfilter.
For example, ``branch_banks={1: FIRCoefficients(4, fractional_bits=7)}``
implements the second branch with five even-symmetric taps on its own grid.
Set ``independent_quotients=False`` for the exact algebraic mapping. A reduced
denominator of :math:`2^k` then needs at most :math:`k` additional fractional
bits; an uncancelled odd factor cannot be stored exactly in binary.

Independent taps can make the serial filter periodically time-varying.
For output phase :math:`r`, an input port :math:`s` and a path with
:math:`d` block delays (including the local subfilter tap), the serial
lag is :math:`Pd+r-s` for parallelism :math:`P`. Summing the paths at each
lag gives a distinct FIR kernel for each phase. If any lag is negative,
the returned views all include the same additional delay ``layout.delay``;
multiply an undelayed complex target by :math:`e^{-j\pi f\,\mathrm{delay}}`.

Pass the mask to :meth:`~fird.fastfir.FastFIRDesign.designer` **once**: it
binds the mask to every phase, not their average. For a **signed linear-phase
amplitude mask**, choose the symmetry independently of the quotient:

.. code-block:: python

    from fird.fastfir import cook_toom3

    algorithm = cook_toom3()
    layout = algorithm.phase_design(prototype, response_symmetry="even")
    design = layout.designer(signed_mask, time_invariant=False)

Here ``signed_mask`` can be a :class:`~fird.constraint.LinearConstraint` or
:class:`~fird.constraint.PiecewiseLinearConstraint`. Reflection equalities
enforce even symmetry of *each kernel*, not equality *between kernels*.
Use ``response_symmetry="odd"`` for the antisymmetric sine basis. Linear
objectives and signed masks give an LP with continuous coefficients or a
MILP with fixed-point coefficients. No polygon or squared error is involved.
When the wiring already guarantees the desired symmetry, no extra reflection
constraints are necessary. If unrestricted kernels are desired instead, use
a full-response specification such as :class:`~fird.constraint.ResponseErrorConstraint`.

Read the solved subfilters
from ``branch_0``, etc., and the serial kernels from ``phase_0``, etc.
:meth:`~fird.fastfir.FastFIRDesign.analyze` groups equal solved kernels and
reports their individual symmetries. All kernels may be symmetric yet
different, or an unrestricted design may turn out symmetric and LTI. To
*require* time invariance, pass ``time_invariant=True`` to the designer:
this enforces tap equality even between frequency samples, but can make a
fixed-point design infeasible. See :ref:`sphx_glr_examples_fastfirquotient.py`
for a division-by-three design and checks of each realized response.

:func:`~fird.fastfir.cook_toom3` uses five subfilters to evaluate two
degree-two polynomials at :math:`0,1,-1,-2,\infty` and interpolate their
degree-four product. With product coefficients :math:`c_0,\ldots,c_4`,
the three outputs are :math:`c_0+z^{-1}c_3`, :math:`c_1+z^{-1}c_4` and
:math:`c_2`, where :math:`z^{-1}` is a block delay. This is distinct from
the six-subfilter :func:`~fird.fastfir.ffa3`. Both are verified against
the same serial convolution with algebraically exact branch taps.

Transposed structures
---------------------

Use ``ffa2().transpose()`` for the transposed sum form or
``ffa2("-").transpose()`` for the transposed difference form.
Both place the block delay on the input side. The sum form uses two
input subtracters and two output adders; the difference form uses two input
adders, one output adder and one output subtracter.
:func:`~fird.fastfir.ffa3` processes three samples per block using six
subfilters. See equations (9.11) and (9.8) of :ref:`ref-parhi1999-parallel`
for the transposed sum form and the three-parallel algorithm, respectively.

:meth:`~fird.fastfir.FastFIR.transpose` transposes the parallel structure
around the branch FIR filters, **not the filters themselves**. A direct-form
branch stays direct-form; a transposed-form branch stays transposed-form.
The method also works on custom and composed realizations. For example:

.. code-block:: python

    from fird.fastfir import ffa3

    transposed = ffa3().transpose()
    transposed.verify()

The original output network now drives the subfilters: each fan-out becomes
a sum and each sum becomes a fan-out, with subtraction signs and block delays
retained on the reversed paths. In this example both word delays move to the
input side. The phase ports are connected in reverse order on both sides so
that samples still enter and leave in causal order. Branch order and branch
coefficients are unchanged.

Recursive parallel structures
-----------------------------

Use :meth:`~fird.fastfir.FastFIR.compose` to implement every subfilter of an
outer algorithm with an inner algorithm. This implements the **same** prototype
at higher parallelism; it does not cascade two filter responses. For example,
composing two instances of :func:`~fird.fastfir.ffa2` gives the four-parallel
sum form of equations (9.18) and (9.19) in :ref:`ref-parhi1999-parallel`:

.. code-block:: python

    from fird.fastfir import ffa2

    four = ffa2().compose(ffa2())
    four.verify()
    counts = four.processing_counts()

The four-parallel realization has nine subfilters. The outer input adder now
operates on two lanes, and each of the three inner algorithms adds one input
adder: five pre-adders in all. The output network has five adders, ten
subtracters and four word delays. An outer delay shifts between lanes; only
the lane that wraps around needs a register. Counts apply to the flattened
graph, so shared operations are counted once even across composition levels.
With ``share=False``, each occurrence in the expanded expressions is counted.

Composition order matters: a two-parallel outer stage with three-parallel
subfilters uses 12 pre-processing and 30 post-processing arithmetic operations;
reversing the stages gives 12 and 32. Both use 18 subfilters.

The :ref:`sphx_glr_examples_fastfirspt.py` example solves first for prototype
endpoints, then for branch endpoints under the same response constraints.
The second bounding step is optional: without it, the objective propagates
the prototype box through each branch tap expression. Reuse solved bounds
only when the final feasible set is contained in the bounding feasible set.

Polyphase interpolation and decimation
--------------------------------------

Construct a rational rate converter by applying
:meth:`~fird.fastfir.FastFIR.resample` to a parallel FIR. For example, a
:math:`\frac{3}{2}` interpolator consumes two input samples and produces three output
samples per block:

.. code-block:: python

    from fird.fastfir import ffa2, ffa3

    six = ffa2().compose(ffa3())
    converter = six.resample(up=3, down=2)
    assert tuple(converter.input_phases) == (0, 3)
    assert tuple(converter.output_phases) == (0, 2, 4)
    converter.verify()

The six-phase input block is :math:`\left[x[2k],0,0,x[2k+1],0,0\right]`.
After filtering on that clock, keep outputs zero, two and four from each
block. This is equivalent to inserting zeros, convolving with the original
prototype taps, and taking every second result; no gain factor is applied.
In particular, the coefficient expressions still refer to **six** prototype
phases, and a word delay still spans one six-sample high-rate block.

For this composition, pruning leaves seven of the original 18 subfilters
and no input adders. :meth:`~fird.fastfir.FastFIR.processing_counts` and
:meth:`~fird.fastfir.FastFIR.to_graphviz` operate on the reduced structure;
the diagram labels the surviving ports by their original high-rate phases.
This is a pruning of the chosen fast FIR, not a minimum-cost guarantee.
See :ref:`sphx_glr_examples_fastfirresample.py` for the resulting signal-flow
diagram.

Use ``six.resample(up=3)`` for pure interpolation or
``six.resample(down=2)`` for pure decimation. Each factor must divide its
respective port count so the same wiring repeats in every block. Factors
are not reduced by a common divisor: they specify actual zero insertion and
selection on the prototype clock. The default sampling offsets are zero;
for example, ``output_phase=1`` with ``down=2`` retains the odd phases.

.. automodule:: fird.fastfir
   :members:
