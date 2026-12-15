"""
==========================================
A 3/2 interpolator from a six-parallel FIR
==========================================

Turn a six-parallel fast FIR into a rate converter that accepts two samples
and produces three per block. The structure is independent of the prototype
coefficients, so no filter design is needed.
"""

# sphinx_gallery_tags = ["Fast FIR", "Multirate"]

from fird.fastfir import ffa2, ffa3

# %%
# Compose the two- and three-parallel algorithms to obtain 18 branch filters.
# On the six-phase input clock, occupy only phases zero and three:
# :math:`\left[x[2k], 0, 0, x[2k+1], 0, 0\right]`.
# Keep only phases zero, two and four on the output clock.
six = ffa2().compose(ffa3())
converter = six.resample(up=3, down=2)
converter.verify()

# %%
# The diagram labels the ports by their original high-rate phases. Each box
# containing :math:`E_i(z)` or a sum of such terms is one surviving branch
# FIR. Each :math:`z^{-1}` delays its signal by one six-sample block.
# Seven branch filters remain, with no adders ahead of them.
converter  # noqa: B018 - display the signal-flow diagram in the gallery
