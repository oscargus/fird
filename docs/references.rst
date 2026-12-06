References
==========

.. _ref-meteor:

Linear programming FIR design
-----------------------------

- K. Steiglitz, T. W. Parks, and J. F. Kaiser, "`METEOR: A constraint-based FIR filter design program <https://www.cs.princeton.edu/~ken/meteor92.pdf>`__," *IEEE Trans. Signal Process.*, vol. 40, no. 8, pp. 1901-1909, Aug. 1992.

Describes constraint-based FIR design using linear programming.

.. _ref-spt2001:

Signed-power-of-two minimization
--------------------------------

- O. Gustafsson, H. Johansson, and L. Wanhammar,
  "`An MILP approach for the design of linear-phase FIR filters with minimum
  number of signed-power-of-two terms
  <https://citeseerx.ist.psu.edu/document?doi=f365c973fbf720f661f884039a5153946b27a8e6&repid=rep1&type=pdf>`__,"
  *Proc. European Conf. Circuit Theory Design*, pp. 217-220, 2001.

The paper formulates SPT-term minimization under frequency-response requirements
and describes preprocessing to reduce the optimization problem.

.. _ref-csd2002:

CSD subexpression sharing
-------------------------

- O. Gustafsson and L. Wanhammar,
  "`Design of linear-phase FIR filters combining subexpression sharing with MILP
  <https://doi.org/10.1109/MWSCAS.2002.1186957>`__,"
  *Proc. Midwest Symposium on Circuits and Systems*, vol. 3, pp. III-9–III-12, 2002.

See :class:`~fird.objective.SharingObjective` and
``ComplexityObjective(sharing=CSD)``, using :data:`~fird.sharing.CSD`.
The :doc:`sharing methods <api/sharing>` page covers all approaches.

.. _ref-kumm2018:

Direct adder graph optimization
-------------------------------

- M. Kumm, "`Optimal Constant Multiplication Using Integer Linear Programming
  <https://doi.org/10.1109/TCSII.2018.2823780>`__,"
  *IEEE Trans. Circuits Syst. II: Express Briefs*, vol. 65, no. 5,
  pp. 567-571, May 2018.

  Section II introduces adder slots with variable values and binary choices
  of earlier source nodes, shifts, and signs. Intermediate constants do not
  have to be tabulated. fird's ordered method extends this direct formulation
  with optional active slots, jointly selected FIR outputs, odd-fundamental
  normalization, and configurable space and depth restrictions.

.. _ref-hypergraph2008:

Hypergraph sharing
------------------

- O. Gustafsson, "`Towards optimal multiple constant multiplication:
  A hypergraph approach <https://doi.org/10.1109/ACSSC.2008.5074738>`__,"
  *Proc. Asilomar Conf. Signals, Systems and Computers*, pp. 1805-1809, 2008.

  Represents shift-add realizations as directed hypergraphs and the sharing
  problem as a Steiner hypertree search. fird uses finite candidate
  enumeration, acyclicity constraints, and jointly selected coefficient outputs.

.. _ref-farrow2005:

Convex variable-filter design
-----------------------------

- K. M. Tsui, S. C. Chan, and K. W. Tse,
  "`Design of complex-valued variable FIR digital filters and its application
  to the realization of arbitrary sampling rate conversion for complex signals
  <https://doi.org/10.1109/TCSII.2005.850405>`__,"
  *IEEE Trans. Circuits Syst. II: Express Briefs*, vol. 52, no. 7,
  pp. 424-428, July 2005.

  Formulates minimax and least-squares variable-filter design as convex
  optimization problems, including additional linear and convex quadratic
  constraints, and solves them using second-order cone programming.

.. _ref-farrow2003:

Unequal-order Farrow subfilters
-------------------------------

- H. Johansson and P. Löwenborg,
  "`On the design of adjustable fractional delay FIR filters
  <https://doi.org/10.1109/TCSII.2003.809712>`__,"
  *IEEE Trans. Circuits Syst. II: Analog Digit. Signal Process.*, vol. 50,
  no. 4, pp. 164-169, Apr. 2003.

  Discusses minimax design using linear-phase Farrow subfilters of unequal
  orders to reduce arithmetic complexity.

.. _ref-complex1987:

Complex-error linear approximation
----------------------------------

- X. Chen and T. W. Parks,
  "`Design of FIR filters in the complex domain
  <https://doi.org/10.1109/TASSP.1987.1165111>`__,"
  *IEEE Trans. Acoust., Speech, Signal Process.*, vol. 35, no. 2,
  pp. 144-153, Feb. 1987.

  Converts complex Chebyshev approximation into a real linear programming
  problem using a discretized angular representation of complex magnitude.

In fird, finitely many angle projections define a polygonal error region.
Scaling the right-hand side by :math:`\cos\left(\frac{\pi}{K}\right)`, where
:math:`K` is the number of equally spaced angles, makes the polygon inscribed
in the desired error circle. This guarantees the circular bound at design
points; see :doc:`api/farrow` for the formulation and approximation factor.
