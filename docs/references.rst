References
==========

The sources below document the design methods, filter structures, and solver
settings cited throughout the guides and API reference.

.. _ref-brent-zimmermann-mca:

Evaluation and interpolation for Toom--Cook multiplication
----------------------------------------------------------

- R. P. Brent and P. Zimmermann, *Modern Computer Arithmetic*,
  Cambridge University Press, 2010. `Authors' publication page
  <https://maths-people.anu.edu.au/~brent/pub/pub226.html>`__.

.. _ref-mou-duhamel1991:

Fast FIR filtering
------------------

- Z.-J. Mou and P. Duhamel,
  "`Short-length FIR filters and their use in fast nonrecursive filtering
  <https://ieeexplore.ieee.org/search/searchresult.jsp?queryText=Short-length%20FIR%20filters%20and%20their%20use%20in%20fast%20nonrecursive%20filtering>`__,"
  *IEEE Transactions on Signal Processing*, vol. 39, no. 6,
  pp. 1322–1332, 1991.

.. _ref-parhi1999-parallel:

Parallel FIR algorithms and their composition
---------------------------------------------

- K. K. Parhi, *VLSI Digital Signal Processing Systems: Design and
  Implementation*, Wiley, 1999, section 9.2. See the
  `author's chapter 9 slides <https://www.ece.umn.edu/users/parhi/SLIDES/chap9.pdf>`__
  for the three-parallel algorithm (9.8), two-parallel transposition (9.11),
  and iterated four-parallel construction (9.18)–(9.19).

.. _ref-scip-parameters:

SCIP numerical tolerances
-------------------------

- SCIP Optimization Suite contributors,
  "`List of all SCIP parameters <https://www.scipopt.org/doc/html/PARAMETERS.php>`__,"
  *SCIP online documentation*, 2026 (accessed 6 December 2026).
  See ``numerics/feastol`` and ``numerics/dualfeastol`` for representative
  feasibility defaults; solver versions and user settings can change them.

.. _ref-highs-options:

HiGHS numerical tolerances
--------------------------

- HiGHS development team,
  "`List of options <https://ergo-code.github.io/HiGHS/stable/options/definitions/>`__,"
  *HiGHS online documentation*, 2026 (accessed 6 December 2026).
  See ``primal_feasibility_tolerance``, ``dual_feasibility_tolerance``, and
  ``mip_abs_gap`` for representative feasibility and absolute-gap defaults.

.. _ref-sdfir2019:

Semi-digital FIR DAC optimization
---------------------------------

- M. Reza Sadeghifar, O. Gustafsson, and J. J. Wikner,
  "`Optimization problem formulation for semi-digital FIR digital-to-analog
  converter considering coefficients precision and analog metrics
  <https://doi.org/10.1007/s10470-018-1370-7>`__,"
  *Analog Integrated Circuits and Signal Processing*, vol. 99,
  pp. 287-298, 2019.

See :ref:`sphx_glr_examples_semidigitalfir.py` for integer tap optimization
with an analog hardware objective and fixed or adapted gain.

.. _ref-rabiner1972:

Linear programming foundations
------------------------------

- L. R. Rabiner, "`Linear program design of finite impulse response (FIR)
  digital filters
  <https://web.ece.ucsb.edu/Faculty/Rabiner/ece259/Reprints/045_linear%20program%20design.pdf>`__,"
  *IEEE Trans. Audio Electroacoust.*, vol. AU-20, no. 4, pp. 280-288,
  Oct. 1972.

  Presents linear programming formulations for FIR design, including
  simultaneous time- and frequency-domain constraints.

.. _ref-meteor:

Linear programming FIR design
-----------------------------

- K. Steiglitz, T. W. Parks, and J. F. Kaiser, "`METEOR: A constraint-based FIR filter design program <https://www.cs.princeton.edu/~ken/meteor92.pdf>`__," *IEEE Trans. Signal Process.*, vol. 40, no. 8, pp. 1901-1909, Aug. 1992.

Describes constraint-based FIR design using linear programming.

.. _ref-nyquist1985:

Nyquist and prescribed-zero FIR design
--------------------------------------

- J.-K. Liang, R. J. P. de Figueiredo, and F.-C. Lu,
  "`Design of optimal Nyquist, partial response, Nth band, and nonuniform tap
  spacing FIR digital filters using linear programming techniques
  <https://doi.org/10.1109/TCS.1985.1085702>`__,"
  *IEEE Trans. Circuits Syst.*, vol. 32, no. 4, pp. 386-392, Apr. 1985.

  Covers linear programming formulations for Nyquist, partial-response,
  Nth-band, and nonuniform-tap-spacing FIR designs. Provides background for
  prescribed coefficient patterns and Nyquist constraints.

.. _ref-wordlength1980:

Finite-wordlength integer optimization
--------------------------------------

- D. M. Kodek, "`Design of optimal finite wordlength FIR digital filters using
  integer programming techniques
  <https://laps.fri.uni-lj.si/~duke/HPpapers/assp80.pdf>`__,"
  *IEEE Trans. Acoust., Speech, Signal Process.*, vol. ASSP-28, no. 3,
  pp. 304-308, June 1980.

  Applies integer programming directly to finite-wordlength FIR design and
  compares optimized coefficients with rounded continuous-coefficient designs.
  Provides background for optimizing on a fixed-point coefficient grid.

.. _ref-halfband2007:

Sparse half-band-like FIR filters
---------------------------------

- O. Gustafsson, L. S. DeBrunner, V. DeBrunner, and H. Johansson,
  "`On the design of sparse half-band like FIR filters
  <https://doi.org/10.1109/ACSSC.2007.4487392>`__,"
  *Proc. Asilomar Conf. Signals, Systems and Computers*, pp. 1098-1102,
  Nov. 2007.

  Studies sparse FIR designs with half-band-like specifications. Provides
  application background for coefficient sparsity objectives and constraints.

.. _ref-sparse2010:

Linear programming sparsity heuristics
--------------------------------------

- T. Baran, D. Wei, and A. V. Oppenheim,
  "`Linear programming algorithms for sparse filter design
  <https://doi.org/10.1109/TSP.2009.2036471>`__,"
  *IEEE Trans. Signal Process.*, vol. 58, no. 3, pp. 1605-1617, Mar. 2010.

  Develops approximate sparse-filter algorithms using successive thinning and
  L1 minimization followed by coefficient selection and re-optimization.
  These motivate L1-based sparsity surrogates. fird's L1 objective minimizes
  the coefficient norm; its explicit nonzero-count objective uses binary
  indicators. The paper's multi-stage heuristic algorithms are not implemented.

.. _ref-coefficient-decimation2012:

Joint coefficient-decimation FIR design
---------------------------------------

- Z. U. Sheikh and O. Gustafsson,
  "`Linear Programming Design of Coefficient Decimation FIR Filters
  <https://doi.org/10.1109/TCSII.2011.2173965>`__,"
  *IEEE Trans. Circuits Syst. II: Express Briefs*, vol. 59, no. 1,
  pp. 60-64, Jan. 2012.

  Jointly optimizes the configuration modes of a coefficient-decimation FIR
  filter using linear programming. Provides the joint-design principle used by
  :class:`~fird.joint.JointFIRDesigner`; the implementation also supports
  general fixed linear tap maps and partially shared coefficient banks.

.. _ref-cls1996:

Constrained least-squares FIR design
------------------------------------

- I. W. Selesnick, M. Lang, and C. S. Burrus,
  "`Constrained Least Square Design of FIR Filters Without Specified
  Transition Bands <https://www.ece.rice.edu/dsp/publicationsold/pub/cl2_journal.pdf>`__,"
  *IEEE Trans. Signal Process.*, vol. 44, no. 8, pp. 1879-1892, Aug. 1996.

  Describes FIR design minimizing integrated squared response error subject
  to amplitude constraints. Provides background for constrained least-squares
  specifications; fird formulates its objectives and constraints through Pyomo.

.. _ref-quadratic2004:

Quadratic optimization
----------------------

- S. Boyd and L. Vandenberghe,
  "`Convex Optimization <https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf>`__,"
  Cambridge University Press, 2004.

  Section 4.4 covers convex quadratic programs and quadratically constrained
  quadratic programs. Section 4.4.1 presents least squares and constrained
  least squares as quadratic optimization problems. These provide background
  for fird's continuous quadratic formulations. Fixed-point coefficient grids
  and binary complexity variables introduce mixed-integer models.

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

.. _ref-chromatic-dispersion2014:

Chromatic-dispersion compensation
---------------------------------

- A. Eghbali, H. Johansson, O. Gustafsson, and S. J. Savory,
  "`Optimal Least-Squares FIR Digital Filters for Compensation of Chromatic
  Dispersion in Digital Coherent Optical Receivers
  <https://doi.org/10.1109/JLT.2014.2307916>`__,"
  *Journal of Lightwave Technology*, vol. 32, no. 8, pp. 1449-1456,
  April 15, 2014.

  `Author manuscript
  <https://liu.diva-portal.org/smash/get/diva2%3A712955/FULLTEXT01.pdf>`__.

Equations (6), (10), and (12)-(13) give the integrated complex squared-error
criterion, Hermitian Toeplitz Gram matrix, and closed-form chirp cross terms.
Equation (17) adds diagonal regularization for band-limited designs.
:class:`~fird.objective.ChromaticDispersionObjective` builds this quadratic
criterion in the optimization variables, allowing additional constraints.
See :ref:`sphx_glr_examples_chromaticdispersion.py` for compensation over a
limited symmetric band with magnitude limits outside that band.

.. _ref-bruekers2009:

Symmetry in complex FIR filters
-------------------------------

- A. A. M. L. Bruekers,
  "`Symmetry and efficiency in complex FIR filters
  <https://doi.org/10.6100/IR652955>`__,"
  PhD thesis, Electrical Engineering, Technische Universiteit Eindhoven,
  Eindhoven, 2009.

  `University publication record
  <https://research.tue.nl/en/publications/symmetry-and-efficiency-in-complex-fir-filters/>`__.

Background on symmetry and efficient implementations of complex FIR filters.
See :ref:`fir-complex-symmetry` for the supported symmetry options and the
distinction between ordinary and conjugate tap symmetry.

.. _ref-complex2006:

Constrained complex-response FIR design
---------------------------------------

- J. Liang, S. Wang, S. Yang, and X. Wang,
  "`Constrained Complex Chebyshev and Least-Square Design of Finite-Impulse
  Response Filters
  <https://new.eurasip.org/Proceedings/Ext/ISCCSP2006/defevent/papers/cr1041.pdf>`__,"
  *Proc. Second International Symposium on Communications, Control and Signal
  Processing (ISCCSP)*, Marrakech, Morocco, March 2006.

Equations (4)-(5) formulate sampled complex least-squares and minimax design
with response equalities and circular error bounds. Section III separates
real and imaginary coefficient components and derives second-order cone
formulations; equations (11)-(12) describe the circular bounds and
equations (20)-(22) the minimax epigraph.
These provide background for fird's full-response specifications. fird uses
real quadratic objectives and constraints, or conservative finite-angle linear
approximations, rather than constructing the paper's SOCP model directly.

.. _ref-wu1998:

Magnitude-only FIR design and spectral factorization
----------------------------------------------------

- S.-P. Wu, S. Boyd, and L. Vandenberghe,
  "`FIR Filter Design via Spectral Factorization and Convex Optimization
  <https://stanford.edu/~boyd/papers/pdf/magdes.pdf>`__,"
  in *Applied and Computational Control, Signals and Circuits*,
  B. Datta, editor, vol. 1, pp. 215-245, 1998.

  `Author publication page <https://stanford.edu/~boyd/papers/magdes.html>`__.

Equation (1.3) specifies lower and upper magnitude masks. Equations (1.5)-(1.6)
define the autocorrelation and its Fourier transform, the squared magnitude
response. Nonnegative power spectra admit spectral factors; choosing the
minimum-phase factor fixes phase without adding a desired-phase specification.
fird uses sampled magnitude masks and numerical stationary-point refinement
for global power nonnegativity, rather than a semidefinite solver formulation.
See :ref:`fir-magnitude-design`.

.. _ref-smith2007:

Schur recursion and minimum-phase polynomials
---------------------------------------------

- J. O. Smith III,
  "`Introduction to Digital Filters with Audio Applications
  <https://www.dsprelated.com/freebooks/filters/>`__,"
  W3K Publishing, 2007.

  The section `Stability Revisited
  <https://www.dsprelated.com/freebooks/filters/Stability_Revisited.html>`__
  describes the Schur-Cohn test and reflection-coefficient recursion. The
  linked-tap magnitude formulation uses the inverse (step-up) recursion to
  parameterize real polynomials, with coefficient scaling to impose a zero
  radius strictly below one. This polynomial construction does not introduce
  IIR filter design. See :ref:`fir-magnitude-design`.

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

.. _ref-saramaki1987:

Tapped cascade of identical subfilters
--------------------------------------

- T. Saramäki, "`Design of FIR Filters as a Tapped Cascaded Interconnection
  of Identical Subfilters <https://doi.org/10.1109/TCS.1987.1086263>`__,"
  *IEEE Transactions on Circuits and Systems*, vol. 34, no. 9,
  pp. 1011-1029, 1987.

.. _ref-kaiser-hamming1977:

Sharpening a symmetric FIR filter
---------------------------------

- J. F. Kaiser and R. W. Hamming,
  "`Sharpening the response of a symmetric nonrecursive filter by multiple
  use of the same filter <https://doi.org/10.1109/TASSP.1977.1162980>`__,"
  *IEEE Transactions on Acoustics, Speech, and Signal Processing*, vol. 25, no. 5,
  pp. 415-422, 1977.

.. _ref-johansson-hermanowicz2013:

Two-rate variable fractional-delay FIR structures
-------------------------------------------------

- H. Johansson and E. Hermanowicz,
  "`Two-Rate Based Low-Complexity Variable Fractional-Delay FIR Filter Structures
  <https://doi.org/10.1109/TCSI.2012.2215697>`__,"
  *IEEE Transactions on Circuits and Systems I: Regular Papers*, vol. 60,
  no. 1, pp. 136-149, 2013.

.. _ref-willson2010:

Desensitized half-band filters
------------------------------

- A. N. Willson, "`Desensitized Half-Band Filters
  <https://doi.org/10.1109/TCSI.2009.2018941>`__,"
  *IEEE Transactions on Circuits and Systems I: Regular Papers*, vol. 57,
  no. 1, pp. 152-167, 2010.

.. _ref-savgol1964:

Local polynomial smoothing
--------------------------

- A. Savitzky and M. J. E. Golay,
  "`Smoothing and Differentiation of Data by Simplified Least Squares Procedures
  <https://doi.org/10.1021/ac60214a047>`__,"
  *Analytical Chemistry*, vol. 36, no. 8, pp. 1627-1639, 1964.

.. _ref-array1997:

Convex array pattern synthesis
------------------------------

- H. Lebret and S. Boyd,
  "`Antenna Array Pattern Synthesis via Convex Optimization
  <https://stanford.edu/~boyd/papers/ant-pat.html>`__,"
  *IEEE Transactions on Signal Processing*, vol. 45, no. 3, pp. 526-532, 1997.

.. _ref-twostagenyquist:

Two-stage Nyquist pulse shaping
-------------------------------

- A. Eghbali, T. Saramäki, and H. Johansson,
  "`On Two-Stage Nyquist Pulse Shaping Filters <https://doi.org/10.1109/TSP.2011.2169062>`__,"
  *IEEE Transactions on Signal Processing*, vol. 60, 2012.

.. _ref-reconfigurable-nyquist:

Reconfigurable two-stage Nyquist filters
----------------------------------------

- A. Eghbali and H. Johansson,
  "`A class of reconfigurable and low-complexity two-stage Nyquist filters
  <https://doi.org/10.1016/j.sigpro.2013.09.024>`__,"
  *Signal Processing*, vol. 96, pp. 164–172, 2014.

.. _ref-sevillano2005:

Receiver pulse shaping under interference
-----------------------------------------

- J. F. Sevillano, I. Velez, and A. Irizar,
  "`On the Design of Receiver Root-Raised Cosine FIR Filters in High Interference
  Scenarios <https://doi.org/10.1109/TCE.2005.1561831>`__,"
  *IEEE Transactions on Consumer Electronics*, 2005.

.. _ref-davidson2000:

Orthogonal pulse design
-----------------------

- T. N. Davidson, Z.-Q. Luo, and K. M. Wong,
  "`Design of Orthogonal Pulse Shapes for Communications via Semidefinite Programming
  <https://www.ece.mcmaster.ca/~davidson/pubs/Davidson_etal_Orthog_Pulse_Shapes.pdf>`__,"
  *IEEE Transactions on Signal Processing*, vol. 48, 2000.

.. _ref-ungerboeck1976:

Fractional tap spacing
----------------------

- G. Ungerboeck, "`Fractional Tap-Spacing Equalizer and Consequences for Clock Recovery in Data Modems
  <https://research.ibm.com/publications/fractional-tap-spacing-equalizer-and-consequences-for-clock-recovery-in-data-modems>`__,"
  *IEEE Transactions on Communications*, vol. 24, 1976.

.. _ref-beaulieu2001:

Flipped-exponential Nyquist pulse
---------------------------------

- N. C. Beaulieu, C. C. Tan, and M. O. Damen,
  "`A 'Better Than' Nyquist Pulse <https://doi.org/10.1109/4234.951379>`__,"
  *IEEE Communications Letters*, vol. 5, pp. 367-368, 2001.

.. _ref-mazo1975:

Faster-than-Nyquist signaling
-----------------------------

- J. E. Mazo, "`Faster-Than-Nyquist Signaling
  <https://doi.org/10.1002/j.1538-7305.1975.tb02043.x>`__,"
  *Bell System Technical Journal*, vol. 54, pp. 1451-1462, 1975.

.. _ref-samueli1991:

Data transmission filters with arbitrary magnitude specifications
-----------------------------------------------------------------

- H. Samueli, "`On the Design of FIR Digital Data Transmission Filters with Arbitrary Magnitude Specifications
  <https://doi.org/10.1109/31.108512>`__,"
  *IEEE Transactions on Circuits and Systems*, 1991.

.. _ref-saramaki-neuvo1987:

Cascaded Nyquist subfilters
---------------------------

- T. Saramäki and Y. Neuvo, "`A class of FIR Nyquist (Nth-band) filters with
  zero intersymbol interference <https://doi.org/10.1109/TCS.1987.1086052>`__,"
  *IEEE Transactions on Circuits and Systems*, vol. 34, no. 10, pp. 1182–1190, 1987.

.. _ref-fcc-microwave-mask:

Fixed microwave service emission limitations
--------------------------------------------

- Federal Communications Commission, “Emission limitations,”
  *Code of Federal Regulations*, Title 47, § 101.111(a)(2)(ii),
  `electronic edition <https://www.ecfr.gov/current/title-47/section-101.111>`__
  (accessed 2026).

.. _ref-gustafsson-wanhammar2004-polyphase:

Parallel FIR subfilter symmetry
-------------------------------

- O. Gustafsson and L. Wanhammar, "`Design of reduced complexity linear-phase
  polyphase FIR filters using mixed integer linear programming
  <https://www.yli-kaakinen.fi/publications/EUSIPCO00/oscarg_ssocc2004.pdf>`__,"
  *Swedish System-on-Chip Conference*, 2004.

.. _ref-gustafsson2002-hamming:

Coefficient switching activity
------------------------------

- O. Gustafsson and L. Wanhammar, "`Design of linear-phase FIR filters with
  minimum Hamming distance
  <https://www.yli-kaakinen.fi/publications/EUSIPCO00/oscarg_NORSIG02_RXXXX.pdf>`__,"
  *Nordic Signal Processing Symposium (NORSIG)*, 2002.
