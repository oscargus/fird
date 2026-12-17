# Guidance for AI contributors

All methods and functions should have type annotations for all
arguments and return values.

## Equations

Use math mode for every equation in prose: Sphinx `:math:` for inline equations
and `.. math::` for displayed equations in reStructuredText and example
commentary; use Markdown math in Markdown files. Use raw Python docstrings
when they contain LaTeX backslashes.
Use \left and \right to get correct height of brackets etc.
Prefer to use \frac over /, especially in stand-alone equations.

## References

Put bibliographic references in [docs/references.rst](docs/references.rst).
Give each reference a stable Sphinx label and include its authors, title,
publication, year, and DOI or primary-source link. Link documentation,
docstrings, and gallery example commentary to the reference using `:ref:`;
avoid maintaining duplicate bibliography entries in individual API pages.
Identify the relevant equation numbers when an implementation follows a paper.

## Documentation

- Use links when specifying types in the documentation.
- Also use links when referring to fird-classes in documentation.
- For str-arguments, type as Literal and state the options in the
  doc-string as strings within {}, like {"foo", "bar"}.

## Plotting

- In example plots, use the plot function for relevant constraints and objectives.
- Impulse responses should always use stem-plots. If both real and imaginary,
  use a small x-offset.
- There should be impulse response plots of the final result and maybe more.

## Gallery tags

Tag every gallery example just below its opening docstring, for example
`# sphinx_gallery_tags = ["Farrow", "Minimax", "Fractional delay"]`.
Choose the topics the example teaches, not every technique it happens to use.
Use these spellings so related examples share a filter:

- Filter structure: `Farrow`, `Multirate`, `Multistage`, `Filter banks`, `Fast FIR`.
- Response specification: `Complex response`, `Magnitude-only`, `Time-domain constraints`.
- Error criterion: `Least squares`, `Minimax`.
- Design scope: `Joint design`.
- Coefficients and implementation: `Fixed-point`, `Coefficient bounds`,
  `Sparse filters`, `Signed power of two`, `Hardware cost`.
- Signal-processing task: `Fractional delay`, `Equalization`, `Pulse shaping`.

Tags from different groups can be combined. Use `Joint design` when multiple
filters, stages, or response views are optimized together, not merely because
the structure is multistage. Use `Complex response` for a complex response
specification, including designs with real taps.

## Documentation and gallery validation

- Keep Matplotlib figure creation, plotting, formatting, and display in the
  same Sphinx Gallery code block. Gallery captures and closes figures between
  blocks, so reusing a figure after a `# %%` separator can leave it unmanaged
  or omit later changes from the rendered plot. Use `plt.show()` for pyplot
  figures.
- Document public slot descriptors (for example with a `__slots__` dictionary),
  and document every public method parameter using NumPy-style docstrings.
- Match reStructuredText title adornment lengths to their titles and use the
  math markup described above for equations in example commentary.
- Run `numpydoc-validation` after editing API docstrings. After changing
  docstrings or gallery examples, also run Sphinx with warnings treated as
  errors and execute changed examples through Sphinx Gallery. Standalone
  scripts do not catch figure lifecycle errors between gallery blocks.
- Fix gallery sources under `examples/`, not generated output under
  `docs/examples/`.

## Complex-response FIR and Farrow design

Read the relevant implementation and tests before extending this functionality:

- [FIR designer](lib/fird/designer.py), [Farrow designer](lib/fird/farrow.py), and
  [shared response expressions](lib/fird/_response.py).
- [Objectives](lib/fird/objective.py), [constraints](lib/fird/constraint.py), and
  [complex-response tests](lib/test/test_complex_response.py) and
  [complex fixed-point tests](lib/test/test_complex_fixedpoint.py).
- [Complex symmetry tests](lib/test/test_complex_symmetry.py).
- [Designer documentation](docs/api/designer.rst),
  [objective documentation](docs/api/objective.rst), and
  [references](docs/references.rst).

Preserve the existing real, symmetric FIR API and its signed zero-phase
amplitude semantics. Use the existing designers with `coefficient_domain` and
independent symmetry selection. Add separate specification classes when their
mathematical meaning differs; avoid a duplicate hierarchy of complex designers.

Continuous and fixed-point complex response design is implemented.
Complex hardware-cost models,
and hardware subexpression sharing remain future work. Joint FIR coefficient
banks and decimated views support complex taps. Reject unsupported
combinations explicitly, including nested objectives. Do not silently drop
imaginary parts or reinterpret existing signed-amplitude specifications.

L2 coefficient objectives minimize squared physical tap energy; matching
constraints accept an L2 radius and bound energy by its square. FIR L1 and L2
objectives and constraints default to `whole_filter=True`; use
`whole_filter=False` to count independent coefficients once. Farrow coefficient
norms count all local taps of the selected branches, including symmetry copies.

Complex FIR and Farrow coefficient-bound solvers compute separate real and
imaginary endpoints through the existing solver classes. Require an explicit
component when reading complex bounds, preserve physical units and grids, and
export both through ComplexBound/FarrowComplexBound containers with separate
real and imaginary Bound/FarrowBound members. Apply them before constructing
SPT digit models. See the coefficient-bound documentation
and [complex bound tests](lib/test/test_complex_bounds.py).

### Frequency, gain, and component conventions

Frequency is normalized to Nyquist. Specify both positive and negative
frequencies for complex filters; conjugate response symmetry does not generally
hold. The response and complex coefficient components are

$$
H(f)=\sum_n h_n e^{-j\pi f n},\qquad h_n=a_n+jb_n,
\qquad a_n,b_n\in\mathbb R.
$$

Apply period to designed tap positions, and evaluate a known cascade on the
original frequency axis. Response specifications use the response divided by
the positive coefficient gain; returned coefficients retain that gain. Use the
designer's `coefficient_components` accessors for custom tap constraints.
FIR accessors use causal tap order, whereas legacy independent FIR variables
are ordered from the center outwards. Farrow accessors use branch-local indices.

Keep all Pyomo expressions real. For a complex basis matrix, use

$$
\begin{bmatrix}\Re H\\\Im H\end{bmatrix}
=\begin{bmatrix}B_R&-B_I\\B_I&B_R\end{bmatrix}
\begin{bmatrix}a\\b\end{bmatrix}.
$$

Sampled least-squares weights enter once. Minimax and response-bound weights
multiply error amplitude before squaring:

$$
J_{\rm LS}=\sum_i W_i|H(f_i)/g-D_i|^2,
\qquad W_i^2\big[(\Re E_i)^2+(\Im E_i)^2\big]\le t.
$$

The quadratic minimax epigraph is squared error. Standalone objective reporting
takes its square root; compound/minimax objective expressions retain squared
units. The linear polygon method uses amplitude units throughout. Preserve and
document this distinction when extending objective composition.

Magnitude limits are circular error bounds about a zero target:

$$
|H(f)/g|\le\delta.
$$

Independent real and imaginary component limits describe a box, not this
circle. Finite angular approximations must be conservative: scale polygon
right-hand sides by the cosine of half the angular spacing. Sampled bounds
apply only at design points; check a separate dense grid and do not claim a
continuous-frequency certificate from that check.

A symmetric frequency grid alone does not imply symmetric complex taps.
Ordinary even tap symmetry makes both real and imaginary tap components even;
conjugate tap symmetry makes the imaginary component odd. Both options are
implemented for continuous and fixed-point coefficients. Conjugate symmetry
fixes an odd-length center tap's imaginary component to zero. Use the centered
target and reversal invariance of the entire convex problem to justify an even
continuous optimum. The averaging argument does not apply to fixed-point grids.
Keep symmetry explicit, and fold response bases and analytic quadratics onto
independent tap pairs before constructing solver expressions where the chosen
symmetry permits a shared component basis. Keep conjugate symmetry distinct
from an even frequency response. See the symmetry discussion in the designer
documentation and its centralized Bruekers reference.

### Examples and validation

Keep these examples executable and connected to the documentation:

- [General complex FIR](examples/complexfir.py): independent complex taps with
  different positive- and negative-frequency requirements.
- [Hilbert transformer](examples/hilberttransformer.py): real antisymmetric taps
  and the full delayed complex target on both frequency bands.

For reference, the Hilbert target is

$$
D_{\rm H}(f)=-j\,\operatorname{sgn}(f)e^{-j\pi f\tau},
$$

Validate changes with the configured Python interpreter and the repository's
test/lint tools. Focus on `lib/test/test_complex_response.py` and the affected
FIR/Farrow tests, then run broader regression tests when shared infrastructure
changes. Run examples with a noninteractive Matplotlib backend. Verify analytic
objectives against independent quadrature, unconstrained solutions against
normal equations, and constrained solutions against the specified response
bounds. Check solver termination before reading coefficients.

### Complex fixed-point grids and later extensions

Keep the objective expressions independent of variable domains. The existing
`fractional_bits` option selects one common precision for both components;
Farrow designs may select different precisions per branch, including continuous
branches. Optimize both integer components directly:

$$
h_n=2^{-F}(u_n+jv_n),\qquad u_n,v_n\in\mathbb Z.
$$

This specifies grid spacing, not finite word length. Use physical component
constraints to enforce a signed format. Preserve gain normalization after grid
scaling, symmetry on both components, and complex APyTypes export. Quadratic
integer objectives require MIQP solvers even without nonlinear constraints;
keep the convex quadratic factorization active on that path.

Separate real/imaginary precisions remain future work. If introduced, define
their APIs explicitly:

$$
a_n=2^{-F_R}u_n,\qquad b_n=2^{-F_I}v_n,\qquad u_n,v_n\in\mathbb Z.
$$

Count one nonzero
complex tap with one indicator linked to both components. Distinguish the
complex magnitude norm from the componentwise absolute-value penalty:

$$
\sum_n\sqrt{a_n^2+b_n^2}\ne\sum_n(|a_n|+|b_n|).
$$

Define the real arithmetic architecture before extending multiplier, adder,
register, CSD, or sharing counts to complex taps. Preserve the distinction
between real/imaginary component counts and complex tap counts.

SPT objectives and constraints support complex components with a selector of
`both` (default), `real`, or `imag`. The total adds digits of selected components;
per-coefficient budgets apply separately to each component, not to their sum in
one complex tap. FIR counts independent symmetry pairs once; Farrow retains
local-tap counts, including copies. Selected unfixed components need finite
native bounds and fixed-point grids. Keep digit keys distinct across components
and share models between objectives and constraints. Preserve component selectors
in conversions. This is a digit count, not a complex multiplier hardware model.
See [complex SPT tests](lib/test/test_complex_spt.py).
