# Changelog

All notable changes to fird are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and fird follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Added `fird.export` writers for FIR coefficient files (COE and TXT) and FPGA
  memory images (MIF and MEM), also available as `FIRDesigner` methods.
- Added the `Norm` enum, available as `from fird import Norm`. Farrow coefficient
  objectives and constraints accept `Norm.L1` (default), `Norm.L2`, and
  `Norm.NONZERO` or their lowercase strings. `Norm.L0` is an alias for
  `Norm.NONZERO`. The `norm` attribute now stores the enum member.
  Use `.norm.value` for the string.
- Added the `SharingApproach` enum, available as `from fird import SharingApproach`.
  `SharingConfig` accepts `SharingApproach.CSD`, `SharingApproach.ORDERED`
  (default), and `SharingApproach.HYPERGRAPH` or their lowercase strings.
  `config.approach` now returns the enum member. Use `config.approach.value`
  for the string. The named sharing configurations remain available.
- Added the `CoefficientDomain` enum, available as `from fird import CoefficientDomain`.
  The `coefficient_domain` argument accepts `CoefficientDomain.REAL` (default)
  and `CoefficientDomain.COMPLEX` as well as `"real"` and `"complex"`.
  Designers, bound solvers, coefficient banks and views now store enum
  members. Use `.coefficient_domain.value` for the string.
- Added the `Phase` enum, available as `from fird import Phase`. Magnitude-only
  FIR designs accept `Phase.UNRESTRICTED` and `Phase.MINIMUM` as well as
  `"unrestricted"` and `"minimum"`. `FIRDesigner.phase` returns the enum member
  or `None` outside magnitude-only design.
- Added the `MagnitudeFormulation` enum, available as
  `from fird import MagnitudeFormulation`. The `magnitude_formulation` argument
  accepts `AUTO`, `AUTOCORRELATION`, and `TAPS` or their lowercase strings.
  `FIRDesigner.magnitude_formulation` returns the resolved enum member, or
  `None` outside magnitude-only design.
- Added the `Symmetry` enum, available as `from fird import Symmetry`.
  Symmetry arguments accept enum members or strings, such as
  `symmetry=Symmetry.ODD` or `symmetry="odd"`. Stored symmetries and fast FIR
  classifications are enum members. Use `.value` for the string.
- All `solve()` methods now accept `assert_optimal=True` to have Pyomo raise
  `RuntimeError` on nonoptimal termination. The default is `False`. Coefficient
  bounds and multirate fits still require optimal termination in either mode.
- `PiecewiseFunctionObjective` minimizes sampled peak error using one target
  and weight function per band or a single shared function.
- `PowerLeastSquaresConstraint` and `PiecewiseLinearPowerLeastSquaresConstraint`
  bound the weighted sum of squared power errors in magnitude-only designs.
- `RaisedCosineLinearConstraint` bounds sampled peak amplitude error.
  `RaisedCosineQuadraticConstraint` and `RootRaisedCosineQuadraticConstraint`
  bound integrated squared amplitude error.

### Changed

- `PiecewiseLinearObjective.to_constraint()` now returns a
  `PiecewiseLinearConstraint`, and `PiecewiseLinearConstraint.to_objective()`
  returns a `PiecewiseLinearObjective`. Both retain the original bands and
  sample counts.
- `PiecewiseFunctionConstraint` and `PiecewiseFunctionObjective` convert to
  each other without resampling. Conversions of `FunctionLinearConstraint`
  and `FunctionLinearObjective` also retain each band's samples.
- Raised-cosine linear and quadratic objectives and the root-raised-cosine
  quadratic objective now convert to their dedicated constraints and back.
- `PiecewiseLinearMagnitudeMinimaxObjective.to_constraint()` now returns a
  `PiecewiseLinearMagnitudeBoundsConstraint`.

### Fixed

- Plots of piecewise targets, bounds, and response errors no longer connect
  the passband and stopband across an unspecified transition. Converted
  specifications also keep distinct targets at shared band edges.

### Removed

- Removed the `even_symmetry` keyword and attribute from the FIR APIs.
  Replace `even_symmetry=True` with `symmetry="even"` and
  `even_symmetry=False` with `symmetry="odd"`. To check for even symmetry,
  use `.symmetry is Symmetry.EVEN`.

## [0.1.0] - 2026-12-16

Initial release.

### Added

- Design real and complex FIR and Farrow filters using minimax and least-squares
  objectives, with continuous or fixed-point coefficients.
- Specify complex responses, magnitude masks, and time-domain constraints.
- Optimize multiple filters together, including multistage and multirate
  systems, filter banks, and fast FIR structures.
- Compute coefficient bounds and minimize implementation costs such as the
  number of nonzero taps or signed-power-of-two terms.
- Solve Pyomo models with automatic selection between HiGHS and SCIP, or
  supply a compatible solver.

[Unreleased]: https://github.com/oscargus/fird/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/oscargus/fird/releases/tag/v0.1.0
