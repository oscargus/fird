# FIRd

[Documentation](https://oscargus.github.io/fird/)

FIRd /fɜːrd/ is a Python toolbox for designing FIR and Farrow filters through mathematical
optimization. It separates the [**objective**](docs/api/objective.rst), what to
minimize, from [**constraints**](docs/api/constraint.rst), requirements the design
must satisfy.

Use it to minimize approximation error for a given coefficient budget, or to
minimize implementation complexity while meeting a response specification.
It is also possible to combine approximation error with implementation complexity,
although that should only be used in rare circumstances and is subject to weighting
the error sources explicitly.
Coefficients can be continuous or optimized directly on a fixed-point grid.

## Features

- Linear-phase FIR filters with symmetric or antisymmetric coefficients.
- Minimax response design and analytically integrated weighted squared-error
  objectives.
- Coefficient bounds, fixed coefficients, coefficient norms, and sparsity controls.
- Farrow filters with independently chosen subfilter lengths, tap offsets,
  symmetry, and fractional-bit precision.
- Joint optimization of Farrow branches with weighted complex-error bounds,
  least-squares objectives, or integrated stopband energy.
- Pyomo models with HiGHS and SCIP included as dependencies, and support for
  other compatible Pyomo solvers.

Nonzero tap count is a useful complexity measure; it does not necessarily equal
the number of unique multipliers in a particular hardware implementation.

## Installation

Requires **Python 3.10 or later**. Install from a checkout:

```sh
git clone https://github.com/oscargus/fird.git
cd fird
python -m pip install .
```

The installation includes [NumPy](https://numpy.org/),
[Pyomo](https://pyomo.readthedocs.io/en/stable/),
[HiGHS](https://highs.dev/) through [highspy](https://pypi.org/project/highspy/),
[SCIP](https://www.scipopt.org/) through
[PySCIPOpt](https://pyscipopt.readthedocs.io/en/stable/), and
[APyTypes](https://apytypes.org/). Plotting examples additionally use
[Matplotlib](https://matplotlib.org/stable/) and
[mplsignal](https://mplsignal.readthedocs.io/en/stable/); install the
documentation dependencies to run them:

```sh
python -m pip install ".[docs]"
```

Documentation builds and graphical filter representations also require the
Graphviz application, with its `dot` executable on `PATH`. On Debian or Ubuntu,
install it with:

```sh
sudo apt-get update
sudo apt-get install graphviz
```

## Design an FIR filter

Design a 32-tap lowpass filter with unity passband gain, minimizing the largest
amplitude error in the specified bands:

```python
import pyomo.environ as pyo

from fird.designer import FIRDesigner
from fird.objective import PiecewiseLinearObjective

objective = PiecewiseLinearObjective(
    bounds=[0, 0.3, 0.5, 1],
    desired_values=[1, 1, 0, 0],
    points=200,
)
designer = FIRDesigner(31, objective)
pyo.assert_optimal_termination(designer.solve())

h = designer.get_impulse_response()
peak_error = designer.objective_value
```

Frequencies are normalized so that **1 is Nyquist**. The interval from 0.3 to
0.5 is an unconstrained transition band. The first argument to
[FIRDesigner](lib/fird/designer.py) is
the filter **order**, so order 31 gives 32 taps.

Set `fractional_bits=10` on the designer to optimize coefficients that are
integer multiples of 2⁻¹⁰. Frequency specifications describe a unity-gain
response by default. For a scaled coefficient response, use `gain`; returned
coefficients retain that gain and their specified fixed-point grid.

Add hard requirements through the designer's `constraints` argument. For
example, combine a passband ripple bound with minimum integrated stopband
energy, as shown in the [stopband-energy example](examples/minimizestopbandenergy.py).

## Design a Farrow filter

A Farrow filter evaluates a polynomial in a variable delay parameter, with one
FIR subfilter per polynomial power. All subfilter coefficients are optimized
jointly, with $H\left(z,\mu\right)=\sum_{p=0}^{P}\mu^p C_p\left(z\right)$.

```python
import numpy as np
import pyomo.environ as pyo

from fird.bound import FarrowBound
from fird.designer import FarrowDesigner
from fird.farrow import (
    FarrowDCConstraint,
    FarrowMinimaxObjective,
)

objective = FarrowMinimaxObjective(
    frequencies=np.linspace(0, 0.6, 13),
    delays=np.linspace(-0.5, 0.5, 5),
)
designer = FarrowDesigner(
    lengths=[5, 3, 3],
    objective=objective,
    constraints=FarrowDCConstraint(),
    bounds=FarrowBound(lower=-2, upper=2),
    tap_offsets=[0, 1, 1],
    symmetry="alternating",
)
pyo.assert_optimal_termination(designer.solve())

subfilters = designer.get_subfilters()
h = designer.get_impulse_response(delay=0.25)
```

Here the three branches have lengths 5, 3, and 3, forming a degree-two
polynomial. Their offsets align all branch centers at sample 2. The default
target delay is therefore `2 + mu` samples, with `mu` spanning −0.5 to 0.5.
The evaluated impulse response above targets 2.25 samples of delay.

Unlike [FIRDesigner](lib/fird/designer.py),
[FarrowDesigner](lib/fird/farrow.py) takes tap **lengths**, not filter orders.
Its `fractional_bits` argument accepts a single precision for all branches or
a sequence such as `[10, 8, 8]`. Explicit complex targets and weights can vary
with both frequency and delay.

See the [Farrow guide](docs/api/farrow.rst) and
[error–complexity example](examples/farrowcomplexity.py) for details, including
minimizing nonzero taps under an error bound.

## Solvers and numerical accuracy

The default solver is selected from the model:

| Model | Default solver |
| --- | --- |
| Linear objective and constraints, continuous or integer coefficients | [HiGHS](https://highs.dev/) |
| Quadratic objective with linear constraints, continuous coefficients | [HiGHS](https://highs.dev/) |
| Quadratic objective with integer coefficients, or quadratic Farrow constraints | [SCIP](https://www.scipopt.org/) |

Override the default by passing a Pyomo solver name or a configured solver
instance to `designer.solve(...)`. See
[Pyomo's solver guide](https://pyomo.readthedocs.io/en/stable/getting_started/solvers.html)
for compatible solvers and installation instructions. Alternative solvers must
be installed and, where applicable, licensed separately.

Always inspect termination before using a solution; the examples use
`pyo.assert_optimal_termination(...)`. Integer designs can take substantially
longer than continuous designs. Solver tolerances, coefficient scaling, and
problem conditioning affect the numerical result.

Sampled response specifications apply **at the supplied frequencies and
delays**. Validate the response on a denser independent grid when bounds
between design points matter. Analytic integral objectives do not themselves
impose peak-error bounds.

## Examples and documentation

- [Simple lowpass design](examples/lowpassfilter.py)
- [Fixed-point coefficients](examples/finitewordlengthdesign.py)
- [Sparse FIR design](examples/sparsefilterdesign.py)
- [Minimum stopband energy with bounded passband ripple](examples/minimizestopbandenergy.py)
- [Farrow error and complexity tradeoffs](examples/farrowcomplexity.py)
- [Online documentation and API reference](https://oscargus.github.io/fird/)
- [Documentation source](docs/index.rst)
- [FIR designer API](docs/api/designer.rst)
- [Farrow design guide and API](docs/api/farrow.rst)

## Development and benchmarks

Install an editable checkout and run the tests with
[pytest](https://docs.pytest.org/en/stable/):

```sh
python -m pip install -e ".[test]"
python -m pytest lib/test
```

The test and documentation extras both include the Graphviz Python package.
Install the Graphviz application as described above to run the SVG rendering
tests; these tests skip when `dot` is unavailable. CI installs Graphviz and
checks `dot -V` before running tests and building documentation.

Run the solver benchmarks after installing the documentation dependencies:

```sh
python benchmarks/run_benchmarks.py --solvers highs scip_direct
```

The benchmark suite covers LP, MILP, QP, MIQP, and Farrow designs with continuous
and fixed-point coefficients. It writes timing plots and JSON results, recording
unsupported cases and time limits separately. See the
[benchmark guide](docs/benchmarks.rst) for model definitions and command options.

The project is under active development and its API may change. Please report
bugs or discuss proposed features through the
[issue tracker](https://github.com/oscargus/fird/issues).

## License

Copyright © 2025–2026 Oscar Gustafsson. Released under the
[MIT License](LICENSE.txt).
