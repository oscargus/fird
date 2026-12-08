"""Transfer coefficient initializations to solver-specific start interfaces."""

import numpy as np
import numpy.typing as npt
import pyomo.environ as pyo
from pyomo.contrib.solver.common.base import LegacySolverWrapper
from pyomo.contrib.solver.solvers.highs import Highs
from pyomo.contrib.solver.solvers.scip.scip_direct import ScipDirect
from pyomo.core.expr.calculus.derivatives import Modes, differentiate
from pyomo.core.expr.visitor import identify_variables
from pyomo.repn import generate_standard_repn

from fird._solution import _solution_value


class _ScipStart(LegacySolverWrapper, ScipDirect):
    """SCIP interface submitting continuous as well as integer initial values."""

    def _mipstart(self) -> None:
        values = [
            (var, target)
            for var, target in self._pyomo_var_to_solver_var_map.items()
            if var.value is not None
            and (self._start_ids is None or id(var) in self._start_ids)
        ]
        complete = len(values) == len(self._pyomo_var_to_solver_var_map) and (
            self._obj_var is None or self._start_ids is None
        )
        solution = (
            self._solver_model.createSol()
            if complete
            else self._solver_model.createPartialSol()
        )
        for var, target in values:
            solution[target] = _solution_value(var)
        if self._obj_var is not None and self._start_ids is None:
            value = _solution_value(self._objective.expr, exception=False)
            if value is not None:
                solution[self._obj_var] = value
        self._solver_model.addSol(solution)


class _HighsStart(LegacySolverWrapper, Highs):
    """Submit only the selected coefficients, including continuous ones."""

    def _mipstart(self) -> None:
        if self.version()[:2] < (1, 8):
            super()._mipstart()
            return
        indices, values = [], []
        for key, index in self._pyomo_var_to_solver_var_map.items():
            var = self._vars[key][0]
            if key in self._start_ids and var.value is not None:
                indices.append(index)
                values.append(var.value)
        if indices:
            self._solver_model.setSolution(
                len(indices),
                np.asarray(indices, dtype=np.int32),
                np.asarray(values, dtype=float),
            )


def _start_solver(
    solver: object, start_ids: set[int] | None = None
) -> tuple[object, dict]:
    if isinstance(solver, ScipDirect):
        wrapper = _ScipStart
    elif start_ids is not None and isinstance(solver, Highs):
        wrapper = _HighsStart
    else:
        capable = getattr(solver, "warm_start_capable", None)
        if callable(capable) and capable():
            return solver, {"warmstart": True}
        # NL interfaces include current continuous values without a solve keyword.
        return solver, {}
    # A previous solve can add legacy call-only keys such as report_timing.
    config = solver.config.value()
    started = wrapper(**{key: config[key] for key in wrapper.CONFIG})
    started._start_ids = start_ids
    started.config.warmstart_discrete_vars = True
    return started, {}


def _initial_taps(
    values: npt.ArrayLike, length: int, *, complex_taps: bool = False
) -> np.ndarray:
    taps = np.asarray(values)
    if (
        taps.shape != (length,)
        or taps.dtype.kind not in "iufc"
        or not np.all(np.isfinite(taps))
    ):
        raise ValueError(
            f"initial_coefficients must be {length} finite numeric taps in causal order"
        )
    if not complex_taps and np.any(taps.imag != 0):
        raise ValueError("real designs require real initial_coefficients")
    return taps.astype(complex) if complex_taps else taps.real.astype(float)


def _seed_component(
    variables: pyo.Var, values: np.ndarray, fractional_bits: int | None
) -> None:
    scale = 2 ** (fractional_bits or 0)
    for var, value in zip(variables.values(), values, strict=True):
        if var.fixed:
            continue
        native = value * scale
        if fractional_bits is not None:
            native = round(native)
        if var.lb is not None:
            native = max(native, np.ceil(var.lb) if var.is_integer() else var.lb)
        if var.ub is not None:
            native = min(native, np.floor(var.ub) if var.is_integer() else var.ub)
        var.set_value(native)


def _initialize_epigraphs(model: pyo.ConcreteModel) -> None:
    """
    Initialize response error bounds after all physical coefficients are set.

    Parameters
    ----------
    model : :class:`~pyomo.core.base.PyomoModel.ConcreteModel`
        Model with initialized coefficients and response-error constraints.
        Error-envelope variables in this model and descendant blocks are
        updated to accommodate the current response.
    """
    epigraphs = {
        id(var): var
        for var in model.component_data_objects(pyo.Var)
        if var.parent_component().local_name.startswith(("delta", "maximum"))
    }
    if not epigraphs:
        return
    for var in epigraphs.values():
        var.set_value(max(0, var.lb or 0))
    # Minimax envelopes may depend on error variables in descendant blocks.
    for _ in range(len(epigraphs) + 1):
        changed = False
        for constraint in model.component_data_objects(pyo.Constraint, active=True):
            repn = generate_standard_repn(constraint.body, compute_values=True)
            if repn.is_linear():
                terms = zip(repn.linear_vars, repn.linear_coefs, strict=True)
            else:
                terms = (
                    (
                        var,
                        _solution_value(
                            differentiate(
                                constraint.body, wrt=var, mode=Modes.reverse_symbolic
                            ),
                            exception=False,
                        ),
                    )
                    for var in identify_variables(constraint.body)
                    if id(var) in epigraphs
                )
            for var, coef in terms:
                if id(var) not in epigraphs or not coef:
                    continue
                endpoint = constraint.upper if coef < 0 else constraint.lower
                if endpoint is None:
                    continue
                other = _solution_value(constraint.body, exception=False)
                if other is None:
                    continue
                needed = (_solution_value(endpoint) - other) / coef + _solution_value(
                    var
                )
                if needed > _solution_value(var):
                    var.set_value(needed)
                    changed = True
        if not changed:
            break
    for var in model.component_data_objects(pyo.Var):
        if var.fixed and var.value is None:
            var.set_value(var.lb if var.lb is not None else 0)
