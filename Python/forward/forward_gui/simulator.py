"""Qt-free simulation adapter around the viscoelastic filament model."""

from dataclasses import dataclass
import math
import time

import numpy as np

from models.filament import (
    ProximalBend,
    SecondBend,
    StraightLine,
    ViscoElasticFilament_FlowParams_ScalarBending,
)
from .initial_position import validate_x0
from .schema import (
    DEFAULT_DYNAMIC_SOLVER,
    DEFAULT_STATIC_SOLVER,
    DYNAMIC_SOLVER_METHODS,
    STATIC_SOLVER_METHODS,
)

# Guard against accidentally launching an enormous dynamic time grid.
MAX_SIMULATION_SAMPLES = 1_000_000


@dataclass
class SimulatedTrace:
    time: np.ndarray       # (n_t,)
    nodes: np.ndarray      # (n_t, N+1, 2)
    theta: np.ndarray      # (n_t, N)
    states: np.ndarray     # (N+2, n_t)
    static: bool
    elapsed_s: float
    params: dict
    warning: str | None = None
    verbose: str = ""

    # -- generic trace protocol -------------------------------------------
    def frame_count(self) -> int:
        return int(self.nodes.shape[0])

    def frame(self, index: int):
        from model_api.trace import TraceFrame
        idx = int(index)
        n = self.frame_count()
        if n <= 0:
            raise IndexError("trace has no frames")
        if idx < 0:
            idx += n
        if idx < 0 or idx >= n:
            raise IndexError(f"frame index {index} out of range for {n} frames")
        time_value = float(self.time[idx]) if self.time.size else 0.0
        return TraceFrame(
            index=idx,
            time=time_value,
            data={
                "nodes": self.nodes[idx],
                "theta": self.theta[idx],
                "state": self.states[:, idx],
            },
        )

    def channel(self, name: str):
        key = str(name)
        if key in ("time", "t"):
            return self.time
        if key == "nodes":
            return self.nodes
        if key == "theta":
            return self.theta
        if key in ("states", "state"):
            return self.states
        params = getattr(self, "params", {}) or {}
        if key in params:
            return params[key]
        raise KeyError(f"Unknown trace channel: {name!r}")


def initial_state(
    N: int,
    kind: str = "Proximal bend",
    initial_position=None,
) -> np.ndarray:
    if initial_position is not None:
        return validate_x0(initial_position, int(N))
    if kind == "Straight":
        return StraightLine(N)
    if kind == "Proximal bend":
        return ProximalBend(N)
    if kind == "Second bend":
        return SecondBend(N)
    if kind == "Custom script":
        raise ValueError(
            "Custom initial position requires an explicit initial_position vector."
        )
    raise ValueError(f"Unknown initial condition: {kind}")


def states_to_geometry(states: np.ndarray, N: int):
    """Convert X_Np2 states (N+2, n_t) into centerlines and absolute angles."""
    base = states[:2].T                                      # (n_t, 2)
    angles = np.cumsum(states[2:], axis=0).T                 # (n_t, N)

    segments = np.stack(
        [np.cos(angles), np.sin(angles)], axis=-1
    )                                                        # (n_t, N, 2)
    relative = np.cumsum(segments, axis=1)                   # (n_t, N, 2)

    nodes = np.empty((states.shape[1], N + 1, 2), dtype=float)
    nodes[:, 0, :] = base
    nodes[:, 1:, :] = base[:, None, :] + relative
    return nodes, angles


def _positive_float_option(params: dict, key: str, label: str):
    """Return a positive numeric option, or None when omitted/unset."""
    if key not in params or params[key] is None:
        return None
    try:
        value = float(params[key])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a number.") from exc
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{label} must be greater than zero.")
    return value


def _nonnegative_step_option(params: dict, key: str, label: str):
    """Return a positive step size; zero means automatic/unbounded."""
    if key not in params or params[key] is None:
        return None
    try:
        value = float(params[key])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a number.") from exc
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{label} must be zero or greater.")
    return value if value > 0.0 else None


def _work_limit_option(params: dict) -> int:
    raw = params.get("solver_work_limit", 0)
    if raw is None:
        return 0
    try:
        value = float(raw)
        if not math.isfinite(value) or value < 0.0:
            raise ValueError
        work = int(round(value))
    except (TypeError, ValueError) as exc:
        raise ValueError("Solver work limit must be a non-negative integer.") from exc
    return work


def run_simulation(
    params: dict,
    initial_kind: str = "Proximal bend",
    initial_position=None,
) -> SimulatedTrace:
    """Run one forward simulation and return centerlines for all frames."""
    started = time.perf_counter()
    N = int(params["N"])
    dynamic = bool(params.get("dynamic", False))
    x0 = initial_state(N, initial_kind, initial_position)

    int_params = {
        "N": N,
        "Sp4": float(params["Sp4"]),
        "k0": float(params["k0"]),
        "bool_EI": True,
        "Beta": float(params["Beta"]),
        "tau_b": float(params["tau_b"]),
        "tau_s": float(params["tau_s"]),
        "gamma": float(params["gamma"]),
        "n_L": [0.0, 0.0],
        "m_L": 0.0,
        "X_0": x0,
    }

    t_sim_max = max(1e-12, float(params.get("T_sim_max", 20.0)))

    if dynamic:
        method = str(params.get("solver_method") or DEFAULT_DYNAMIC_SOLVER)
        if method not in DYNAMIC_SOLVER_METHODS:
            raise ValueError(
                f"Unknown dynamic solver method {method!r}; expected one of "
                f"{', '.join(DYNAMIC_SOLVER_METHODS)}."
            )
        n_t = int(round(float(params.get("N_T", params.get("n_samples", 200)))))
        if n_t < 2:
            raise ValueError("N_T must be at least 2.")
        if n_t > MAX_SIMULATION_SAMPLES:
            raise ValueError(
                f"N_T={n_t} exceeds the safe limit of "
                f"{MAX_SIMULATION_SAMPLES} samples for the dynamic solver."
            )
        t_min = float(params.get("T_min", 0.0))
        t_max = float(params.get("T_max", params.get("T_end", 10.0)))
        if not (math.isfinite(t_min) and math.isfinite(t_max)):
            raise ValueError("T_min and T_max must be finite.")
        if t_max <= t_min:
            raise ValueError("T_max must be greater than T_min.")
        t_eval = np.linspace(t_min, t_max, n_t)
        solver_options = {}
        rtol = _positive_float_option(
            params, "solver_rtol", "Relative tolerance"
        )
        atol = _positive_float_option(
            params, "solver_atol", "Absolute tolerance"
        )
        max_step = _nonnegative_step_option(
            params, "solver_max_step", "Maximum solver step"
        )
        first_step = _nonnegative_step_option(
            params, "solver_first_step", "Initial solver step"
        )
        if rtol is not None:
            solver_options["rtol"] = rtol
        if atol is not None:
            solver_options["atol"] = atol
        if max_step is not None:
            solver_options["max_step"] = max_step
        if first_step is not None:
            solver_options["first_step"] = first_step
        sim_params = {
            "T_span": (t_min, t_max),
            "T_eval": t_eval,
            "method": method,
            "T_sim_max": t_sim_max,
            "solver_options": solver_options,
        }
        w0 = float(params["w0"])
        effective_t = {
            "T_min": t_min,
            "T_max": t_max,
            "N_T": n_t,
            "dT": float((t_max - t_min) / max(1, n_t - 1)),
        }
    else:
        method = str(params.get("solver_method") or DEFAULT_STATIC_SOLVER)
        if method not in STATIC_SOLVER_METHODS:
            raise ValueError(
                f"Unknown static solver method {method!r}; expected one of "
                f"{', '.join(STATIC_SOLVER_METHODS)}."
            )
        # Static equilibrium ignores the (disabled) time-grid controls.  A
        # single zero evaluation time makes the flow time-independent and the
        # model uses its root solver instead of integrating in time.
        t_eval = np.array([0.0], dtype=float)
        solver_tol = _positive_float_option(
            params, "solver_tol", "Solver tolerance"
        )
        work_limit = _work_limit_option(params)
        solver_options = {}
        if work_limit > 0:
            if method in ("hybr", "df-sane"):
                solver_options["maxfev"] = work_limit
            else:
                solver_options["maxiter"] = work_limit
        sim_params = {
            "T_span": (0.0, 0.0),
            "T_eval": t_eval,
            "method": method,
            "T_sim_max": t_sim_max,
            "solver_options": solver_options,
        }
        if solver_tol is not None:
            sim_params["solver_tol"] = solver_tol
        w0 = 0.0
        effective_t = {
            "T_min": 0.0,
            "T_max": 0.0,
            "N_T": 1,
            "dT": 0.0,
        }

    ext_params = {
        "Lambdas": None,
        "Zetas": None,
        "A": float(params["A"]),
        "w0": w0,
        "psi": float(params["psi"]),
    }

    model = ViscoElasticFilament_FlowParams_ScalarBending(
        int_params=int_params,
        ext_params=ext_params,
        sim_params=sim_params,
    )
    result = model.simulate_single()
    warning = None
    error = None
    if isinstance(result, dict):
        warning = result.get("warning")
        error = result.get("error")
        values = result.get("value")
    else:
        values = result
    if values is None:
        raise RuntimeError(error or "Simulation aborted before producing output.")

    array = np.asarray(values, dtype=float)
    if not np.isfinite(array).all():
        raise RuntimeError(error or "Simulation failed or returned non-finite values.")

    if array.ndim == 1:
        states = array[:, None]
        time_values = t_eval[:1]
        static = True
    else:
        states = array
        if states.shape[0] != N + 2 and states.shape[1] == N + 2:
            states = states.T
        time_values = t_eval[: states.shape[1]]
        static = False

    nodes, angles = states_to_geometry(states, N)
    return SimulatedTrace(
        time=time_values,
        nodes=nodes,
        theta=angles,
        states=states,
        static=static,
        elapsed_s=time.perf_counter() - started,
        params={
            **dict(params),
            **effective_t,
            "N": N,
            "dynamic": dynamic,
            "solver_method": method,
            "w0": w0,
            "X_0": x0.tolist(),
            "initial_kind": initial_kind,
        },
        warning=str(warning) if warning else None,
    )
