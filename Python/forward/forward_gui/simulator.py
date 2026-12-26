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
        sim_params = {
            "T_span": (t_min, t_max),
            "T_eval": t_eval,
            "method": method,
            "T_sim_max": t_sim_max,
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
        sim_params = {
            "T_span": (0.0, 0.0),
            "T_eval": t_eval,
            "method": method,
            "T_sim_max": t_sim_max,
        }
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
