"""Qt-free simulation adapter around the viscoelastic filament model."""

from dataclasses import dataclass
import time

import numpy as np

from rheoflag.filament import (
    ProximalBend,
    StraightLine,
    ViscoElasticFilament_FlowParams_ScalarBending,
)


@dataclass
class SimulatedTrace:
    time: np.ndarray       # (n_t,)
    nodes: np.ndarray      # (n_t, N+1, 2)
    theta: np.ndarray      # (n_t, N)
    states: np.ndarray     # (N+2, n_t)
    static: bool
    elapsed_s: float
    params: dict


def initial_state(N: int, kind: str = "Proximal bend"):
    if kind == "Straight":
        return StraightLine(N)
    if kind == "Proximal bend":
        return ProximalBend(N)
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
) -> SimulatedTrace:
    """Run one forward simulation and return centerlines for all frames."""
    started = time.perf_counter()
    N = int(params["N"])
    dynamic = bool(params.get("dynamic", False))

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
        "X_0": initial_state(N, initial_kind),
    }

    n_t = max(2, int(params.get("N_T", params.get("n_samples", 200))))
    t_min = float(params.get("T_min", 0.0))
    t_max = float(params.get("T_max", params.get("T_end", 10.0)))
    if t_max <= t_min:
        raise ValueError("T_max must be greater than T_min.")

    t_sim_max = max(0.01, float(params.get("T_sim_max", 20.0)))

    if dynamic:
        t_eval = np.linspace(t_min, t_max, n_t)
        sim_params = {
            "T_span": (t_min, t_max),
            "T_eval": t_eval,
            "method": "BDF",
            "T_sim_max": t_sim_max,
        }
        w0 = float(params["w0"])
    else:
        # A single output time selects the equilibrium root solver when the
        # flow is time-independent. Static mode ignores the flow frequency.
        t_eval = np.array([t_max], dtype=float)
        sim_params = {
            "T_span": (t_max, t_max),
            "T_eval": t_eval,
            "method": "hybr",
            "T_sim_max": t_sim_max,
        }
        w0 = 0.0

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
    values = result.get("value") if isinstance(result, dict) else None
    if values is None:
        raise RuntimeError("Simulation aborted before producing output.")

    array = np.asarray(values, dtype=float)
    if not np.isfinite(array).all():
        raise RuntimeError("Simulation failed or returned non-finite values.")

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
        params={**dict(params), "N": N, "dynamic": dynamic, "w0": w0},
    )
