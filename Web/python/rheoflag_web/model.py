"""Shared browser forward model helpers.

`engine.py` (forward lab) and `inference_runner.py` (inverse lab) both build
simulation inputs here, so both modes execute exactly the same model.
Fixed browser parameters: N=10, k0=1e12, gamma=2, T_min=0, T_sim_max=60.
"""

from __future__ import annotations

import numpy as np

from .physics import (
    ProximalBend,
    SecondBend,
    StraightLine,
    ViscoElasticFilament_FlowParams_ScalarBending,
)

FIXED = {"N": 10, "k0": 1e12, "gamma": 2.0, "T_min": 0.0, "T_sim_max": 60.0}
MAX_N_T = 500
INITIAL_KINDS = ("Straight", "Proximal bend", "Second bend")
MUTABLE_INTERNAL = ("Sp4", "Beta", "tau_b", "tau_s")


def _f(params: dict, key: str) -> float:
    try:
        v = float(params[key])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Missing or invalid parameter: {key}") from exc
    if not np.isfinite(v):
        raise ValueError(f"Parameter {key} must be finite, got {v}.")
    return v


def initial_state(N: int, kind: str) -> np.ndarray:
    if kind == "Straight":
        return StraightLine(N)
    if kind == "Proximal bend":
        return ProximalBend(N)
    if kind == "Second bend":
        return SecondBend(N)
    raise ValueError(f"Unknown initial condition: {kind!r}. Expected one of {INITIAL_KINDS}.")


def states_to_geometry(states: np.ndarray, N: int):
    """(N+2, n_t) states -> nodes (n_t, N+1, 2), angles (n_t, N)."""
    base = states[:2].T
    angles = np.cumsum(states[2:], axis=0).T
    segments = np.stack([np.cos(angles), np.sin(angles)], axis=-1)
    relative = np.cumsum(segments, axis=1)
    nodes = np.empty((states.shape[1], N + 1, 2), dtype=float)
    nodes[:, 0, :] = base
    nodes[:, 1:, :] = base[:, None, :] + relative
    return nodes, angles


def build_case(params: dict) -> dict:
    """Validate a physical parameter dict and build full simulation inputs.

    Returns a dict with int_params, ext_params, sim_params, time_values and
    metadata. The parameter contract matches the forward lab and desktop model.
    """
    N = FIXED["N"]
    dynamic = bool(params.get("dynamic", True))
    kind = str(params.get("initial_kind", "Proximal bend"))

    sp4 = _f(params, "Sp4")
    if sp4 <= 0:
        raise ValueError("Sp4 must be positive.")
    values = {k: _f(params, k) for k in ("Beta", "tau_b", "tau_s", "A", "w0", "psi")}
    for k in ("Beta", "tau_b", "tau_s", "A", "w0"):
        if values[k] < 0:
            raise ValueError(f"{k} must be >= 0.")
    t_max = _f(params, "T_max")
    if t_max <= 0:
        raise ValueError("T_max must be > 0.")
    n_t = int(params.get("N_T", 200))
    if dynamic and not (2 <= n_t <= MAX_N_T):
        raise ValueError(f"N_T must be between 2 and {MAX_N_T} in dynamic mode.")

    int_params = {
        "N": N,
        "Sp4": sp4,
        "k0": FIXED["k0"],
        "bool_EI": True,
        "Beta": values["Beta"],
        "tau_b": values["tau_b"],
        "tau_s": values["tau_s"],
        "gamma": FIXED["gamma"],
        "n_L": [0.0, 0.0],
        "m_L": 0.0,
        "X_0": initial_state(N, kind),
    }

    if dynamic:
        t_eval = np.linspace(FIXED["T_min"], t_max, n_t)
        sim_params = {"T_span": (FIXED["T_min"], t_max), "T_eval": t_eval,
                      "method": "BDF", "T_sim_max": FIXED["T_sim_max"]}
        w0 = values["w0"]
    else:
        t_eval = np.array([t_max], dtype=float)
        sim_params = {"T_span": (t_max, t_max), "T_eval": t_eval,
                      "method": "hybr", "T_sim_max": FIXED["T_sim_max"]}
        w0 = 0.0

    ext_params = {"Lambdas": None, "Zetas": None, "A": values["A"],
                  "w0": w0, "psi": values["psi"]}

    return {
        "int_params": int_params,
        "ext_params": ext_params,
        "sim_params": sim_params,
        "time_values": t_eval,
        "N": N,
        "dynamic": dynamic,
        "static": not dynamic,
        "initial_kind": kind,
        "expected_n_t": n_t if dynamic else 1,
        "params": {**FIXED, **values, "Sp4": sp4, "T_max": t_max,
                   "N_T": int(n_t), "dynamic": dynamic, "w0": w0,
                   "initial_kind": kind},
    }


def simulate_states(int_params: dict, ext_params: dict, sim_params: dict, N: int) -> np.ndarray:
    """Run one forward simulation and return states with shape (N+2, n_t)."""
    model = ViscoElasticFilament_FlowParams_ScalarBending(
        int_params=int_params, ext_params=ext_params, sim_params=sim_params)
    result = model.simulate_single()
    vals = result.get("value") if isinstance(result, dict) else None
    if vals is None:
        raise RuntimeError(
            "Simulation aborted (time limit or solver failure). "
            "Try milder parameters or a shorter T_max."
        )
    array = np.asarray(vals, dtype=float)
    if array.size == 0 or not np.isfinite(array).all():
        raise RuntimeError(
            "Simulation failed or returned non-finite values. "
            "For static mode, the root may have converged to an unstable "
            "equilibrium — try the Straight initial condition."
        )
    if array.ndim == 1:
        return array[:, None]
    if array.shape[0] != N + 2 and array.shape[1] == N + 2:
        return array.T
    return array


class FlowModel:
    """Model-class adapter consumed by the desktop ``InferenceEngine``."""

    def __init__(self, int_params: dict, ext_params: dict, sim_params: dict):
        self.int_params = int_params
        self.ext_params = ext_params
        self.sim_params = sim_params
        self.N = int(int_params["N"])

    def simulate_single(self) -> dict:
        try:
            states = simulate_states(
                self.int_params, self.ext_params, self.sim_params, self.N)
            return {"value": states, "shape": states.shape}
        except Exception:
            # Failed/unstable trials must not abort an optimization; they score
            # as an invalid loss and are excluded by the engine objective.
            return {"value": np.array([np.nan]), "shape": np.array([np.nan])}


def simulate_case(params: dict) -> dict:
    """Build and simulate one physical case, returning states + geometry."""
    case = build_case(params)
    states = simulate_states(
        case["int_params"], case["ext_params"], case["sim_params"], case["N"])
    time_values = case["time_values"][: states.shape[1]]
    nodes, angles = states_to_geometry(states, case["N"])
    return {"case": case, "states": states, "time": time_values,
            "nodes": nodes, "theta": angles}
