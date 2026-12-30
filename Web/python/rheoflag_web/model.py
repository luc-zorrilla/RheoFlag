"""Shared browser forward model helpers.

`engine.py` (forward lab) and `inference_runner.py` (inverse lab) both build
simulation inputs here, so both modes execute exactly the same model.
Fixed browser parameters: N=10, k0=1e12, gamma=2, T_sim_max=30. The default
time-grid start is T_min=0 for the forward lab; inverse observations may pass
a per-simulation `T_min` (for example the [10 T0, 20 T0] measurement window).
Dynamic runs support N_T in [2, 1000]. Forward calls may pass a single `tau`
(then tau_b = tau_s = tau / 2) or the legacy split `tau_b`/`tau_s` keys used
by the inference runner.
"""

from __future__ import annotations

import numpy as np

from .physics import (
    ProximalBend,
    SecondBend,
    StraightLine,
    ViscoElasticFilament_FlowParams_ScalarBending,
)

FIXED = {"N": 10, "k0": 1e12, "gamma": 2.0, "T_min": 0.0, "T_sim_max": 30.0}
MAX_N_T = 1000
INITIAL_KINDS = ("Straight", "Bent", "Proximal bend", "Second bend")
MUTABLE_INTERNAL = ("Sp4", "Beta", "tau_b", "tau_s")


def _f(params: dict, key: str) -> float:
    try:
        v = float(params[key])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Missing or invalid parameter: {key}") from exc
    if not np.isfinite(v):
        raise ValueError(f"Parameter {key} must be finite, got {v}.")
    return v


def initial_state(N: int, kind: str, stored_state=None) -> np.ndarray:
    """Return the (N+2,) model state vector for an initial condition.

    ``Bent`` is not computed here in the browser; it must be supplied from the
    versioned asset generated from the first preset's static solution.
    """
    if kind == "Straight":
        return StraightLine(N)
    if kind == "Bent":
        if stored_state is None:
            raise ValueError(
                "The Bent initial condition requires its stored initial_state "
                "vector."
            )
        try:
            state = np.asarray(stored_state, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("initial_state must be a numeric vector.") from exc
        if state.ndim != 1 or state.size != N + 2:
            raise ValueError(
                f"initial_state must contain {N + 2} values, got shape {state.shape}."
            )
        if not np.isfinite(state).all():
            raise ValueError("initial_state must contain only finite values.")
        return state.copy()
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
    values = {k: _f(params, k) for k in ("Beta", "A", "w0", "psi")}
    has_tau = "tau" in params
    has_split_tau = "tau_b" in params or "tau_s" in params
    if has_tau and has_split_tau:
        raise ValueError("Specify either tau or tau_b/tau_s, not both.")
    if has_tau:
        tau = _f(params, "tau")
        if tau < 0:
            raise ValueError("tau must be >= 0.")
        tau_b = tau / 2.0
        tau_s = tau / 2.0
    else:
        tau = None
        tau_b = _f(params, "tau_b")
        tau_s = _f(params, "tau_s")
        if tau_b < 0:
            raise ValueError("tau_b must be >= 0.")
        if tau_s < 0:
            raise ValueError("tau_s must be >= 0.")
    for k in ("Beta", "A", "w0"):
        if values[k] < 0:
            raise ValueError(f"{k} must be >= 0.")
    t_max = _f(params, "T_max")
    if t_max <= 0:
        raise ValueError("T_max must be > 0.")
    t_min = _f({"T_min": params.get("T_min", FIXED["T_min"])}, "T_min") if dynamic else 0.0
    if dynamic and t_min < 0:
        raise ValueError("T_min must be >= 0.")
    if dynamic and t_max <= t_min:
        raise ValueError("T_max must be greater than T_min in dynamic mode.")
    n_t = int(params.get("N_T", 200))
    if dynamic and not (2 <= n_t <= MAX_N_T):
        raise ValueError(f"N_T must be between 2 and {MAX_N_T} in dynamic mode.")

    int_params = {
        "N": N,
        "Sp4": sp4,
        "k0": FIXED["k0"],
        "bool_EI": True,
        "Beta": values["Beta"],
        "tau_b": tau_b,
        "tau_s": tau_s,
        "gamma": FIXED["gamma"],
        "n_L": [0.0, 0.0],
        "m_L": 0.0,
        "X_0": initial_state(N, kind, params.get("initial_state")),
    }

    solver_options = params.get("solver_options")
    if solver_options is not None:
        if not isinstance(solver_options, dict):
            raise ValueError("solver_options must be a mapping.")
        solver_options = dict(solver_options)
        for key, value in solver_options.items():
            if value is None:
                continue
            if not isinstance(value, (int, float)) or not np.isfinite(float(value)):
                raise ValueError(f"solver_options[{key!r}] must be a finite number.")
            if key in ("rtol", "atol", "first_step", "max_step") and float(value) <= 0:
                if key in ("first_step", "max_step") and float(value) == 0:
                    continue
                raise ValueError(f"solver_options[{key!r}] must be > 0.")

    solver_method = str(params.get("solver_method") or "BDF")
    if dynamic:
        if solver_method not in ("BDF", "LSODA", "Radau", "RK23", "RK45", "DOP853"):
            raise ValueError(f"Unknown dynamic solver method: {solver_method!r}.")
        t_eval = np.linspace(t_min, t_max, n_t)
        sim_params = {"T_span": (t_min, t_max), "T_eval": t_eval,
                      "method": solver_method, "T_sim_max": FIXED["T_sim_max"]}
        if solver_options:
            sim_params["solver_options"] = solver_options
        w0 = values["w0"]
    else:
        t_eval = np.array([t_max], dtype=float)
        sim_params = {"T_span": (t_max, t_max), "T_eval": t_eval,
                      "method": "hybr", "T_sim_max": FIXED["T_sim_max"]}
        if solver_options:
            sim_params["solver_options"] = solver_options
        w0 = 0.0

    ext_params = {"Lambdas": None, "Zetas": None, "A": values["A"],
                  "w0": w0, "psi": values["psi"]}

    result_params = {
        **FIXED, **values, "Sp4": sp4, "tau_b": tau_b, "tau_s": tau_s,
        "T_min": float(t_min), "T_max": t_max, "N_T": int(n_t),
        "dynamic": dynamic, "w0": w0, "initial_kind": kind,
        "solver_method": "hybr" if not dynamic else solver_method,
    }
    if solver_options:
        result_params["solver_options"] = dict(solver_options)
    if tau is not None:
        result_params["tau"] = tau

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
        "params": result_params,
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
