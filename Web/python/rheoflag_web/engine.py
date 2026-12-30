"""Browser engine: validated, fixed-parameter adapter over the physics core.

Adapted from Python/live_gui/simulator.py with website simplifications:
  N = 10, k0 = 1e12, gamma = 2, T_min = 0, T_sim_max = 30  (fixed)
  N_T <= 1000 (dynamic). Forward calls pass `tau`; the model maps it to
  tau_b = tau_s = tau / 2. Everything else follows the desktop defaults:
  BDF for dynamics, hybr root + stability check for statics.
"""

import time

import numpy as np

from .model import (
    FIXED,
    INITIAL_KINDS,
    MAX_N_T,
    build_case,
    initial_state,
    simulate_states,
    states_to_geometry,
)


def run(params: dict) -> dict:
    """Run one simulation. Returns typed arrays + metadata; raises ValueError/RuntimeError."""
    started = time.perf_counter()
    case = build_case(params)
    states = simulate_states(
        case["int_params"], case["ext_params"], case["sim_params"], case["N"])
    time_values = case["time_values"][: states.shape[1]]
    nodes, angles = states_to_geometry(states, case["N"])
    tip = nodes[:, -1, :]
    end_to_end = np.linalg.norm(tip - nodes[:, 0, :], axis=1)
    c = lambda a: np.ascontiguousarray(a, dtype=np.float64)
    # Flat arrays + shapes: Pyodide toJs() turns 2-D NumPy arrays into nested
    # JS arrays, so ship 1-D typed arrays (transferable) with explicit shapes.
    return {
        "time": c(time_values),
        "nodes": c(nodes).ravel(),
        "nodes_shape": [int(x) for x in nodes.shape],
        "theta": c(angles).ravel(),
        "theta_shape": [int(x) for x in angles.shape],
        "states": c(states).ravel(),
        "states_shape": [int(x) for x in states.shape],
        "tip": c(tip).ravel(),
        "tip_angle": c(angles[:, -1]),
        "end_to_end": c(end_to_end),
        "static": bool(case["static"]),
        "elapsed_s": float(time.perf_counter() - started),
        "params": case["params"],
    }


__all__ = ["FIXED", "INITIAL_KINDS", "MAX_N_T", "build_case", "initial_state", "run",
           "simulate_states", "states_to_geometry"]
