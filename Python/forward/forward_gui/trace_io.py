"""Import/export helpers for forward GUI simulation traces."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .simulator import SimulatedTrace

TRACE_FORMAT = "rheoflag.trace.v1"


def _jsonify(value):
    if isinstance(value, dict):
        return {str(k): _jsonify(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonify(v) for v in value]
    if isinstance(value, np.ndarray):
        return _jsonify(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _validate_arrays(time, nodes, theta, states):
    time = np.asarray(time, dtype=float).ravel()
    nodes = np.asarray(nodes, dtype=float)
    theta = np.asarray(theta, dtype=float)
    states = np.asarray(states, dtype=float)
    if nodes.ndim != 3 or nodes.shape[-1] != 2:
        raise ValueError("nodes must have shape (n_t, N+1, 2).")
    n_t, n_nodes, _ = nodes.shape
    if time.shape[0] != n_t:
        raise ValueError("time length does not match nodes.")
    if theta.ndim != 2 or theta.shape[0] != n_t:
        raise ValueError("theta must have shape (n_t, N).")
    if states.ndim != 2 or states.shape[1] != n_t:
        raise ValueError("states must have shape (N+2, n_t).")
    return time, nodes, theta, states


def save_trace(trace: SimulatedTrace, path) -> None:
    """Save a trace as ``rheoflag.trace.v1`` JSON or compressed NPZ."""
    path = Path(path)
    suffix = path.suffix.lower()
    params = _jsonify(trace.params)
    if suffix == ".npz":
        np.savez_compressed(
            path,
            time=np.asarray(trace.time, dtype=float),
            nodes=np.asarray(trace.nodes, dtype=float),
            theta=np.asarray(trace.theta, dtype=float),
            states=np.asarray(trace.states, dtype=float),
            static=np.asarray(bool(trace.static)),
            elapsed_s=np.asarray(float(trace.elapsed_s)),
            warning=np.asarray("" if not trace.warning else str(trace.warning)),
            verbose=np.asarray("" if not trace.verbose else str(trace.verbose)),
            params_json=np.asarray(json.dumps(params)),
        )
        return
    if suffix != ".json":
        path = path.with_suffix(".json")
    document = {
        "format": TRACE_FORMAT,
        "time": np.asarray(trace.time, dtype=float).tolist(),
        "nodes": np.asarray(trace.nodes, dtype=float).tolist(),
        "theta": np.asarray(trace.theta, dtype=float).tolist(),
        "states": np.asarray(trace.states, dtype=float).tolist(),
        "static": bool(trace.static),
        "elapsed_s": float(trace.elapsed_s),
        "warning": trace.warning,
        "verbose": trace.verbose or "",
        "params": params,
        "N": int(trace.nodes.shape[1] - 1),
        "n_t": int(trace.nodes.shape[0]),
    }
    with open(path, "w") as f:
        json.dump(document, f, separators=(",", ":"))


def load_trace(path) -> SimulatedTrace:
    """Load a trace saved by :func:`save_trace` (JSON or NPZ)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Trace file not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            time = data["time"]
            nodes = data["nodes"]
            theta = data["theta"]
            states = data["states"]
            static = bool(np.asarray(data["static"]).ravel()[0])
            elapsed_s = float(np.asarray(data["elapsed_s"]).ravel()[0])
            warning = None
            if "warning" in data:
                w_arr = np.asarray(data["warning"]).ravel()
                if w_arr.size:
                    w_text = str(w_arr[0])
                    warning = w_text or None
            verbose = ""
            if "verbose" in data:
                v_arr = np.asarray(data["verbose"]).ravel()
                if v_arr.size:
                    verbose = str(v_arr[0])
            params_raw = np.asarray(data["params_json"]).ravel()
            params = json.loads(str(params_raw[0])) if params_raw.size else {}
    elif suffix == ".json":
        with open(path) as f:
            doc = json.load(f)
        if not isinstance(doc, dict):
            raise ValueError("Trace JSON must contain an object.")
        fmt = doc.get("format")
        if fmt is not None and fmt != TRACE_FORMAT:
            raise ValueError(f"Unsupported trace format: {fmt!r}")
        time = doc.get("time")
        nodes = doc.get("nodes")
        theta = doc.get("theta")
        states = doc.get("states")
        if theta is None or states is None:
            raise ValueError("Trace JSON must contain time, nodes, theta and states.")
        static = bool(doc.get("static", False))
        elapsed_s = float(doc.get("elapsed_s", 0.0))
        warning = doc.get("warning")
        if warning is not None:
            warning = str(warning) or None
        verbose = doc.get("verbose")
        verbose = "" if verbose is None else str(verbose)
        params = doc.get("params") or {}
        if not isinstance(params, dict):
            params = {}
    else:
        raise ValueError(f"Unsupported trace file type: {suffix}")

    time, nodes, theta, states = _validate_arrays(time, nodes, theta, states)
    if not all(np.isfinite(a).all() for a in (time, nodes, theta, states)):
        raise ValueError("Trace contains non-finite values.")
    return SimulatedTrace(
        time=time,
        nodes=nodes,
        theta=theta,
        states=states,
        static=static or time.shape[0] <= 1,
        elapsed_s=elapsed_s,
        params=dict(params),
        warning=warning,
        verbose=verbose,
    )
