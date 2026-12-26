"""Initial-position helpers and isolated custom starting-shape scripts."""

from __future__ import annotations

import base64
import importlib.util
import math
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np

from .script_registry import extract_module_metadata

DEFAULT_INITIAL_SCRIPT_TIMEOUT_S = 10.0
NAMED_INITIAL_POSITIONS = ("Straight", "Proximal bend", "Second bend")
INITIAL_POSITION_CHOICES = NAMED_INITIAL_POSITIONS


def default_initial_script_path() -> str:
    return str(
        Path(__file__).resolve().parent / "examples" / "custom_initial.py"
    )


def _checked_N(N) -> int:
    try:
        n = int(N)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"N must be an integer, got {N!r}.") from exc
    if n < 2:
        raise ValueError(f"N must be at least 2, got {n}.")
    return n


def named_initial_state(N: int, kind: str) -> np.ndarray:
    """Return the canonical model state vector X_0 for a named starting shape."""
    n = _checked_N(N)
    x0 = np.zeros(n + 2, dtype=np.double)
    if kind == "Straight":
        return x0
    if kind == "Proximal bend":
        # Matches models.filament.ProximalBend: Bend(N, k=2, phi=pi/4).
        x0[2] = np.pi / 4.0
        return x0
    if kind == "Second bend":
        # Matches models.filament.SecondBend: Bend(N, k=3, phi=pi/1024).
        x0[3] = np.pi / 1024.0
        return x0
    raise ValueError(f"Unknown named initial position: {kind!r}")


def validate_x0(x0, N: int) -> np.ndarray:
    """Validate a canonical model state vector X_0 of shape (N+2,)."""
    n = _checked_N(N)
    arr = np.asarray(x0, dtype=float)
    if arr.ndim != 1 or arr.shape[0] != n + 2:
        raise ValueError(
            f"Initial state X_0 must have shape ({n + 2},), "
            f"got {arr.shape}."
        )
    if not np.isfinite(arr).all():
        raise ValueError("Initial state X_0 contains non-finite values.")
    return arr.astype(np.double, copy=True)


def nodes_to_x0(nodes, N: int) -> np.ndarray:
    """Convert centerline node coordinates (N+1, 2) to canonical X_0 (N+2,)."""
    n = _checked_N(N)
    arr = np.asarray(nodes, dtype=float)
    if arr.ndim != 2 or arr.shape != (n + 1, 2):
        raise ValueError(
            f"Centerline nodes must have shape ({n + 1}, 2), got {arr.shape}."
        )
    if not np.isfinite(arr).all():
        raise ValueError("Centerline node coordinates contain non-finite values.")
    segments = np.diff(arr, axis=0)
    abs_angles = np.arctan2(segments[:, 1], segments[:, 0])
    rel_angles = np.empty(n, dtype=np.double)
    rel_angles[0] = abs_angles[0]
    if n > 1:
        delta = np.diff(abs_angles)
        rel_angles[1:] = np.arctan2(np.sin(delta), np.cos(delta))
    x0 = np.concatenate((arr[0], rel_angles))
    return validate_x0(x0, n)


def x0_to_nodes(x0, N: int) -> np.ndarray:
    """Convert canonical X_0 (N+2,) to centerline node coordinates (N+1, 2)."""
    n = _checked_N(N)
    arr = validate_x0(x0, N)
    base = arr[:2]
    angles = np.cumsum(arr[2:])
    segments = np.stack((np.cos(angles), np.sin(angles)), axis=-1)
    relative = np.cumsum(segments, axis=0)
    nodes = np.empty((n + 1, 2), dtype=float)
    nodes[0] = base
    nodes[1:] = base + relative
    return nodes


def normalise_initial_result(raw, N: int) -> np.ndarray:
    """Accept (N+1, 2) nodes or (N+2,) canonical state and return X_0."""
    n = _checked_N(N)
    try:
        arr = np.asarray(raw, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "initial_position(N) must return a numeric array."
        ) from exc
    if arr.shape == (n + 1, 2):
        return nodes_to_x0(arr, n)
    if arr.shape == (n + 2,):
        return validate_x0(arr, n)
    raise ValueError(
        "initial_position(N) must return either centerline nodes with shape "
        f"({n + 1}, 2) or a model state vector with shape ({n + 2},); "
        f"got {arr.shape}."
    )


def load_initial_entry(script_path):
    """Load a user initial-position module and return ``(function, metadata)``."""
    path = Path(script_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Initial-position script not found: {path}")
    spec = importlib.util.spec_from_file_location("live_gui_user_initial", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load script: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fn = getattr(module, "initial_position", None)
    if not callable(fn):
        raise AttributeError(
            f"Script {path} must define a callable function named "
            "initial_position(N)."
        )
    return fn, extract_module_metadata(module)


def load_initial_function(script_path):
    fn, _metadata = load_initial_entry(script_path)
    return fn


def run_initial_function(fn, N: int) -> np.ndarray:
    n = _checked_N(N)
    raw = fn(n)
    return normalise_initial_result(raw, n)


def run_initial_script(script_path, N: int) -> np.ndarray:
    fn = load_initial_function(script_path)
    return run_initial_function(fn, N)


def run_initial_script_with_metadata(script_path, N: int):
    fn, metadata = load_initial_entry(script_path)
    return run_initial_function(fn, N), metadata


def run_initial_isolated_with_metadata(
    script_path,
    N: int,
    timeout_s: float = DEFAULT_INITIAL_SCRIPT_TIMEOUT_S,
) -> tuple[np.ndarray, dict]:
    """Run an initial-position script isolated; return ``(X_0, metadata)``."""
    n = _checked_N(N)
    child = Path(__file__).resolve().parent / "remote_initial.py"
    payload = pickle.dumps(
        {"script_path": str(script_path), "N": n},
        protocol=pickle.HIGHEST_PROTOCOL,
    )
    try:
        completed = subprocess.run(
            [sys.executable, "-u", str(child)],
            input=payload,
            capture_output=True,
            timeout=float(timeout_s),
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError(
            f"Initial-position script timed out after {float(timeout_s):.1f} s."
        ) from exc
    stdout = completed.stdout.decode("utf-8", errors="replace")
    stderr = completed.stderr.decode("utf-8", errors="replace")
    for line in stdout.splitlines():
        if line.startswith("__RESULT__"):
            try:
                envelope = pickle.loads(
                    base64.b64decode(line[len("__RESULT__"):])
                )
            except Exception as exc:
                raise RuntimeError(
                    f"Could not decode initial-position result: {exc}"
                ) from exc
            if (
                isinstance(envelope, dict)
                and "result" in envelope
                and "metadata" in envelope
            ):
                result = envelope["result"]
                metadata = envelope["metadata"]
            else:
                result = envelope
                metadata = {"name": None, "save": False}
            return normalise_initial_result(result, n), metadata
    detail_lines = [line for line in stderr.strip().splitlines() if line.strip()]
    detail = detail_lines[-1] if detail_lines else ""
    if completed.returncode != 0:
        raise RuntimeError(
            detail or f"Initial-position script exited with code {completed.returncode}."
        )
    raise RuntimeError("Initial-position script produced no result.")


def run_initial_isolated(
    script_path,
    N: int,
    timeout_s: float = DEFAULT_INITIAL_SCRIPT_TIMEOUT_S,
) -> np.ndarray:
    """Run an initial-position script in a child process with a timeout."""
    result, _metadata = run_initial_isolated_with_metadata(
        script_path, N, timeout_s=timeout_s
    )
    return result


def initial_nodes_for_display(x0, N: int) -> np.ndarray:
    """Return centerline nodes for plotting, with a safe fallback on error."""
    try:
        return x0_to_nodes(x0, N)
    except Exception:
        return np.zeros((max(2, int(N) + 1), 2), dtype=float)


# Keep math import referenced for callers that do simple sanity checks.
_ = math
