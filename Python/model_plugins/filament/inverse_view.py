"""Filament-specific inverse plot view: pass playback and snapshots.

The generic inverse shell owns the view dropdown, lazy plugin-view lifecycle
and plot stack.  This module supplies the Filament view widget/controller.  It
also keeps the eligibility, trajectory-state and snapshot-request helpers
small and self-contained so the backend contract stays easy to test.
"""

from __future__ import annotations

from collections import deque
import inspect
import json
import math
from typing import Any, Iterable

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from gui_common.plot_alignment import align_plot_axes
from gui_common.theme import (
    AXIS_COLOR,
    BLUE,
    BORDER,
    MUTED,
    ORANGE,
    PLOT_BG,
    PURPLE,
    SKY,
    SURFACE,
    TEXT,
)
from gui_common.ui import NoWheelComboBox, pause_icon, play_icon
from gui_common.workers import BackendJobController
from model_plugins.filament.adapter import FILAMENT_SNAPSHOT_BACKEND_ENTRY

TRUTH_COLOR = ORANGE
GUESS_COLOR = SKY
INFERRED_COLOR = PURPLE
# Iteration overlays progress from blue through violet to pink.  Ground truth
# uses thick orange, while the initial guess uses a pre-iteration sky
# blue matching the iteration-colour family.
SNAPSHOT_GRADIENT = (
    BLUE,
    "#4D7CFF",
    "#A65CFF",
    "#D65CFF",
    "#FF4FBD",
)
SNAPSHOT_COLOR = SNAPSHOT_GRADIENT[0]


def snapshot_gradient_color(index: int, count: int) -> str:
    """Return an evenly spaced colour from the iteration-overlay gradient."""
    count = max(1, int(count))
    index = max(0, min(int(index), count - 1))
    if count == 1:
        position = 0.0
    else:
        position = index / float(count - 1)
    stops = SNAPSHOT_GRADIENT
    scaled = position * (len(stops) - 1)
    lower = min(int(math.floor(scaled)), len(stops) - 1)
    upper = min(lower + 1, len(stops) - 1)
    frac = scaled - lower
    start = QColor(stops[lower])
    end = QColor(stops[upper])
    color = QColor(
        round(start.red() + (end.red() - start.red()) * frac),
        round(start.green() + (end.green() - start.green()) * frac),
        round(start.blue() + (end.blue() - start.blue()) * frac),
    )
    return color.name()


def snapshot_iteration(key) -> int | None:
    """Extract the iteration index from a snapshot cache key."""
    if not isinstance(key, (tuple, list)) or len(key) < 5:
        return None
    try:
        return int(key[4])
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Pure helpers: eligibility, state reconstruction and snapshot payloads
# ---------------------------------------------------------------------------
def json_safe(value: Any):
    """Recursively convert NumPy containers/scalars into JSON-safe values."""
    if isinstance(value, np.ndarray):
        return [json_safe(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, dict):
        return {
            str(key): json_safe(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    # NumPy-like scalar objects occasionally expose ``item`` without being a
    # subclass of np.generic.
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return json_safe(item())
        except Exception:
            pass
    return str(value)


def entries_eligible(result, *, live: bool = False) -> bool:
    """True when every result entry has exactly one ext/sim condition."""
    if live or not isinstance(result, dict):
        return False
    entries = result.get("results_summary")
    if not isinstance(entries, (list, tuple)) or not entries:
        return False
    for entry in entries:
        if not isinstance(entry, dict):
            return False
        ext = entry.get("ext_params_list")
        sim = entry.get("sim_params_list")
        if not isinstance(ext, (list, tuple)) or len(ext) != 1:
            return False
        if not isinstance(sim, (list, tuple)) or len(sim) != 1:
            return False
        if not isinstance(ext[0], dict) or not isinstance(sim[0], dict):
            return False
    return True


def entry_param_keys(entry: dict) -> list[str]:
    if not isinstance(entry, dict):
        return []
    raw = entry.get("param_keys")
    if isinstance(raw, (list, tuple)) and raw:
        keys = [str(key) for key in raw if str(key).strip()]
        if keys:
            return keys
    keys: list[str] = []
    for key in entry:
        if key.endswith("_inferred"):
            param = key[: -len("_inferred")]
            if param and param not in keys:
                keys.append(param)
    if not keys:
        guess = entry.get("initial_guess")
        if isinstance(guess, dict):
            keys = [str(key) for key in guess if str(key).strip()]
    return keys


def _finite_float(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def entry_initial_value(entry: dict, param: str):
    candidates = []
    guess = entry.get("initial_guess") if isinstance(entry, dict) else None
    if isinstance(guess, dict):
        candidates.append(guess.get(param))
    candidates.append(entry.get(f"{param}_initial_guess"))
    for candidate in candidates:
        number = _finite_float(candidate)
        if number is not None:
            return number
    return None


def entry_inferred_value(entry: dict, param: str):
    candidates = [entry.get(f"{param}_inferred")]
    inferred = entry.get("inferred") if isinstance(entry, dict) else None
    if isinstance(inferred, dict):
        candidates.append(inferred.get(param))
    for candidate in candidates:
        number = _finite_float(candidate)
        if number is not None:
            return number
    return None


def _entry_int_idx(entry: dict) -> int:
    try:
        return int(entry.get("int_idx", 0) or 0)
    except (TypeError, ValueError):
        return 0


def _entry_pass_index(entry: dict, fallback_index: int = 0) -> int:
    try:
        value = entry.get("pass_index")
        if value is not None:
            return int(value)
    except (TypeError, ValueError):
        pass
    return int(fallback_index) + 1


def _entry_pass_name(entry: dict, pass_index: int) -> str:
    return str(
        entry.get("pass_name") or entry.get("pass") or f"Pass {pass_index}"
    ).strip()


def _row_label(host, entry: dict, row_index: int) -> str:
    if host is not None:
        hook = getattr(host, "_run_label_for", None)
        if callable(hook):
            try:
                label = hook(entry, row_index)
                if label:
                    return str(label)
            except Exception:
                pass
    pass_index = _entry_pass_index(entry, row_index)
    pass_name = _entry_pass_name(entry, pass_index)
    label = pass_name or f"Pass {pass_index}"
    int_idx = _entry_int_idx(entry)
    if int_idx > 0:
        label += f" \u00b7 int {int_idx}"
    return label


def _host_true_params(host) -> dict:
    if host is None:
        return {}
    candidates = []
    direct = getattr(host, "true_params", None)
    if isinstance(direct, dict):
        candidates.append(direct)
    config = getattr(host, "config", None)
    config_true = getattr(config, "true_params", None)
    if isinstance(config_true, dict):
        candidates.append(config_true)
    out = {}
    for source in reversed(candidates):
        out.update(source)
    return out


def _host_initial_kind(host) -> str:
    config = getattr(host, "config", None) if host is not None else None
    if host is not None:
        hook = getattr(getattr(host, "plugin", None),
                       "initial_kind_from_config", None)
        if callable(hook) and config is not None:
            try:
                kind = hook(config)
                if kind:
                    return str(kind)
            except Exception:
                pass
    true_params = getattr(config, "true_params", None)
    if isinstance(true_params, dict):
        kind = true_params.get("initial_kind")
        if kind:
            return str(kind)
    kind = getattr(config, "initial_kind", None)
    if kind:
        return str(kind)
    return "Straight"


def _pass_specs_from_host(host) -> list:
    if host is None:
        return []
    specs = []
    config = getattr(host, "config", None)
    raw_passes = getattr(config, "passes", None) if config is not None else None
    if isinstance(raw_passes, (list, tuple)):
        specs = list(raw_passes)
    if not specs:
        hook = getattr(host, "_table_to_passes", None)
        if callable(hook):
            try:
                specs = list(hook() or [])
            except Exception:
                specs = []
    return specs


def _spec_value(spec, key, default=None):
    if isinstance(spec, dict):
        return spec.get(key, default)
    return getattr(spec, key, default)


def _resolve_fixed_params(host, entry: dict, row_index: int) -> dict:
    if isinstance(entry, dict) and isinstance(entry.get("fixed_params"), dict):
        return {
            str(key): value
            for key, value in entry["fixed_params"].items()
        }
    pass_index = _entry_pass_index(entry, row_index)
    pass_name = _entry_pass_name(entry, pass_index)
    specs = _pass_specs_from_host(host)
    match = None
    for index, spec in enumerate(specs, start=1):
        spec_name = str(_spec_value(spec, "name", "") or "").strip()
        try:
            spec_index = int(
                _spec_value(spec, "pass_index", 0) or index
            )
        except (TypeError, ValueError):
            spec_index = index
        if spec_name and spec_name == pass_name:
            match = spec
            break
        if spec_index == pass_index:
            match = spec
    if match is None:
        return {}
    fixed = _spec_value(match, "fixed_params", {}) or {}
    if not isinstance(fixed, dict):
        return {}
    return {str(key): value for key, value in fixed.items()}


# -- Trajectory segment parsing mirroring InverseWindow ----------------------
def _flatten_vector_items(value):
    out = []
    if value is None:
        return out
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            return out
        if value.ndim == 1:
            if value.size:
                out.append(np.asarray(value, dtype=float))
            return out
        for row in value:
            out.extend(_flatten_vector_items(row))
        return out
    if isinstance(value, (list, tuple)):
        if not value:
            return out
        if all(isinstance(v, (int, float, np.number)) for v in value):
            out.append(np.asarray(value, dtype=float))
            return out
        for part in value:
            out.extend(_flatten_vector_items(part))
        return out
    return out


def _flatten_scalar_items(value):
    out = []

    def walk(obj):
        if obj is None:
            return
        if isinstance(obj, np.ndarray):
            if obj.ndim == 0:
                out.append(float(obj))
            else:
                for item in obj.ravel():
                    out.append(float(item))
            return
        if isinstance(obj, (list, tuple)):
            for item in obj:
                walk(item)
            return
        try:
            out.append(float(obj))
        except (TypeError, ValueError):
            pass

    walk(value)
    return out


def _is_nested_vector_sequence(raw):
    if not isinstance(raw, (list, tuple)) or not raw:
        return False
    first = raw[0]
    if isinstance(first, np.ndarray):
        return first.ndim >= 2
    if isinstance(first, (list, tuple)) and first:
        return not np.isscalar(first[0])
    return False


def _is_nested_scalar_sequence(raw):
    if not isinstance(raw, (list, tuple)) or not raw:
        return False
    first = raw[0]
    if isinstance(first, (list, tuple, np.ndarray)):
        try:
            return np.asarray(first, dtype=float).ndim >= 1
        except (TypeError, ValueError):
            return True
    return False


def _local_trajectory_segments(trajectory):
    x_raw = trajectory.get("X_local")
    f_raw = trajectory.get("F_local")
    x_flat = _flatten_vector_items(x_raw)
    if not x_flat:
        return False, []
    if not _is_nested_vector_sequence(x_raw):
        losses = _flatten_scalar_items(f_raw)
        return False, [{"vectors": list(x_flat), "losses": losses}]

    groups = []
    if isinstance(x_raw, (list, tuple)):
        for group in x_raw:
            vectors = _flatten_vector_items(group)
            if vectors:
                groups.append(vectors)
    else:
        groups.append(x_flat)
    if not groups:
        groups = [x_flat]

    if _is_nested_scalar_sequence(f_raw) and isinstance(f_raw, (list, tuple)):
        f_groups = [_flatten_scalar_items(group) for group in f_raw]
    else:
        f_all = _flatten_scalar_items(f_raw)
        f_groups = []
        offset = 0
        for vectors in groups:
            n = len(vectors)
            f_groups.append(f_all[offset:offset + n])
            offset += n

    segments = []
    for idx, vectors in enumerate(groups):
        losses = list(f_groups[idx]) if idx < len(f_groups) else []
        segments.append({"vectors": list(vectors), "losses": losses})
    return True, segments


def _make_trajectory_segment(
    vectors, losses, endpoint_index=None, local_optimization=False
):
    vectors = list(vectors or [])
    n = len(vectors)
    if n == 0:
        return None
    loss_list = list(losses or [])
    if len(loss_list) < n:
        loss_list.extend([np.nan] * (n - len(loss_list)))
    elif len(loss_list) > n:
        loss_list = loss_list[:n]
    return {
        "steps": np.arange(n, dtype=float),
        "vectors": vectors,
        "losses": np.asarray(loss_list, dtype=float),
        "endpoint_index": endpoint_index,
        "local_optimization": bool(local_optimization),
    }


def trajectory_segments(trajectory) -> list[dict]:
    if not isinstance(trajectory, dict):
        return []
    global_vectors = _flatten_vector_items(trajectory.get("X_global"))
    global_losses = _flatten_scalar_items(trajectory.get("F_global"))
    if len(global_losses) < len(global_vectors):
        global_losses.extend(
            [np.nan] * (len(global_vectors) - len(global_losses))
        )

    local_nested, local_segments = _local_trajectory_segments(trajectory)
    segments = []
    if local_nested and local_segments:
        for idx, local in enumerate(local_segments):
            vectors = list(local.get("vectors") or [])
            losses = list(local.get("losses") or [])
            endpoint = None
            if idx < len(global_vectors):
                global_vector = global_vectors[idx]
                global_loss = (
                    global_losses[idx]
                    if idx < len(global_losses) else np.nan
                )
                same = False
                if vectors:
                    try:
                        same = (
                            vectors[-1].shape == global_vector.shape
                            and np.allclose(
                                vectors[-1],
                                global_vector,
                                rtol=1e-10,
                                atol=1e-12,
                                equal_nan=True,
                            )
                        )
                    except Exception:
                        same = False
                if same:
                    vectors[-1] = global_vector
                    if losses:
                        if np.isfinite(global_loss) or not np.isfinite(
                            losses[-1]
                        ):
                            losses[-1] = global_loss
                    else:
                        losses.append(global_loss)
                else:
                    vectors.append(global_vector)
                    losses.append(global_loss)
                endpoint = len(vectors) - 1
            segment = _make_trajectory_segment(
                vectors, losses, endpoint, local_optimization=True
            )
            if segment is not None:
                segments.append(segment)
        if len(global_vectors) > len(local_segments):
            segment = _make_trajectory_segment(
                global_vectors[len(local_segments):],
                global_losses[len(local_segments):],
                None,
            )
            if segment is not None:
                segments.append(segment)
        return segments

    if global_vectors:
        segment = _make_trajectory_segment(
            global_vectors, global_losses, None
        )
        return [segment] if segment is not None else []

    if local_segments:
        if local_nested:
            for local in local_segments:
                segment = _make_trajectory_segment(
                    local.get("vectors") or [],
                    local.get("losses") or [],
                    None,
                    local_optimization=True,
                )
                if segment is not None:
                    segments.append(segment)
        else:
            local = local_segments[0]
            segment = _make_trajectory_segment(
                local.get("vectors") or [],
                local.get("losses") or [],
                None,
                local_optimization=True,
            )
            if segment is not None:
                segments.append(segment)
    return segments


def best_local_segment_index(segments):
    best_idx = None
    best_loss = math.inf
    for idx, segment in enumerate(segments or []):
        if not segment.get("local_optimization"):
            continue
        raw_losses = segment.get("losses")
        losses = np.asarray(
            [] if raw_losses is None else raw_losses, dtype=float
        )
        score = math.inf
        if losses.size:
            endpoint = segment.get("endpoint_index")
            if endpoint is not None:
                endpoint = int(endpoint)
                if (
                    0 <= endpoint < losses.size
                    and np.isfinite(losses[endpoint])
                ):
                    score = float(losses[endpoint])
            else:
                finite = losses[np.isfinite(losses)]
                if finite.size:
                    score = float(finite[-1])
        if not math.isfinite(score):
            continue
        if score < best_loss:
            best_idx = idx
            best_loss = score
    return best_idx


def visible_trajectory_segments(trajectory) -> list[dict]:
    """Segments displayed by the final Inference-steps view.

    Non-best local optimizer restarts are hidden, exactly matching the shell's
    ``shade_non_best=True`` filtering.
    """
    segments = trajectory_segments(trajectory)
    if not segments:
        return []
    has_local = any(
        bool(segment.get("local_optimization")) for segment in segments
    )
    if not has_local:
        return segments
    best_idx = best_local_segment_index(segments)
    if best_idx is None:
        return segments
    return [
        segment for idx, segment in enumerate(segments)
        if not bool(segment.get("local_optimization")) or idx == best_idx
    ]


def max_visible_iteration(entry_or_trajectory) -> int:
    if isinstance(entry_or_trajectory, dict) and (
        "trajectory" in entry_or_trajectory
        or "results_summary" not in entry_or_trajectory
    ):
        trajectory = entry_or_trajectory.get("trajectory")
        if trajectory is None and "trajectory" not in entry_or_trajectory:
            trajectory = entry_or_trajectory
    else:
        trajectory = entry_or_trajectory
    segments = visible_trajectory_segments(trajectory)
    lengths = [len(segment.get("vectors") or []) for segment in segments]
    lengths = [n for n in lengths if n > 0]
    return (max(lengths) - 1) if lengths else -1


def resolve_iteration_vector(trajectory, k: int):
    """Resolve iteration ``k`` across visible segments.

    Visible segments all restart their displayed x-axis at 0.  When more than
    one visible segment has a point at ``k``, pick the candidate with the
    lowest finite loss (ties keep the first segment).
    """
    try:
        k = int(k)
    except (TypeError, ValueError):
        return None
    if k < 0:
        return None
    segments = visible_trajectory_segments(trajectory)
    best = None
    best_loss = math.inf
    for seg_idx, segment in enumerate(segments):
        vectors = segment.get("vectors") or []
        if k >= len(vectors):
            continue
        raw_losses = segment.get("losses")
        losses = np.asarray(
            [] if raw_losses is None else raw_losses, dtype=float
        ).ravel()
        loss = (
            float(losses[k])
            if k < losses.size else float("nan")
        )
        vector = np.asarray(vectors[k], dtype=float).ravel()
        if not np.any(np.isfinite(vector)):
            continue
        if best is None:
            best = (seg_idx, k, vector, loss)
            best_loss = loss
            continue
        loss_finite = math.isfinite(loss)
        best_finite = math.isfinite(best_loss)
        if loss_finite and (
            not best_finite or loss < best_loss
        ):
            best = (seg_idx, k, vector, loss)
            best_loss = loss
    if best is None:
        return None
    seg_idx, step_idx, vector, loss = best
    return {
        "vector": vector,
        "loss": loss,
        "segment_index": seg_idx,
        "step_index": step_idx,
    }


def _truth_state(host, entry: dict) -> dict:
    state = dict(_host_true_params(host))
    raw = entry.get("int_params") if isinstance(entry, dict) else None
    if isinstance(raw, dict):
        state.update(raw)
    return state


def reconstruct_state(
    host,
    entries: Iterable[dict],
    row_index: int,
    mode: str = "inferred",
    k: int | None = None,
):
    """Reconstruct the full internal-parameter state for one pass row.

    ``truth`` ignores all inferred/fixed/guess values.  Other modes start from
    the ground truth, apply earlier passes' inferred parameters, apply the
    current pass's fixed parameters, and finally override with the guess,
    inferred result or step-``k`` trajectory vector for the current pass.
    """
    entries = list(entries or [])
    if row_index < 0 or row_index >= len(entries):
        return None
    entry = entries[row_index]
    if not isinstance(entry, dict):
        return None
    mode = str(mode or "inferred").lower()
    if mode == "truth":
        return _truth_state(host, entry)

    state = _truth_state(host, entry)
    int_idx = _entry_int_idx(entry)
    current_pass_index = _entry_pass_index(entry, row_index)
    current_order = (current_pass_index, row_index)
    for earlier_index, earlier in enumerate(entries[:row_index]):
        if not isinstance(earlier, dict):
            continue
        if _entry_int_idx(earlier) != int_idx:
            continue
        earlier_order = (
            _entry_pass_index(earlier, earlier_index), earlier_index
        )
        if earlier_order >= current_order:
            continue
        for param in entry_param_keys(earlier):
            value = entry_inferred_value(earlier, param)
            if value is not None:
                state[param] = value

    fixed = _resolve_fixed_params(host, entry, row_index)
    state.update(fixed)
    keys = entry_param_keys(entry)

    if mode == "guess":
        for param in keys:
            value = entry_initial_value(entry, param)
            if value is not None:
                state[param] = value
    elif mode == "inferred":
        for param in keys:
            value = entry_inferred_value(entry, param)
            if value is not None:
                state[param] = value
    elif mode in ("snapshot", "step"):
        if k is None:
            return None
        resolved = resolve_iteration_vector(entry.get("trajectory"), k)
        if resolved is None:
            return None
        vector = resolved["vector"]
        for index, param in enumerate(keys):
            if index < vector.size and math.isfinite(float(vector[index])):
                state[param] = float(vector[index])
    else:
        raise ValueError(f"Unknown reconstruction mode: {mode!r}")
    return state


def condition_cache_key(ext_params: dict, sim_params: dict) -> str:
    return json.dumps(
        {
            "ext": json_safe(ext_params or {}),
            "sim": json_safe(sim_params or {}),
        },
        sort_keys=True,
        separators=(",", ":"),
    )


def snapshot_cache_key(
    entry: dict,
    k: int,
    *,
    ext_params: dict | None = None,
    sim_params: dict | None = None,
):
    if not isinstance(entry, dict):
        entry = {}
    if ext_params is None:
        raw = entry.get("ext_params_list")
        if not isinstance(raw, (list, tuple)) or len(raw) != 1:
            single = entry.get("ext_params")
            raw = [single] if isinstance(single, dict) else []
        ext_params = raw[0] if raw else {}
    if sim_params is None:
        raw = entry.get("sim_params_list")
        if not isinstance(raw, (list, tuple)) or len(raw) != 1:
            single = entry.get("sim_params")
            raw = [single] if isinstance(single, dict) else []
        sim_params = raw[0] if raw else {}
    int_idx = _entry_int_idx(entry)
    pass_index = _entry_pass_index(entry, 0)
    pass_name = _entry_pass_name(entry, pass_index)
    return (
        int_idx,
        pass_index,
        pass_name,
        condition_cache_key(ext_params, sim_params),
        int(k),
    )


def build_snapshot_payload(
    state: dict,
    ext_params: dict,
    sim_params: dict,
    *,
    initial_kind: str = "Straight",
    job_id: str | None = None,
    label: str | None = None,
    row_index: int | None = None,
    role: str | None = None,
    k: int | None = None,
    metadata: dict | None = None,
) -> dict:
    payload = {
        "int_params": json_safe(dict(state or {})),
        "ext_params": json_safe(dict(ext_params or {})),
        "sim_params": json_safe(dict(sim_params or {})),
        "initial_kind": str(initial_kind or "Straight"),
    }
    if job_id is not None:
        payload["job_id"] = str(job_id)
    if label is not None:
        payload["label"] = str(label)
    if row_index is not None:
        payload["row_index"] = int(row_index)
    if role is not None:
        payload["role"] = str(role)
    if k is not None:
        payload["k"] = int(k)
    if metadata:
        payload["metadata"] = json_safe(dict(metadata))
    return payload


# ---------------------------------------------------------------------------
# Trace access helpers (support SimulatedTrace and light test doubles/dicts)
# ---------------------------------------------------------------------------
def trace_time_array(trace) -> np.ndarray:
    if trace is None:
        return np.asarray([], dtype=float)
    raw = trace.get("time") if isinstance(trace, dict) else getattr(
        trace, "time", None
    )
    try:
        return np.asarray(raw, dtype=float).ravel()
    except (TypeError, ValueError):
        return np.asarray([], dtype=float)


def trace_nodes_array(trace) -> np.ndarray:
    if trace is None:
        return np.zeros((0, 0, 2), dtype=float)
    raw = trace.get("nodes") if isinstance(trace, dict) else getattr(
        trace, "nodes", None
    )
    if raw is None:
        return np.zeros((0, 0, 2), dtype=float)
    try:
        nodes = np.asarray(raw, dtype=float)
    except (TypeError, ValueError):
        return np.zeros((0, 0, 2), dtype=float)
    if nodes.ndim == 2:
        nodes = nodes[None, :, :]
    if nodes.ndim != 3 or nodes.shape[-1] != 2:
        return np.zeros((0, 0, 2), dtype=float)
    return nodes


def trace_frame_count(trace) -> int:
    if trace is None:
        return 0
    hook = getattr(trace, "frame_count", None)
    if callable(hook):
        try:
            count = int(hook())
            if count > 0:
                return count
        except Exception:
            pass
    nodes = trace_nodes_array(trace)
    if nodes.shape[0] > 0:
        return int(nodes.shape[0])
    times = trace_time_array(trace)
    return int(times.size)


def trace_static(trace) -> bool:
    if trace is None:
        return True
    value = trace.get("static") if isinstance(trace, dict) else getattr(
        trace, "static", None
    )
    if value is None:
        return trace_frame_count(trace) <= 1
    return bool(value)


def trace_frame_nodes(trace, index: int) -> np.ndarray:
    nodes = trace_nodes_array(trace)
    n = trace_frame_count(trace)
    if n <= 0:
        # Fall back to a trace's frame() API when no nodes array was exposed.
        hook = getattr(trace, "frame", None)
        if callable(hook):
            try:
                frame = hook(max(0, int(index)))
                data = getattr(frame, "data", None)
                if isinstance(data, dict) and data.get("nodes") is not None:
                    arr = np.asarray(data["nodes"], dtype=float)
                    return arr
                frame_nodes = getattr(frame, "nodes", None)
                if frame_nodes is not None:
                    return np.asarray(frame_nodes, dtype=float)
            except Exception:
                pass
        return np.zeros((0, 2), dtype=float)
    idx = max(0, min(int(index), n - 1))
    if nodes.shape[0] > idx:
        return nodes[idx]
    hook = getattr(trace, "frame", None)
    if callable(hook):
        try:
            frame = hook(idx)
            data = getattr(frame, "data", None)
            if isinstance(data, dict) and data.get("nodes") is not None:
                return np.asarray(data["nodes"], dtype=float)
        except Exception:
            pass
    return np.zeros((0, 2), dtype=float)


def trace_time_value(trace, index: int) -> float:
    times = trace_time_array(trace)
    if times.size:
        idx = max(0, min(int(index), times.size - 1))
        return float(times[idx])
    hook = getattr(trace, "frame", None)
    if callable(hook):
        try:
            frame = hook(max(0, int(index)))
            return float(getattr(frame, "time", 0.0))
        except Exception:
            pass
    return 0.0


def _is_error_item(item) -> bool:
    return isinstance(item, dict) and "error" in item


def _looks_like_trace(item) -> bool:
    if item is None or isinstance(item, (str, int, float, bool)):
        return False
    if _is_error_item(item):
        return False
    if isinstance(item, dict):
        if "trace" in item and isinstance(item["trace"], dict):
            return True
        return "nodes" in item or "time" in item
    return (
        hasattr(item, "nodes")
        or hasattr(item, "time")
        or callable(getattr(item, "frame_count", None))
    )


def _unwrap_trace_item(item):
    if isinstance(item, dict) and "trace" in item and "nodes" not in item:
        return item.get("trace")
    return item


def _error_text(item) -> str:
    if isinstance(item, dict):
        return str(item.get("error") or "Snapshot job failed.")
    return str(item)


def _result_items(raw) -> list:
    if isinstance(raw, dict) and isinstance(raw.get("jobs"), (list, tuple)):
        return list(raw["jobs"])
    if isinstance(raw, (list, tuple)):
        return list(raw)
    return [raw]


def _single_result(raw):
    if isinstance(raw, dict) and isinstance(raw.get("jobs"), (list, tuple)):
        raw = raw["jobs"]
    if isinstance(raw, (list, tuple)):
        if not raw:
            return {"error": "Snapshot job returned no result."}
        return raw[0]
    return raw


def _invoke_job_runner(runner, payload):
    """Call an injected synchronous job runner with a compatible payload."""
    candidates = []
    try:
        sig = inspect.signature(runner)
    except (TypeError, ValueError):
        sig = None
    if sig is not None:
        positional = [
            param for param in sig.parameters.values()
            if param.kind in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            )
        ]
        has_varargs = any(
            param.kind == inspect.Parameter.VAR_POSITIONAL
            for param in sig.parameters.values()
        )
        required = sum(
            1 for param in positional
            if param.default is inspect.Parameter.empty
        )
        if has_varargs or required <= 1 <= len(positional):
            candidates.append((payload,))
        if (
            has_varargs
            or required <= 2 <= len(positional)
        ):
            candidates.append((payload, lambda *_args: None))
        if isinstance(payload, dict) and "jobs" in payload:
            jobs = payload["jobs"]
            if has_varargs or required <= 1 <= len(positional):
                candidates.append((jobs,))
            if has_varargs or required <= 2 <= len(positional):
                candidates.append((jobs, lambda *_args: None))
    else:
        candidates.append((payload,))
    seen = set()
    unique = []
    for args in candidates:
        marker = len(args)
        if marker not in seen:
            seen.add(marker)
            unique.append(args)
    last_error = None
    for args in unique:
        try:
            return runner(*args)
        except TypeError as exc:
            last_error = exc
            continue
    if last_error is not None:
        raise last_error
    return runner(payload)


# ---------------------------------------------------------------------------
# Row widget: one filament pass plot with independent playback
# ---------------------------------------------------------------------------
class FilamentInverseRow(QWidget):
    """One pass row with its own plot, play/pause, slider and time label."""

    def __init__(self, descriptor: dict, parent=None):
        super().__init__(parent)
        self.descriptor = dict(descriptor or {})
        self.row_index = int(self.descriptor.get("row_index", 0) or 0)
        self.label_text = str(self.descriptor.get("label") or "")
        self.entry = self.descriptor.get("entry") or {}
        self.traces: dict[str, Any] = {}
        self.frame = 0
        self.frame_max = 0
        self.playing = False
        self.static = True
        self.snapshot_curves: list = []
        self._snapshot_records: list[dict] = []
        self._alignment_callback = None
        self._skip_initial_timeout = False

        self.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(4)
        self.label = QLabel(self.label_text)
        self.label.setStyleSheet(f"color: {TEXT}; font-weight: 600;")
        self.title_label = self.label
        header.addWidget(self.label)
        header.addStretch(1)
        layout.addLayout(header)

        self.playback_widget = QWidget(self)
        self.playback_widget.setObjectName("filamentPlaybackControls")
        playback = QHBoxLayout(self.playback_widget)
        playback.setContentsMargins(0, 0, 0, 0)
        playback.setSpacing(4)

        self.play_button = QToolButton()
        self.play_button.setFixedSize(32, 26)
        self.play_button.setIconSize(QSize(18, 18))
        self.play_button.setIcon(play_icon())
        self.play_button.setEnabled(False)
        self.play_button.setToolTip("Play/pause playback")
        self.play_button.clicked.connect(self.toggle_play)
        self.play_pause_button = self.play_button
        playback.addWidget(self.play_button)

        self.frame_slider = QSlider(Qt.Orientation.Horizontal)
        self.frame_slider.setRange(0, 0)
        self.frame_slider.setEnabled(False)
        self.frame_slider.valueChanged.connect(self._on_slider_changed)
        self.slider = self.frame_slider
        playback.addWidget(self.frame_slider, 1)

        self.time_label = QLabel("t = -")
        self.time_label.setMinimumWidth(110)
        self.time_label.setStyleSheet(f"color: {MUTED};")
        playback.addWidget(self.time_label)

        self.playback_widget.setVisible(False)

        self.plot_widget = pg.GraphicsLayoutWidget()
        self.plot_widget.setBackground(PLOT_BG)
        self.plot_widget.setMinimumHeight(170)
        self.plot = self.plot_widget.addPlot(row=0, col=0)
        self.plot_item = self.plot
        self.plot.setTitle("")
        self.plot.setLabel("bottom", "x")
        self.plot.setLabel("left", "y")
        self.plot.getAxis("bottom").enableAutoSIPrefix(False)
        self.plot.getAxis("left").enableAutoSIPrefix(False)
        self.plot.setAspectLocked(True, ratio=1.0)
        self.plot.showGrid(x=True, y=True, alpha=0.18)
        layout.addWidget(self.plot_widget, 1)
        layout.addWidget(self.playback_widget, 0)
        self.plot.vb.sigResized.connect(self._notify_alignment_changed)
        self.plot.vb.sigRangeChanged.connect(self._notify_alignment_changed)

        self.anim_timer = QTimer(self)
        self.anim_timer.setInterval(33)
        self.anim_timer.timeout.connect(self._advance)
        self.timer = self.anim_timer

        self.curves = {}
        curve_specs = (
            ("truth", TRUTH_COLOR, 4.5, 180, Qt.PenStyle.DashLine),
            ("guess", GUESS_COLOR, 2.0, 255, Qt.PenStyle.DashLine),
            ("inferred", INFERRED_COLOR, 2.5, 190, Qt.PenStyle.SolidLine),
        )
        for role, color, width, alpha, style in curve_specs:
            pen_color = QColor(str(color))
            pen_color.setAlpha(int(alpha))
            curve = self.plot.plot(
                [],
                [],
                pen=pg.mkPen(
                    pen_color, width=float(width), style=style
                ),
            )
            curve._trace_role = "standard"
            self.curves[role] = curve
        self.truth_curve = self.curves["truth"]
        self.guess_curve = self.curves["guess"]
        self.inferred_curve = self.curves["inferred"]
        self.legend = self.plot.addLegend(
            offset=(8, 8),
            brush=pg.mkBrush(SURFACE),
            pen=pg.mkPen(BORDER),
            labelTextColor=TEXT,
        )
        self.legend.addItem(self.truth_curve, "Truth")
        self.legend.addItem(self.guess_curve, "Guess")
        self.legend.addItem(self.inferred_curve, "Inferred")

    # -- trace installation / geometry -----------------------------------
    def set_alignment_callback(self, callback) -> None:
        self._alignment_callback = callback

    def _notify_alignment_changed(self, *_args) -> None:
        callback = getattr(self, "_alignment_callback", None)
        if callable(callback):
            try:
                callback()
            except Exception:
                pass

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._notify_alignment_changed()

    def set_role_trace(self, role: str, trace) -> None:
        if trace is None:
            return
        self.traces[str(role)] = trace
        self._configure_playback()
        self._render_frame()
        self._notify_alignment_changed()

    def set_traces(self, traces: dict) -> None:
        self.anim_timer.stop()
        self.traces = {
            str(role): trace
            for role, trace in dict(traces or {}).items()
            if trace is not None
        }
        self._configure_playback()
        self._render_frame()
        self._notify_alignment_changed()

    def _primary_trace(self):
        for role in ("truth", "inferred", "guess"):
            trace = self.traces.get(role)
            if trace is not None:
                return trace
        for trace in self.traces.values():
            if trace is not None:
                return trace
        return None

    def _configure_playback(self) -> None:
        counts = [
            trace_frame_count(trace) for trace in self.traces.values()
            if trace is not None
        ]
        counts = [n for n in counts if n > 0]
        max_count = max(counts) if counts else 1
        any_dynamic = any(
            (not trace_static(trace)) and trace_frame_count(trace) > 1
            for trace in self.traces.values()
            if trace is not None
        )
        self.static = not any_dynamic
        self.playback_widget.setVisible(not self.static)
        if self.static:
            self.frame_max = 0
            self.frame = 0
            self.playing = False
            self.anim_timer.stop()
            self.play_button.setEnabled(False)
            self.play_button.setIcon(play_icon())
            self.play_button.setToolTip("Static trace has a single frame")
            self.frame_slider.blockSignals(True)
            try:
                self.frame_slider.setRange(0, 0)
                self.frame_slider.setValue(0)
                self.frame_slider.setEnabled(False)
            finally:
                self.frame_slider.blockSignals(False)
        else:
            self.frame_max = max(0, max_count - 1)
            self.frame = min(max(0, self.frame), self.frame_max)
            self.playing = False
            self._skip_initial_timeout = False
            self.anim_timer.stop()
            self.play_button.setEnabled(True)
            self.frame_slider.blockSignals(True)
            try:
                self.frame_slider.setRange(0, self.frame_max)
                self.frame_slider.setValue(self.frame)
                self.frame_slider.setEnabled(True)
            finally:
                self.frame_slider.blockSignals(False)
        self._sync_play_button()
        self._update_time_label()

    def _sync_play_button(self) -> None:
        if self.static:
            self.play_button.setIcon(play_icon())
            return
        if self.playing:
            self.play_button.setIcon(pause_icon())
            self.play_button.setToolTip("Pause playback")
        else:
            self.play_button.setIcon(play_icon())
            self.play_button.setToolTip("Play playback")

    def _time_at(self, index: int) -> float:
        primary = self._primary_trace()
        if primary is not None:
            return trace_time_value(primary, index)
        for trace in self.traces.values():
            if trace is not None:
                return trace_time_value(trace, index)
        return 0.0

    def _update_time_label(self) -> None:
        self.time_label.setText(f"t = {self._time_at(self.frame):.4g}")

    # -- playback --------------------------------------------------------
    def pause(self) -> None:
        self.playing = False
        self._skip_initial_timeout = False
        self.anim_timer.stop()
        self._sync_play_button()

    def toggle_play(self) -> None:
        if self.static or self.frame_max <= 0:
            return
        self.playing = not self.playing
        if self.playing:
            if not self.anim_timer.isActive():
                self.anim_timer.start()
        else:
            self.anim_timer.stop()
        self._sync_play_button()

    def _advance(self) -> None:
        if self.static or self.frame_max <= 0:
            return
        if not self.playing:
            return
        if getattr(self, "_skip_initial_timeout", False):
            # Keep the first frame visible for a full interval after initial
            # layout rather than advancing while the view is still settling.
            self._skip_initial_timeout = False
            try:
                if self.sender() is self.anim_timer:
                    return
            except Exception:
                pass
        next_frame = (self.frame + 1) % (self.frame_max + 1)
        if self.frame_slider.value() == next_frame:
            self._set_frame(next_frame)
        else:
            self.frame_slider.setValue(next_frame)

    def _on_slider_changed(self, value: int) -> None:
        self._set_frame(int(value))

    def set_frame(self, frame: int) -> None:
        try:
            frame = int(frame)
        except (TypeError, ValueError):
            frame = 0
        frame = max(0, min(frame, int(self.frame_max)))
        if self.frame_slider.value() != frame:
            self.frame_slider.blockSignals(True)
            try:
                self.frame_slider.setValue(frame)
            finally:
                self.frame_slider.blockSignals(False)
        self._set_frame(frame)

    def _set_frame(self, frame: int) -> None:
        self.frame = max(0, min(int(frame), int(self.frame_max)))
        self._update_time_label()
        self._render_frame()

    def _render_frame(self) -> None:
        for role, trace in self.traces.items():
            curve = self.curves.get(role)
            if curve is None:
                continue
            nodes = trace_frame_nodes(trace, self.frame)
            if nodes.size and nodes.ndim == 2 and nodes.shape[1] >= 2:
                curve.setData(nodes[:, 0], nodes[:, 1])
            else:
                curve.setData([], [])
        for record in list(self._snapshot_records):
            curve = record.get("curve")
            trace = record.get("trace")
            if curve is None or trace is None:
                continue
            count = trace_frame_count(trace)
            idx = self.frame
            if count > 0:
                idx = min(idx, count - 1)
            nodes = trace_frame_nodes(trace, idx)
            if nodes.size and nodes.ndim == 2 and nodes.shape[1] >= 2:
                curve.setData(nodes[:, 0], nodes[:, 1])
            else:
                curve.setData([], [])

    # -- snapshot overlays ----------------------------------------------
    def _refresh_snapshot_colors(self) -> None:
        indexed = list(enumerate(self._snapshot_records))

        def sort_key(item):
            order, record = item
            iteration = snapshot_iteration(record.get("key"))
            if iteration is None:
                return (1, order, order)
            return (0, iteration, order)

        ordered = sorted(indexed, key=sort_key)
        count = len(ordered)
        for color_index, (_order, record) in enumerate(ordered):
            color = snapshot_gradient_color(color_index, count)
            record["color"] = color
            curve = record.get("curve")
            if curve is not None:
                curve.setPen(pg.mkPen(color, width=2.0))

    def snapshot_overlay_for(self, key):
        for record in self._snapshot_records:
            if record.get("key") == key:
                return record.get("curve")
        return None

    def add_snapshot_overlay(self, key, trace, name="snapshot"):
        if trace is None:
            return None
        existing = self.snapshot_overlay_for(key)
        if existing is not None:
            for record in self._snapshot_records:
                if record.get("key") == key:
                    record["trace"] = trace
            self._render_frame()
            self._notify_alignment_changed()
            return existing
        color = snapshot_gradient_color(len(self._snapshot_records), 1)
        curve = self.plot.plot(
            [],
            [],
            pen=pg.mkPen(color, width=2.0),
        )
        curve._trace_role = "standard"
        curve._snapshot_key = key
        self._snapshot_records.append({
            "key": key,
            "trace": trace,
            "curve": curve,
            "color": color,
        })
        self.snapshot_curves.append(curve)
        self._refresh_snapshot_colors()
        self._render_frame()
        self._notify_alignment_changed()
        return curve

    def remove_snapshot_overlay(self, key) -> None:
        keep = []
        removed = []
        for record in self._snapshot_records:
            if record.get("key") == key:
                removed.append(record)
            else:
                keep.append(record)
        for record in removed:
            curve = record.get("curve")
            if curve is not None:
                try:
                    self.plot.removeItem(curve)
                except Exception:
                    pass
                if curve in self.snapshot_curves:
                    self.snapshot_curves.remove(curve)
        self._snapshot_records = keep
        if removed:
            self._refresh_snapshot_colors()
            self._notify_alignment_changed()

    def clear_snapshot_overlays(self) -> None:
        had_records = bool(self._snapshot_records)
        for record in list(self._snapshot_records):
            curve = record.get("curve")
            if curve is not None:
                try:
                    self.plot.removeItem(curve)
                except Exception:
                    pass
        self._snapshot_records = []
        self.snapshot_curves = []
        if had_records:
            self._notify_alignment_changed()

    def shutdown(self) -> None:
        self.anim_timer.stop()
        self._alignment_callback = None
        self._snapshot_records = []
        self.snapshot_curves = []


# ---------------------------------------------------------------------------
# Controller: rows, base trace jobs and queued snapshots
# ---------------------------------------------------------------------------
class FilamentInverseViewController:
    """Lazy-created plugin view controller for the Filament inverse view."""

    def __init__(self, host, plugin=None, key="filament"):
        self.host = host
        self.plugin = plugin if plugin is not None else getattr(
            host, "plugin", None
        )
        self.key = str(key or "filament")
        self.entries: list[dict] = []
        self.rows: list[FilamentInverseRow] = []
        self.row_widgets = self.rows
        self.snapshot_cache: dict = {}
        self._snapshot_cache = self.snapshot_cache
        self._snapshot_overlays: dict = {}
        self._snapshot_pending: set = set()
        self._snapshot_queue: deque = deque()
        self._snapshot_inflight = None
        self._snapshot_generation = 0
        self._base_generation = 0
        self._base_inflight = None
        self._base_job_map: dict = {}
        self._rendered_result = None
        self._descriptors: list[dict] = []
        self._aligning_rows = False

        self.widget = QWidget()
        layout = QVBoxLayout(self.widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        snapshot_bar = QHBoxLayout()
        snapshot_bar.setContentsMargins(0, 0, 0, 0)
        snapshot_bar.setSpacing(6)
        self.snapshot_label = QLabel("Snapshot:")
        snapshot_bar.addWidget(self.snapshot_label)
        self.snapshot_pass_label = QLabel("Pass:")
        snapshot_bar.addWidget(self.snapshot_pass_label)
        self.snapshot_pass_combo = NoWheelComboBox()
        self.snapshot_pass_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToContents
        )
        self.snapshot_pass_combo.currentIndexChanged.connect(
            self._on_snapshot_pass_changed
        )
        self.pass_combo = self.snapshot_pass_combo
        snapshot_bar.addWidget(self.snapshot_pass_combo)
        self.snapshot_iteration_label = QLabel("Iteration k:")
        snapshot_bar.addWidget(self.snapshot_iteration_label)
        self.snapshot_iteration_spin = QSpinBox()
        self.snapshot_iteration_spin.setRange(0, 0)
        self.snapshot_iteration_spin.setValue(0)
        self.snapshot_iteration_spin.setToolTip(
            "0-based optimizer iteration, matching the Inference steps x-axis."
        )
        self.iteration_spin = self.snapshot_iteration_spin
        self.snapshot_k_spin = self.snapshot_iteration_spin
        snapshot_bar.addWidget(self.snapshot_iteration_spin)
        self.snapshot_add_button = QPushButton("Add")
        self.snapshot_add_button.clicked.connect(
            self._on_add_snapshot_clicked
        )
        self.add_snapshot_button = self.snapshot_add_button
        snapshot_bar.addWidget(self.snapshot_add_button)
        self.snapshot_clear_button = QPushButton("Clear")
        self.snapshot_clear_button.clicked.connect(
            self._on_clear_snapshots_clicked
        )
        self.clear_snapshots_button = self.snapshot_clear_button
        snapshot_bar.addWidget(self.snapshot_clear_button)
        self.snapshot_status_label = QLabel("")
        self.snapshot_status_label.setTextFormat(Qt.TextFormat.RichText)
        self.snapshot_status_label.setStyleSheet(f"color: {MUTED};")
        self.status_label = self.snapshot_status_label
        snapshot_bar.addWidget(self.snapshot_status_label, 1)
        layout.addLayout(snapshot_bar)

        self.rows_scroll = QScrollArea()
        self.rows_scroll.setWidgetResizable(True)
        self.rows_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.rows_container = QWidget()
        self.rows_layout = QVBoxLayout(self.rows_container)
        self.rows_layout.setContentsMargins(0, 0, 0, 0)
        self.rows_layout.setSpacing(6)
        self.rows_scroll.setWidget(self.rows_container)
        layout.addWidget(self.rows_scroll, 1)

        self._row_align_timer = QTimer(self.widget)
        self._row_align_timer.setSingleShot(True)
        self._row_align_timer.setInterval(0)
        self._row_align_timer.timeout.connect(self._align_row_plots)

        self._image_status = ""
        self._set_snapshot_controls_enabled(False)

        entry = getattr(self.plugin, "snapshot_backend_entry", None) or getattr(
            self.plugin, "inverse_view_backend_entry", None
        ) or FILAMENT_SNAPSHOT_BACKEND_ENTRY
        self._backend_entry = str(entry)
        self.base_controller = BackendJobController(
            self._backend_entry, self.widget
        )
        self.base_controller.finished.connect(self._on_base_finished)
        self.base_controller.failed.connect(self._on_base_failed)
        self.base_controller.cancelled.connect(self._on_base_cancelled)
        self.snapshot_controller = BackendJobController(
            self._backend_entry, self.widget
        )
        self.snapshot_controller.finished.connect(
            self._on_snapshot_finished
        )
        self.snapshot_controller.failed.connect(self._on_snapshot_failed)
        self.snapshot_controller.cancelled.connect(
            self._on_snapshot_cancelled
        )

    # -- helper state ----------------------------------------------------
    def _set_status(self, text: str) -> None:
        self._image_status = str(text or "")
        self.snapshot_status_label.setText(self._image_status)

    def _schedule_row_alignment(self, *_args) -> None:
        timer = getattr(self, "_row_align_timer", None)
        if timer is None or getattr(self, "_aligning_rows", False):
            return
        if not timer.isActive():
            timer.start()

    def _align_row_plots(self, *_args) -> None:
        if getattr(self, "_aligning_rows", False):
            return
        plots = [
            getattr(row, "plot", None)
            for row in getattr(self, "rows", ())
            if getattr(row, "plot", None) is not None
        ]
        if not plots:
            return
        self._aligning_rows = True
        try:
            align_plot_axes(plots, sides=("left", "right"))
        finally:
            self._aligning_rows = False

    def _set_snapshot_controls_enabled(self, enabled: bool) -> None:
        for widget in (
            self.snapshot_pass_combo,
            self.snapshot_iteration_spin,
            self.snapshot_add_button,
            self.snapshot_clear_button,
        ):
            widget.setEnabled(bool(enabled))

    def _selected_row_index(self):
        data = self.snapshot_pass_combo.currentData()
        if data is None:
            return None
        try:
            idx = int(data)
        except (TypeError, ValueError):
            return None
        if 0 <= idx < len(self.rows):
            return idx
        return None

    def _selected_row(self):
        idx = self._selected_row_index()
        if idx is None:
            return None
        return self.rows[idx]

    def _on_snapshot_pass_changed(self, *_args) -> None:
        idx = self._selected_row_index()
        if idx is None:
            self.snapshot_iteration_spin.setRange(0, 0)
            return
        descriptor = self._descriptors[idx] if idx < len(
            self._descriptors
        ) else {}
        max_k = int(descriptor.get("max_iteration", -1))
        maximum = max(0, max_k)
        current = self.snapshot_iteration_spin.value()
        self.snapshot_iteration_spin.blockSignals(True)
        try:
            self.snapshot_iteration_spin.setRange(0, maximum)
            if max_k >= 0:
                self.snapshot_iteration_spin.setValue(min(current, maximum))
            else:
                self.snapshot_iteration_spin.setValue(0)
        finally:
            self.snapshot_iteration_spin.blockSignals(False)

    # -- view lifecycle --------------------------------------------------
    def render(self, host, result=None):
        if host is not None:
            self.host = host
        if result is None:
            result = getattr(self.host, "_last_view_result", None)
        if getattr(self.host, "_live_mode", False):
            self._rendered_result = None
            self.entries = []
            self._clear_result_state()
            return
        if result is self._rendered_result and self.rows:
            for row in self.rows:
                row.pause()
            return
        self._clear_result_state()
        if not entries_eligible(result):
            self._set_status(
                "Filament view requires one external/simulation condition "
                "per pass."
            )
            self._set_snapshot_controls_enabled(False)
            return

        self._rendered_result = result
        self.entries = [
            entry for entry in result.get("results_summary", [])
            if isinstance(entry, dict)
        ]
        self._descriptors = self._build_descriptors()
        for descriptor in self._descriptors:
            row = FilamentInverseRow(
                descriptor, parent=self.rows_container
            )
            row.set_alignment_callback(self._schedule_row_alignment)
            self.rows.append(row)
            self.rows_layout.addWidget(row, 1)
        self.snapshot_pass_combo.blockSignals(True)
        try:
            self.snapshot_pass_combo.clear()
            for idx, descriptor in enumerate(self._descriptors):
                self.snapshot_pass_combo.addItem(
                    str(descriptor.get("label") or f"Pass {idx + 1}"),
                    idx,
                )
            if self._descriptors:
                self.snapshot_pass_combo.setCurrentIndex(0)
        finally:
            self.snapshot_pass_combo.blockSignals(False)
        self._set_snapshot_controls_enabled(bool(self.rows))
        self._on_snapshot_pass_changed()
        if not self.rows:
            return
        self._schedule_row_alignment()
        self._dispatch_base_jobs()

    def _build_descriptors(self) -> list[dict]:
        descriptors = []
        for row_index, entry in enumerate(self.entries):
            raw_ext = entry.get("ext_params_list") or []
            raw_sim = entry.get("sim_params_list") or []
            ext_params = (
                dict(raw_ext[0])
                if len(raw_ext) == 1 and isinstance(raw_ext[0], dict)
                else {}
            )
            sim_params = (
                dict(raw_sim[0])
                if len(raw_sim) == 1 and isinstance(raw_sim[0], dict)
                else {}
            )
            descriptors.append({
                "row_index": row_index,
                "entry": entry,
                "label": _row_label(self.host, entry, row_index),
                "int_idx": _entry_int_idx(entry),
                "pass_index": _entry_pass_index(entry, row_index),
                "pass_name": _entry_pass_name(
                    entry, _entry_pass_index(entry, row_index)
                ),
                "param_keys": entry_param_keys(entry),
                "ext_params": ext_params,
                "sim_params": sim_params,
                "condition_key": condition_cache_key(ext_params, sim_params),
                "max_iteration": max_visible_iteration(entry),
            })
        return descriptors

    def invalidate(self, host=None):
        self._rendered_result = None
        self.entries = []
        self._clear_result_state()
        self._set_status("")
        self._set_snapshot_controls_enabled(False)

    def shutdown(self):
        try:
            self._row_align_timer.stop()
        except Exception:
            pass
        self._clear_result_state()
        try:
            self.base_controller.shutdown()
            self.snapshot_controller.shutdown()
        except Exception:
            pass
        for row in self.rows:
            try:
                row.shutdown()
            except Exception:
                pass

    def _clear_result_state(self):
        try:
            self._row_align_timer.stop()
        except Exception:
            pass
        self._base_generation += 1
        self._snapshot_generation += 1
        self._base_inflight = None
        self._snapshot_inflight = None
        self._base_job_map = {}
        self._snapshot_queue.clear()
        self._snapshot_pending.clear()
        self._snapshot_overlays.clear()
        self.snapshot_cache.clear()
        for row in self.rows:
            try:
                row.shutdown()
            except Exception:
                pass
            try:
                self.rows_layout.removeWidget(row)
                row.deleteLater()
            except Exception:
                pass
        self.rows = []
        self.row_widgets = self.rows
        self._descriptors = []
        self.snapshot_pass_combo.blockSignals(True)
        try:
            self.snapshot_pass_combo.clear()
        finally:
            self.snapshot_pass_combo.blockSignals(False)

    # -- base trace batch ------------------------------------------------
    def _base_jobs(self) -> list[dict]:
        jobs = []
        initial_kind = _host_initial_kind(self.host)
        for descriptor in self._descriptors:
            row_index = int(descriptor["row_index"])
            label = str(descriptor["label"])
            ext = descriptor["ext_params"]
            sim = descriptor["sim_params"]
            for role in ("truth", "guess", "inferred"):
                state = reconstruct_state(
                    self.host,
                    self.entries,
                    row_index,
                    mode=role,
                )
                if state is None:
                    state = _truth_state(
                        self.host, self.entries[row_index]
                    )
                payload = build_snapshot_payload(
                    state,
                    ext,
                    sim,
                    initial_kind=initial_kind,
                    job_id=f"base:{row_index}:{role}",
                    label=f"{label} \u00b7 {role}",
                    row_index=row_index,
                    role=role,
                    k=0,
                    metadata={"kind": "base"},
                )
                jobs.append(payload)
        return jobs

    def _dispatch_base_jobs(self) -> None:
        jobs = self._base_jobs()
        if not jobs:
            return
        self._base_job_map = {
            str(job["job_id"]): (
                int(job["row_index"]),
                str(job["role"]),
            )
            for job in jobs
        }
        self._base_generation += 1
        token = self._base_generation
        payload = {"jobs": jobs}
        runner = getattr(self.plugin, "inverse_view_job_runner", None)
        if callable(runner):
            try:
                raw = _invoke_job_runner(runner, payload)
            except Exception as exc:
                self._on_base_failed(None, f"{type(exc).__name__}: {exc}")
                return
            if token == self._base_generation:
                self._apply_base_results(
                    jobs, _result_items(raw)
                )
            return
        self._base_inflight = token
        self.base_controller.request_payload(payload)

    def _on_base_finished(self, seq, result) -> None:
        token = self._base_inflight
        self._base_inflight = None
        if token != self._base_generation:
            return
        jobs = list(self._base_job_map.keys())
        # Reconstruct job order from the map (ordered dict in Python).
        if jobs:
            descriptors_jobs = [
                {"job_id": job_id} for job_id in self._base_job_map
            ]
            self._apply_base_results(
                descriptors_jobs, _result_items(result)
            )

    def _on_base_failed(self, seq, message) -> None:
        self._base_inflight = None
        self._set_status(f"Filament traces failed: {message}")

    def _on_base_cancelled(self, seq) -> None:
        self._base_inflight = None

    def _apply_base_results(self, jobs, items) -> None:
        items = list(items or [])
        by_id = {}
        if items and all(
            isinstance(item, dict) and item.get("job_id") is not None
            for item in items
        ):
            for item in items:
                by_id[str(item.get("job_id"))] = item
        per_row: dict[int, dict] = {}
        errors = []
        for index, job in enumerate(jobs):
            job_id = str(job.get("job_id", ""))
            if by_id:
                item = by_id.get(job_id)
                mapped = self._base_job_map.get(job_id)
                if mapped is None and isinstance(job, dict):
                    if job.get("row_index") is not None:
                        mapped = (
                            int(job["row_index"]),
                            str(job.get("role") or ""),
                        )
            else:
                item = items[index] if index < len(items) else {
                    "error": "No trace result returned."
                }
                mapped = self._base_job_map.get(job_id)
            if mapped is None:
                continue
            row_idx, role = mapped
            if item is None:
                errors.append(f"{job_id}: no result")
                continue
            if _is_error_item(item):
                errors.append(f"{job_id}: {_error_text(item)}")
                continue
            trace = _unwrap_trace_item(item)
            if not _looks_like_trace(trace):
                errors.append(f"{job_id}: invalid trace result")
                continue
            per_row.setdefault(row_idx, {})[role] = trace
        for row_idx, roles in per_row.items():
            if 0 <= row_idx < len(self.rows):
                self.rows[row_idx].set_traces(roles)
        if errors:
            suffix = "" if len(errors) == 1 else "s"
            self._set_status(
                f"Filament trace error{suffix}: " + "; ".join(errors[:2])
            )
        else:
            self._set_status(
                f"Loaded {len(self.rows)} pass row(s)."
            )

    # -- snapshots -------------------------------------------------------
    def _on_add_snapshot_clicked(self) -> None:
        row_idx = self._selected_row_index()
        if row_idx is None or not self._descriptors:
            self._set_status("No pass selected for snapshot.")
            return
        descriptor = self._descriptors[row_idx]
        max_k = int(descriptor.get("max_iteration", -1))
        k = int(self.snapshot_iteration_spin.value())
        if max_k < 0:
            self._set_status("No visible trajectory for this pass.")
            return
        if k < 0 or k > max_k:
            self._set_status(
                f"Iteration {k} is outside the visible trajectory (0..{max_k})."
            )
            return
        key = snapshot_cache_key(
            descriptor["entry"],
            k,
            ext_params=descriptor["ext_params"],
            sim_params=descriptor["sim_params"],
        )
        if key in self.snapshot_cache:
            row = self.rows[row_idx]
            if self._snapshot_overlays.get(key) is None:
                curve = row.add_snapshot_overlay(
                    key, self.snapshot_cache[key]
                )
                if curve is not None:
                    self._snapshot_overlays[key] = (row, curve)
            self._set_status(
                f"Pass {descriptor['pass_name']}, iteration {k} (cached)."
            )
            return
        if key in self._snapshot_pending:
            self._set_status(
                f"Pass {descriptor['pass_name']}, iteration {k} pending..."
            )
            return
        state = reconstruct_state(
            self.host,
            self.entries,
            row_idx,
            mode="snapshot",
            k=k,
        )
        if state is None:
            self._set_status(
                f"No visible trajectory point at iteration {k}."
            )
            return
        job = build_snapshot_payload(
            state,
            descriptor["ext_params"],
            descriptor["sim_params"],
            initial_kind=_host_initial_kind(self.host),
            job_id=(
                f"snapshot:{descriptor['int_idx']}:"
                f"{descriptor['pass_index']}:{k}"
            ),
            label=(
                f"{descriptor['label']} \u00b7 snapshot k={k}"
            ),
            row_index=row_idx,
            role="snapshot",
            k=k,
            metadata={
                "kind": "snapshot",
                "pass_name": descriptor["pass_name"],
            },
        )
        pending = {
            "key": key,
            "row_index": row_idx,
            "k": k,
            "payload": job,
            "token": self._snapshot_generation,
        }
        self._snapshot_pending.add(key)
        runner = getattr(self.plugin, "inverse_view_job_runner", None)
        if callable(runner):
            self._run_snapshot_sync(runner, pending)
            return
        self._snapshot_queue.append(pending)
        self._start_next_snapshot()

    def _run_snapshot_sync(self, runner, pending) -> None:
        token = pending["token"]
        key = pending["key"]
        try:
            raw = _invoke_job_runner(runner, pending["payload"])
        except Exception as exc:
            if token == self._snapshot_generation:
                self._snapshot_pending.discard(key)
                self._set_status(
                    f"Snapshot failed: {type(exc).__name__}: {exc}"
                )
            return
        if token != self._snapshot_generation:
            return
        result = _single_result(raw)
        if _is_error_item(result):
            self._snapshot_pending.discard(key)
            self._set_status(f"Snapshot failed: {_error_text(result)}")
            return
        trace = _unwrap_trace_item(result)
        if not _looks_like_trace(trace):
            self._snapshot_pending.discard(key)
            self._set_status("Snapshot returned an invalid trace.")
            return
        self._accept_snapshot(pending, trace)

    def _start_next_snapshot(self) -> None:
        if self._snapshot_inflight is not None:
            return
        while self._snapshot_queue:
            pending = self._snapshot_queue.popleft()
            if pending.get("token") != self._snapshot_generation:
                continue
            key = pending["key"]
            if key not in self._snapshot_pending:
                continue
            self._snapshot_inflight = pending
            self.snapshot_controller.request_payload(pending["payload"])
            return

    def _on_snapshot_finished(self, seq, result) -> None:
        pending = self._snapshot_inflight
        self._snapshot_inflight = None
        if pending is None:
            self._start_next_snapshot()
            return
        token = pending.get("token")
        key = pending.get("key")
        if token == self._snapshot_generation:
            item = _single_result(result)
            if _is_error_item(item):
                self._snapshot_pending.discard(key)
                self._set_status(f"Snapshot failed: {_error_text(item)}")
            else:
                trace = _unwrap_trace_item(item)
                if _looks_like_trace(trace):
                    self._accept_snapshot(pending, trace)
                else:
                    self._snapshot_pending.discard(key)
                    self._set_status("Snapshot returned an invalid trace.")
        self._start_next_snapshot()

    def _on_snapshot_failed(self, seq, message) -> None:
        pending = self._snapshot_inflight
        self._snapshot_inflight = None
        if (
            pending is not None
            and pending.get("token") == self._snapshot_generation
        ):
            self._snapshot_pending.discard(pending.get("key"))
            self._set_status(f"Snapshot failed: {message}")
        self._start_next_snapshot()

    def _on_snapshot_cancelled(self, seq) -> None:
        pending = self._snapshot_inflight
        self._snapshot_inflight = None
        if pending is not None:
            self._snapshot_pending.discard(pending.get("key"))
        self._start_next_snapshot()

    def _accept_snapshot(self, pending: dict, trace) -> None:
        key = pending["key"]
        self._snapshot_pending.discard(key)
        if pending.get("token") != self._snapshot_generation:
            return
        row_idx = int(pending.get("row_index", -1))
        if not (0 <= row_idx < len(self.rows)):
            return
        row = self.rows[row_idx]
        self.snapshot_cache[key] = trace
        curve = row.add_snapshot_overlay(key, trace)
        if curve is not None:
            self._snapshot_overlays[key] = (row, curve)
        self._set_status(
            f"Added snapshot for pass {row.label_text}, "
            f"iteration {pending.get('k')}."
        )

    def _on_clear_snapshots_clicked(self) -> None:
        self.clear_snapshots()

    def clear_snapshots(self) -> None:
        self._snapshot_generation += 1
        self._snapshot_queue.clear()
        self._snapshot_pending.clear()
        self._snapshot_overlays.clear()
        self.snapshot_cache.clear()
        for row in self.rows:
            try:
                row.clear_snapshot_overlays()
            except Exception:
                pass
        self._set_status("Cleared snapshots.")


__all__ = [
    "FilamentInverseRow",
    "FilamentInverseViewController",
    "best_local_segment_index",
    "build_snapshot_payload",
    "condition_cache_key",
    "entries_eligible",
    "entry_initial_value",
    "entry_inferred_value",
    "entry_param_keys",
    "json_safe",
    "max_visible_iteration",
    "reconstruct_state",
    "resolve_iteration_vector",
    "snapshot_cache_key",
    "trace_frame_nodes",
    "trace_frame_count",
    "trace_static",
    "trajectory_segments",
    "visible_trajectory_segments",
]
