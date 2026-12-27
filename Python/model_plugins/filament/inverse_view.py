"""Filament-specific inverse plot view: pass playback and iteration traces.

The generic inverse shell owns the view dropdown, lazy plugin-view lifecycle
and plot stack.  This module supplies the Filament view widget/controller.  It
also keeps the eligibility, trajectory-state and simulation-request helpers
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
from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QComboBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QSlider,
    QStackedWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from gui_common.plot_alignment import align_plot_axes
from gui_common.plot_legend import (
    anchor_pyqtgraph_legend,
    auto_legend_corner,
    plot_viewport_rect,
    pyqtgraph_legend_size,
)
from gui_common.plot_settings import (
    padded_range,
    series_bounds,
    to_plot_range,
)
from gui_common.theme import (
    AMBER,
    BORDER,
    MUTED,
    PLOT_BG,
    PURPLE,
    SKY,
    SURFACE,
    TEXT,
)
from gui_common.ui import NoWheelComboBox, pause_icon, play_icon
from gui_common.workers import BackendJobController
from model_plugins.filament.adapter import FILAMENT_SNAPSHOT_BACKEND_ENTRY

TRUTH_COLOR = "#FFFFFF"
INFERRED_COLOR = PURPLE


# ---------------------------------------------------------------------------
# Pure helpers: eligibility, state reconstruction and simulation payloads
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
            frame_nodes = getattr(frame, "nodes", None)
            if frame_nodes is not None:
                return np.asarray(frame_nodes, dtype=float)
        except Exception:
            pass
    return np.zeros((0, 2), dtype=float)


def trace_all_frame_coordinates(trace):
    """Return flattened x/y coordinates for every frame of a trace."""
    if trace is None:
        return None
    nodes = trace_nodes_array(trace)
    count = trace_frame_count(trace)
    if nodes.shape[0] > 0 and (count <= 0 or nodes.shape[0] >= count):
        return nodes[..., 0].ravel(), nodes[..., 1].ravel()
    count = max(count, int(nodes.shape[0]))
    xs = []
    ys = []
    for index in range(count):
        frame_nodes = trace_frame_nodes(trace, index)
        try:
            arr = np.asarray(frame_nodes, dtype=float)
        except (TypeError, ValueError):
            continue
        if arr.ndim != 2 or arr.shape[1] < 2 or arr.shape[0] == 0:
            continue
        xs.append(arr[:, 0].ravel())
        ys.append(arr[:, 1].ravel())
    if not xs:
        return None
    return np.concatenate(xs), np.concatenate(ys)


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
    """One pass row with independent time and iteration playback controls."""

    mode_changed = Signal(bool)

    def __init__(self, descriptor: dict, parent=None):
        super().__init__(parent)
        self.descriptor = dict(descriptor or {})
        self.row_index = int(self.descriptor.get("row_index", 0) or 0)
        self.label_text = str(self.descriptor.get("label") or "")
        self.entry = self.descriptor.get("entry") or {}
        self.traces: dict[str, Any] = {}
        self.frame = 0
        self.frame_max = 0
        try:
            raw_iteration = int(self.descriptor.get("max_iteration", -1))
        except (TypeError, ValueError):
            raw_iteration = -1
        self.has_iteration_trajectory = raw_iteration >= 0
        self.iteration_max = (
            max(0, raw_iteration) if self.has_iteration_trajectory else 0
        )
        self.iteration = self.iteration_max
        self.playing = False
        self.static = True
        self._reported_static = None
        self._iteration_traces: dict[int, Any] = {}
        self._iteration_pending: set[int] = set()
        self._iteration_errors: dict[int, str] = {}
        self._iteration_trace = None
        self._iteration_callback = None
        self._alignment_callback = None
        self._legend_corner = None

        self.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)

        self.playback_widget = QWidget(self)
        self.playback_widget.setObjectName("filamentPlaybackControls")
        playback = QGridLayout(self.playback_widget)
        playback.setContentsMargins(0, 0, 0, 0)
        playback.setHorizontalSpacing(6)
        playback.setVerticalSpacing(2)
        playback.setColumnStretch(1, 1)

        self.iteration_caption = QLabel("Iteration")
        self.iteration_caption.setMinimumWidth(58)
        self.iteration_caption.setStyleSheet(f"color: {MUTED};")
        playback.addWidget(self.iteration_caption, 0, 0)

        self.iteration_slider = QSlider(Qt.Orientation.Horizontal)
        self.iteration_slider.setRange(0, 0)
        self.iteration_slider.setValue(0)
        self.iteration_slider.setEnabled(False)
        self.iteration_slider.valueChanged.connect(
            self._on_iteration_slider_changed
        )
        playback.addWidget(self.iteration_slider, 0, 1)

        self.iteration_value_label = QLabel("k = -")
        self.iteration_value_label.setMinimumWidth(145)
        self.iteration_value_label.setStyleSheet(f"color: {MUTED};")
        playback.addWidget(self.iteration_value_label, 0, 2)

        self.iteration_play_button = QToolButton()
        self.iteration_play_button.setFixedSize(32, 26)
        self.iteration_play_button.setIconSize(QSize(18, 18))
        self.iteration_play_button.setIcon(play_icon())
        self.iteration_play_button.setEnabled(False)
        self.iteration_play_button.setToolTip("Play iteration playback")
        self.iteration_play_button.clicked.connect(self.toggle_play)
        playback.addWidget(self.iteration_play_button, 0, 3)

        self.time_caption = QLabel("Time")
        self.time_caption.setMinimumWidth(58)
        self.time_caption.setStyleSheet(f"color: {MUTED};")
        playback.addWidget(self.time_caption, 1, 0)

        self.frame_slider = QSlider(Qt.Orientation.Horizontal)
        self.frame_slider.setRange(0, 0)
        self.frame_slider.setEnabled(False)
        self.frame_slider.valueChanged.connect(self._on_slider_changed)
        self.slider = self.frame_slider
        playback.addWidget(self.frame_slider, 1, 1)

        self.time_label = QLabel("t = -")
        self.time_label.setMinimumWidth(145)
        self.time_label.setStyleSheet(f"color: {MUTED};")
        playback.addWidget(self.time_label, 1, 2)

        self.time_play_button = QToolButton()
        self.time_play_button.setFixedSize(32, 26)
        self.time_play_button.setIconSize(QSize(18, 18))
        self.time_play_button.setIcon(play_icon())
        self.time_play_button.setEnabled(False)
        self.time_play_button.setToolTip("Play time playback")
        self.time_play_button.clicked.connect(self.toggle_play)
        self.play_button = self.time_play_button
        self.play_pause_button = self.time_play_button
        playback.addWidget(self.time_play_button, 1, 3)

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
        layout.addWidget(self.plot_widget, 1)
        layout.addWidget(self.playback_widget, 0)
        self.plot.vb.sigResized.connect(self._notify_alignment_changed)
        self.plot.vb.sigRangeChanged.connect(self._notify_alignment_changed)
        self._auto_fit_active = True
        self._plot_settings_state = None
        self.plot.vb.sigRangeChangedManually.connect(
            self._on_user_range_changed
        )

        self.anim_timer = QTimer(self)
        self.anim_timer.setInterval(33)
        self.anim_timer.timeout.connect(self._advance)
        self.timer = self.anim_timer

        self.curves = {}
        curve_specs = (
            ("truth", TRUTH_COLOR, 5.0, 180, Qt.PenStyle.DashLine),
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
        self.inferred_curve = self.curves["inferred"]
        self.legend = self.plot.addLegend(
            offset=(8, 8),
            brush=pg.mkBrush(SURFACE),
            pen=pg.mkPen(BORDER),
            labelTextColor=TEXT,
        )
        self.legend.addItem(self.truth_curve, "Truth")
        self.legend.addItem(self.inferred_curve, "Inferred")

    # -- trace installation / geometry -----------------------------------
    def set_alignment_callback(self, callback) -> None:
        self._alignment_callback = callback

    def set_iteration_callback(self, callback) -> None:
        self._iteration_callback = callback

    def _notify_alignment_changed(self, *_args) -> None:
        callback = getattr(self, "_alignment_callback", None)
        if callable(callback):
            try:
                callback()
            except Exception:
                pass

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._legend_corner is None:
            self._position_auto_legend()
        self._notify_alignment_changed()

    def _on_user_range_changed(self, *_args) -> None:
        self._auto_fit_active = False

    def set_plot_settings_state(self, state) -> None:
        self._plot_settings_state = state
        # Filament rows unlock equal aspect by default. Re-apply the policy
        # every time a row becomes the active settings target so stale locks
        # from an earlier pass cannot survive a pass switch or Reset defaults.
        lock = (
            bool(getattr(state, "equal_aspect", None))
            if state is not None else False
        )
        try:
            self.plot.setAspectLocked(lock, ratio=1)
        except Exception:
            pass

    def refit_autozoom_from_settings(self) -> bool:
        self._auto_fit_active = True
        return self._apply_full_trace_autozoom(force=True)

    def _legend_corner_series(self):
        series = []
        seen = set()
        traces = list(self.traces.values()) + list(
            self._iteration_traces.values()
        )
        for trace in traces:
            marker = id(trace)
            if marker in seen:
                continue
            seen.add(marker)
            coordinates = trace_all_frame_coordinates(trace)
            if coordinates is not None:
                series.append(coordinates)
        return series

    def _position_auto_legend(self, *, force: bool = False) -> None:
        if self._legend_corner is not None and not force:
            return
        rect = plot_viewport_rect(self.plot_widget, self.plot)
        if not rect.isValid() or rect.width() <= 8 or rect.height() <= 8:
            return
        corner = auto_legend_corner(
            self.plot,
            self.plot_widget,
            pyqtgraph_legend_size(self.legend),
            extra_series=self._legend_corner_series(),
        )
        self._legend_corner = corner
        anchor_pyqtgraph_legend(self.plot, self.legend, corner)

    def _full_trace_bounds(self, log_x: bool = False, log_y: bool = False):
        series = []
        seen = set()
        traces = list(self.traces.values()) + list(
            self._iteration_traces.values()
        )
        for trace in traces:
            marker = id(trace)
            if marker in seen:
                continue
            seen.add(marker)
            coordinates = trace_all_frame_coordinates(trace)
            if coordinates is not None:
                series.append(coordinates)
        if not series:
            return None
        return series_bounds(series, log_x=log_x, log_y=log_y)

    def _apply_full_trace_autozoom(self, *, force: bool = False) -> bool:
        if not force and not self._auto_fit_active:
            return False
        state = self._plot_settings_state
        log_x = bool(getattr(state, "x_log", False))
        log_y = bool(getattr(state, "y_log", False))
        bounds = self._full_trace_bounds(log_x=log_x, log_y=log_y)
        fit_x = fit_y = None
        if bounds is not None:
            fit_x = padded_range(bounds[0], bounds[1], is_log=log_x)
            fit_y = padded_range(bounds[2], bounds[3], is_log=log_y)
        if state is None and fit_x is None:
            return False
        try:
            current = self.plot.vb.viewRange()
            x_range = (float(current[0][0]), float(current[0][1]))
            y_range = (float(current[1][0]), float(current[1][1]))
        except Exception:
            return False
        if state is None:
            x_range, y_range = fit_x, fit_y
        else:
            if state.x_auto:
                if fit_x is not None:
                    x_range = fit_x
            elif state.x_min is not None and state.x_max is not None:
                try:
                    x_range = to_plot_range(
                        float(state.x_min), float(state.x_max), log_x
                    )
                except (TypeError, ValueError):
                    return False
            if state.y_auto:
                if fit_y is not None:
                    y_range = fit_y
            elif state.y_min is not None and state.y_max is not None:
                try:
                    y_range = to_plot_range(
                        float(state.y_min), float(state.y_max), log_y
                    )
                except (TypeError, ValueError):
                    return False
        if not (
            all(math.isfinite(value) for value in (*x_range, *y_range))
            and x_range[0] < x_range[1]
            and y_range[0] < y_range[1]
        ):
            return False
        try:
            self.plot.vb.setRange(
                xRange=x_range,
                yRange=y_range,
                padding=0.0,
                update=True,
                disableAutoRange=True,
            )
        except Exception:
            return False
        return True

    def set_role_trace(self, role: str, trace) -> None:
        if trace is None:
            return
        role = str(role)
        if role not in self.curves:
            return
        self.traces[role] = trace
        self._legend_corner = None
        if role == "inferred" and self.has_iteration_trajectory:
            self._iteration_traces[self.iteration_max] = trace
            if self.iteration == self.iteration_max or self._iteration_trace is None:
                self._iteration_trace = trace
        self._configure_playback()
        self._render_frame()
        self._apply_full_trace_autozoom()
        self._position_auto_legend()
        QTimer.singleShot(0, self._position_auto_legend)
        self._notify_alignment_changed()

    def set_traces(self, traces: dict) -> None:
        self.anim_timer.stop()
        self.playing = False
        self.traces = {
            str(role): trace
            for role, trace in dict(traces or {}).items()
            if trace is not None and str(role) in self.curves
        }
        self._legend_corner = None
        self._iteration_traces = {}
        self._iteration_pending.clear()
        self._iteration_errors.clear()
        self._iteration_trace = None
        if self.has_iteration_trajectory:
            self.iteration = self.iteration_max
            inferred = self.traces.get("inferred")
            if inferred is not None:
                self._iteration_traces[self.iteration_max] = inferred
                self._iteration_trace = inferred
        self._configure_playback()
        self._render_frame()
        self._apply_full_trace_autozoom()
        self._position_auto_legend()
        QTimer.singleShot(0, self._position_auto_legend)
        self._notify_alignment_changed()

    def _primary_trace(self):
        for role in ("truth", "inferred"):
            trace = self.traces.get(role)
            if trace is not None:
                return trace
        for trace in self.traces.values():
            if trace is not None:
                return trace
        return None

    def _iterations_enabled(self) -> bool:
        return bool(self.has_iteration_trajectory and self.iteration_max > 0)

    def _current_iteration_ready(self) -> bool:
        if not self._iterations_enabled():
            return True
        return self.iteration in self._iteration_traces

    def _active_axis_range(self) -> int:
        if self.static:
            return self.iteration_max if self._iterations_enabled() else 0
        return self.frame_max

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
        if self._reported_static != self.static:
            self._reported_static = self.static
            self.mode_changed.emit(bool(self.static))
        self.frame_max = max(0, max_count - 1)
        self.frame = min(max(0, self.frame), self.frame_max)
        self.iteration = min(max(0, self.iteration), self.iteration_max)
        self.playing = False
        self.anim_timer.stop()

        show_iterations = self._iterations_enabled()
        show_time = not self.static
        self.playback_widget.setVisible(show_iterations or show_time)

        for widget in (
            self.iteration_caption,
            self.iteration_slider,
            self.iteration_value_label,
        ):
            widget.setVisible(show_iterations)
        self.iteration_play_button.setVisible(show_iterations and self.static)
        for widget in (
            self.time_caption,
            self.frame_slider,
            self.time_label,
            self.time_play_button,
        ):
            widget.setVisible(show_time)

        self.iteration_slider.blockSignals(True)
        try:
            self.iteration_slider.setRange(0, self.iteration_max)
            self.iteration_slider.setValue(self.iteration)
            self.iteration_slider.setEnabled(show_iterations)
        finally:
            self.iteration_slider.blockSignals(False)

        self.frame_slider.blockSignals(True)
        try:
            self.frame_slider.setRange(0, self.frame_max)
            self.frame_slider.setValue(self.frame)
            self.frame_slider.setEnabled(show_time and self.frame_max > 0)
        finally:
            self.frame_slider.blockSignals(False)

        if show_iterations:
            trace = self._iteration_traces.get(self.iteration)
            if trace is not None:
                self._iteration_trace = trace
            elif self._iteration_trace is None:
                self._iteration_trace = self.traces.get("inferred")
            if self.iteration not in self._iteration_traces:
                self._ensure_iteration_trace(self.iteration)
        self._update_iteration_label()
        self._update_time_label()
        self._sync_play_buttons()

    def _play_button_tooltip(self) -> str:
        if self.playing:
            return "Pause playback"
        if self.static:
            return "Play iteration playback"
        return "Play time playback"

    def _sync_play_buttons(self) -> None:
        active_range = self._active_axis_range()
        can_play = active_range > 0 and (
            self.playing or self._current_iteration_ready()
        )
        icon = pause_icon() if self.playing else play_icon()
        tooltip = self._play_button_tooltip()
        self.iteration_play_button.setIcon(icon)
        self.time_play_button.setIcon(icon)
        self.iteration_play_button.setToolTip(tooltip)
        self.time_play_button.setToolTip(tooltip)
        self.iteration_play_button.setEnabled(self.static and can_play)
        self.time_play_button.setEnabled((not self.static) and can_play)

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

    def _update_iteration_label(self) -> None:
        if not self._iterations_enabled():
            self.iteration_value_label.setText("")
            self.iteration_value_label.setToolTip("")
            return
        text = f"k = {self.iteration} / {self.iteration_max}"
        tooltip = ""
        if self.iteration not in self._iteration_traces:
            error = self._iteration_errors.get(self.iteration)
            if error:
                text += " (failed)"
                tooltip = error
            elif self.iteration in self._iteration_pending:
                text += " (loading…)"
                tooltip = f"Simulating iteration {self.iteration}…"
        self.iteration_value_label.setText(text)
        self.iteration_value_label.setToolTip(tooltip)

    # -- iteration traces ------------------------------------------------
    def _ensure_iteration_trace(self, iteration: int) -> None:
        if not self._iterations_enabled():
            return
        iteration = int(iteration)
        if (
            iteration in self._iteration_traces
            or iteration in self._iteration_pending
        ):
            return
        callback = self._iteration_callback
        if not callable(callback):
            self._iteration_errors[iteration] = (
                "Iteration traces are unavailable."
            )
            return
        self._iteration_pending.add(iteration)
        self._iteration_errors.pop(iteration, None)
        try:
            trace = callback(iteration)
        except Exception as exc:
            self._iteration_pending.discard(iteration)
            self._iteration_errors[iteration] = (
                f"{type(exc).__name__}: {exc}"
            )
            return
        if trace is not None:
            self.set_iteration_trace(iteration, trace)

    def _use_inferred_trace(self, trace) -> None:
        old_trace = self._iteration_trace
        target_time = None
        if not self.static and old_trace is not None and old_trace is not trace:
            target_time = trace_time_value(old_trace, self.frame)
        self._iteration_trace = trace
        if target_time is None or not math.isfinite(target_time):
            return
        times = trace_time_array(trace)
        finite = np.isfinite(times)
        if times.size == 0 or not finite.any():
            return
        differences = np.where(finite, np.abs(times - target_time), np.inf)
        index = int(np.argmin(differences))
        index = max(0, min(index, self.frame_max, times.size - 1))
        if index != self.frame:
            self.frame = index
            self.frame_slider.blockSignals(True)
            try:
                self.frame_slider.setValue(index)
            finally:
                self.frame_slider.blockSignals(False)
            self._update_time_label()

    def set_iteration_trace(self, iteration: int, trace) -> None:
        if trace is None:
            return
        try:
            iteration = int(iteration)
        except (TypeError, ValueError):
            return
        self._iteration_traces[iteration] = trace
        self._iteration_pending.discard(iteration)
        self._iteration_errors.pop(iteration, None)
        if iteration == self.iteration:
            self._use_inferred_trace(trace)
            self._render_frame()
        self._update_iteration_label()
        self._sync_play_buttons()

    def set_iteration_error(self, iteration: int, message: str) -> None:
        try:
            iteration = int(iteration)
        except (TypeError, ValueError):
            return
        self._iteration_pending.discard(iteration)
        self._iteration_errors[iteration] = str(message or "Unknown error")
        if iteration == self.iteration:
            if self.playing:
                self.pause()
            self._update_iteration_label()
            self._sync_play_buttons()

    # -- playback --------------------------------------------------------
    def pause(self) -> None:
        self.playing = False
        self.anim_timer.stop()
        self._sync_play_buttons()

    def toggle_play(self) -> None:
        if self._active_axis_range() <= 0:
            return
        if not self.playing and not self._current_iteration_ready():
            self._ensure_iteration_trace(self.iteration)
            self._update_iteration_label()
            self._sync_play_buttons()
            return
        self.playing = not self.playing
        if self.playing:
            if not self.anim_timer.isActive():
                self.anim_timer.start()
        else:
            self.anim_timer.stop()
        self._sync_play_buttons()

    def _advance(self) -> None:
        if not self.playing:
            return
        if self._active_axis_range() <= 0:
            self.pause()
            return
        if not self._current_iteration_ready():
            if self.iteration in self._iteration_errors:
                self.pause()
            return
        if self.static:
            next_iteration = (self.iteration + 1) % (self.iteration_max + 1)
            self.set_iteration(next_iteration)
            return
        next_frame = (self.frame + 1) % (self.frame_max + 1)
        if self.frame_slider.value() == next_frame:
            self._set_frame(next_frame)
        else:
            self.frame_slider.setValue(next_frame)

    def _on_iteration_slider_changed(self, value: int) -> None:
        self.set_iteration(int(value))

    def _on_slider_changed(self, value: int) -> None:
        self._set_frame(int(value))

    def set_iteration(self, iteration: int) -> None:
        try:
            iteration = int(iteration)
        except (TypeError, ValueError):
            iteration = 0
        iteration = max(0, min(iteration, int(self.iteration_max)))
        if self.iteration_slider.value() != iteration:
            self.iteration_slider.blockSignals(True)
            try:
                self.iteration_slider.setValue(iteration)
            finally:
                self.iteration_slider.blockSignals(False)
        self.iteration = iteration
        trace = self._iteration_traces.get(iteration)
        if trace is not None:
            self._use_inferred_trace(trace)
        else:
            self._ensure_iteration_trace(iteration)
        self._update_iteration_label()
        self._render_frame()
        self._sync_play_buttons()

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
        inferred_trace = self._iteration_trace
        for role, trace in self.traces.items():
            curve = self.curves.get(role)
            if curve is None:
                continue
            if role == "inferred" and self._iterations_enabled():
                if inferred_trace is not None:
                    trace = inferred_trace
            nodes = trace_frame_nodes(trace, self.frame)
            if nodes.size and nodes.ndim == 2 and nodes.shape[1] >= 2:
                curve.setData(nodes[:, 0], nodes[:, 1])
            else:
                curve.setData([], [])

    def shutdown(self) -> None:
        self.anim_timer.stop()
        self._alignment_callback = None
        self._iteration_callback = None
        self._iteration_pending.clear()
        self._iteration_errors.clear()


# ---------------------------------------------------------------------------
# Controller: rows, base traces and queued iteration traces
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
        self.iteration_cache: dict = {}
        self._trace_pending: dict = {}
        self._trace_queue: deque = deque()
        self._trace_inflight = None
        self._trace_generation = 0
        self._base_generation = 0
        self._base_inflight = None
        self._base_job_map: dict = {}
        self._rendered_result = None
        self._descriptors: list[dict] = []
        self._row_modes: dict[int, str] = {}
        self._selected_row_index = -1
        self._aligning_rows = False
        self._applying_inspector_selection = False

        self.context_controls = QWidget()
        context_layout = QHBoxLayout(self.context_controls)
        context_layout.setContentsMargins(0, 0, 0, 0)
        context_layout.setSpacing(6)
        pass_caption = QLabel("Pass")
        pass_caption.setStyleSheet(f"color: {MUTED};")
        context_layout.addWidget(pass_caption)
        self.pass_combo = NoWheelComboBox()
        self.pass_combo.setObjectName("filamentPassCombo")
        self.pass_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToContents
        )
        self.pass_combo.setMinimumContentsLength(12)
        self.pass_combo.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        self.pass_combo.setToolTip(
            "Choose which pass to inspect. Each entry shows whether the "
            "pass is static or dynamic once its traces are loaded."
        )
        self.pass_combo.currentIndexChanged.connect(self._on_pass_selected)
        context_layout.addWidget(self.pass_combo)
        self.mode_badge = QLabel("")
        self.mode_badge.setObjectName("filamentModeBadge")
        self.mode_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.mode_badge.setMinimumWidth(72)
        context_layout.addWidget(self.mode_badge)
        self.context_controls.setVisible(False)

        self.widget = QWidget()
        layout = QVBoxLayout(self.widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        self.rows_stack = QStackedWidget()
        self.rows_stack.setObjectName("filamentPassStack")
        layout.addWidget(self.rows_stack, 1)

        self._row_align_timer = QTimer(self.widget)
        self._row_align_timer.setSingleShot(True)
        self._row_align_timer.setInterval(0)
        self._row_align_timer.timeout.connect(self._align_row_plots)

        self._image_status = ""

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
        self.trace_controller = BackendJobController(
            self._backend_entry, self.widget
        )
        self.trace_controller.finished.connect(self._on_trace_finished)
        self.trace_controller.failed.connect(self._on_trace_failed)
        self.trace_controller.cancelled.connect(self._on_trace_cancelled)

    # -- helper state ----------------------------------------------------
    def _set_status(self, text: str) -> None:
        # The shell owns transient notifications; the Filament view keeps
        # only the last status string internally so no extra text row sits
        # between the pass plot and the Results/Log panel.
        self._image_status = str(text or "")

    def _set_mode_badge(self, mode) -> None:
        if mode == "Static":
            color = SKY
            text = "Static"
        elif mode == "Dynamic":
            color = AMBER
            text = "Dynamic"
        else:
            color = MUTED
            text = "Loading\u2026"
        self.mode_badge.setText(text)
        self.mode_badge.setStyleSheet(
            f"color: {color}; border: 1px solid {color}; "
            "border-radius: 8px; padding: 1px 8px; font-weight: 600;"
        )
        self.mode_badge.setVisible(bool(self.rows))

    def _update_pass_item_text(self, row_index: int) -> None:
        if not (0 <= row_index < self.pass_combo.count()):
            return
        if not (0 <= row_index < len(self._descriptors)):
            return
        base = str(
            self._descriptors[row_index].get("label")
            or f"Pass {row_index + 1}"
        )
        mode = self._row_modes.get(row_index)
        if mode is None:
            text = f"{base} \u00b7 Loading\u2026"
        else:
            text = f"{base} \u00b7 {mode}"
        self.pass_combo.setItemText(row_index, text)

    def _update_mode_badge_for_row(self, row_index: int) -> None:
        mode = self._row_modes.get(int(row_index))
        self._set_mode_badge(mode)

    def _on_row_mode_changed(self, row_index: int, is_static: bool) -> None:
        mode = "Static" if is_static else "Dynamic"
        self._row_modes[int(row_index)] = mode
        self._update_pass_item_text(int(row_index))
        if int(row_index) == self._selected_row_index:
            self._set_mode_badge(mode)

    def current_row(self):
        index = int(getattr(self, "_selected_row_index", -1))
        if 0 <= index < len(self.rows):
            return self.rows[index]
        return None

    def current_row_index(self) -> int:
        index = int(getattr(self, "_selected_row_index", -1))
        if 0 <= index < len(self.rows):
            return index
        return -1

    def plot_settings_target(self):
        row = self.current_row()
        plot = getattr(row, "plot", None) if row is not None else None
        if plot is None:
            return None
        label = str(getattr(row, "label_text", "") or "")
        if not label and row is not None:
            label = f"Pass {int(getattr(row, 'row_index', 0)) + 1}"
        target_label = f"Filament \u00b7 {label}" if label else "Filament"
        return f"{self.key}::current", target_label, plot

    def apply_plot_settings(
        self, key, old_state, new_state, changed_fields, reason
    ):
        target = self.plot_settings_target()
        if target is None or str(key) != target[0]:
            return False
        row = self.current_row()
        if row is None:
            return False
        row.set_plot_settings_state(new_state)
        refit_fields = {
            "x_log",
            "y_log",
            "x_auto",
            "y_auto",
            "x_min",
            "x_max",
            "y_min",
            "y_max",
            "equal_aspect",
        }
        if reason in ("prepare", "reset") or bool(
            set(changed_fields) & refit_fields
        ):
            row.refit_autozoom_from_settings()
        return True

    def _notify_plot_target_changed(self) -> None:
        callback = getattr(
            self.host, "_on_plugin_plot_target_changed", None
        )
        if callable(callback):
            try:
                callback(self.key)
            except Exception:
                pass

    def _on_pass_selected(self, index: int) -> None:
        if not (0 <= index < len(self.rows)):
            return
        for row_index, row in enumerate(self.rows):
            if row_index != index:
                row.pause()
        self._selected_row_index = int(index)
        self.rows_stack.setCurrentIndex(int(index))
        self._update_mode_badge_for_row(int(index))
        self._schedule_row_alignment()
        self._notify_plot_target_changed()
        if not self._applying_inspector_selection:
            self._notify_inspector_selection(int(index))

    def _notify_inspector_selection(self, index: int) -> None:
        callback = getattr(self.host, "on_view_selection_changed", None)
        if not callable(callback):
            return
        selection = {
            "entry_index": int(index),
            "row_index": int(index),
        }
        if 0 <= index < len(self._descriptors):
            descriptor = self._descriptors[index]
            if descriptor.get("pass_index") is not None:
                selection["pass_index"] = descriptor.get("pass_index")
            if descriptor.get("pass_name") is not None:
                selection["pass_name"] = descriptor.get("pass_name")
        try:
            callback(self.key, selection)
        except Exception:
            pass

    def _descriptor_index_for_selection(self, selection) -> int:
        if not self._descriptors:
            return -1
        if isinstance(selection, dict):
            for key in ("entry_index", "entry_idx", "row_index"):
                raw = selection.get(key)
                if raw is None:
                    continue
                try:
                    index = int(raw)
                except (TypeError, ValueError):
                    continue
                if 0 <= index < len(self.rows):
                    return index
            pass_index = selection.get("pass_index")
            pass_name = selection.get("pass_name")
            for index, descriptor in enumerate(self._descriptors):
                if pass_index is not None:
                    try:
                        if int(descriptor.get("pass_index")) != int(
                            pass_index
                        ):
                            continue
                    except (TypeError, ValueError):
                        continue
                if pass_name:
                    d_name = str(descriptor.get("pass_name") or "")
                    if d_name and d_name != str(pass_name):
                        continue
                if pass_index is not None or pass_name:
                    return index
        else:
            try:
                index = int(selection)
            except (TypeError, ValueError):
                return -1
            if 0 <= index < len(self.rows):
                return index
        return -1

    def apply_inspector_selection(self, selection) -> bool:
        """Select the pass described by the shell Inspector selection."""
        if selection is None:
            return False
        index = self._descriptor_index_for_selection(selection)
        if not (0 <= index < len(self.rows)):
            return False
        if (
            index == self._selected_row_index
            and self.pass_combo.currentIndex() == index
        ):
            return True
        previous = self._applying_inspector_selection
        self._applying_inspector_selection = True
        try:
            self.pass_combo.blockSignals(True)
            try:
                self.pass_combo.setCurrentIndex(index)
            finally:
                self.pass_combo.blockSignals(False)
            self._on_pass_selected(index)
        finally:
            self._applying_inspector_selection = previous
        return True

    def _schedule_row_alignment(self, *_args) -> None:
        timer = getattr(self, "_row_align_timer", None)
        if timer is None or getattr(self, "_aligning_rows", False):
            return
        if not timer.isActive():
            timer.start()

    def _align_row_plots(self, *_args) -> None:
        if getattr(self, "_aligning_rows", False):
            return
        row = self.current_row()
        plot = getattr(row, "plot", None) if row is not None else None
        if plot is None:
            return
        self._aligning_rows = True
        try:
            align_plot_axes([plot], sides=("left", "right"))
        finally:
            self._aligning_rows = False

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
            return

        self._rendered_result = result
        self.entries = [
            entry for entry in result.get("results_summary", [])
            if isinstance(entry, dict)
        ]
        self._descriptors = self._build_descriptors()
        for descriptor in self._descriptors:
            row = FilamentInverseRow(
                descriptor, parent=self.rows_stack
            )
            row_index = int(descriptor["row_index"])
            row.set_alignment_callback(self._schedule_row_alignment)
            row.set_iteration_callback(
                lambda iteration, idx=row_index: (
                    self._request_iteration_trace(idx, iteration)
                )
            )
            row.mode_changed.connect(
                lambda is_static, idx=row_index: (
                    self._on_row_mode_changed(idx, is_static)
                )
            )
            self.rows.append(row)
            self.rows_stack.addWidget(row)
        if not self.rows:
            return
        self._populate_pass_combo()
        self._schedule_row_alignment()
        self._dispatch_base_jobs()

    def _populate_pass_combo(self) -> None:
        combo = self.pass_combo
        self._row_modes = {}
        combo.blockSignals(True)
        try:
            combo.clear()
            for index, descriptor in enumerate(self._descriptors):
                label = str(
                    descriptor.get("label") or f"Pass {index + 1}"
                )
                combo.addItem(f"{label} \u00b7 Loading\u2026")
            self._selected_row_index = 0 if self.rows else -1
            if self.rows:
                combo.setCurrentIndex(0)
        finally:
            combo.blockSignals(False)
        if self.rows:
            self.rows_stack.setCurrentIndex(0)
            combo.setEnabled(True)
            self.context_controls.setVisible(True)
            self._update_mode_badge_for_row(0)
            self._notify_plot_target_changed()
        else:
            combo.setEnabled(False)
            self.mode_badge.setVisible(False)
            self.context_controls.setVisible(False)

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

    def shutdown(self):
        try:
            self._row_align_timer.stop()
        except Exception:
            pass
        self._clear_result_state()
        try:
            self.base_controller.shutdown()
            self.trace_controller.shutdown()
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
        self._trace_generation += 1
        self._base_inflight = None
        self._trace_inflight = None
        self._base_job_map = {}
        self._trace_queue.clear()
        self._trace_pending.clear()
        self.iteration_cache.clear()
        self._row_modes = {}
        self._selected_row_index = -1
        for row in self.rows:
            try:
                row.shutdown()
            except Exception:
                pass
            try:
                self.rows_stack.removeWidget(row)
                row.deleteLater()
            except Exception:
                pass
        self.rows = []
        self.row_widgets = self.rows
        self._descriptors = []
        try:
            self.pass_combo.blockSignals(True)
            self.pass_combo.clear()
            self.pass_combo.blockSignals(False)
            self.pass_combo.setEnabled(False)
            self.mode_badge.setVisible(False)
            self.context_controls.setVisible(False)
        except Exception:
            pass
        self._notify_plot_target_changed()

    # -- base trace batch ------------------------------------------------
    def _base_jobs(self) -> list[dict]:
        jobs = []
        initial_kind = _host_initial_kind(self.host)
        for descriptor in self._descriptors:
            row_index = int(descriptor["row_index"])
            label = str(descriptor["label"])
            ext = descriptor["ext_params"]
            sim = descriptor["sim_params"]
            for role in ("truth", "inferred"):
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
            if not (0 <= row_idx < len(self.rows)):
                continue
            row = self.rows[row_idx]
            row.set_traces(roles)
            if "inferred" in roles and row_idx < len(self._descriptors):
                descriptor = self._descriptors[row_idx]
                max_k = int(descriptor.get("max_iteration", -1))
                if max_k >= 0:
                    key = snapshot_cache_key(
                        descriptor["entry"],
                        max_k,
                        ext_params=descriptor["ext_params"],
                        sim_params=descriptor["sim_params"],
                    )
                    self.iteration_cache.setdefault(key, roles["inferred"])
        if errors:
            suffix = "" if len(errors) == 1 else "s"
            self._set_status(
                f"Filament trace error{suffix}: " + "; ".join(errors[:2])
            )

    # -- iteration traces ------------------------------------------------
    def _iteration_job(self, row_index: int, iteration: int) -> dict | None:
        if not (0 <= row_index < len(self._descriptors)):
            return None
        descriptor = self._descriptors[row_index]
        state = reconstruct_state(
            self.host,
            self.entries,
            row_index,
            mode="snapshot",
            k=iteration,
        )
        if state is None:
            return None
        return build_snapshot_payload(
            state,
            descriptor["ext_params"],
            descriptor["sim_params"],
            initial_kind=_host_initial_kind(self.host),
            job_id=(
                f"iteration:{descriptor['int_idx']}:"
                f"{descriptor['pass_index']}:{iteration}"
            ),
            label=(
                f"{descriptor['label']} \u00b7 iteration k={iteration}"
            ),
            row_index=row_index,
            role="iteration",
            k=iteration,
            metadata={
                "kind": "iteration",
                "pass_name": descriptor["pass_name"],
            },
        )

    def _request_iteration_trace(self, row_index: int, iteration: int):
        if not (0 <= row_index < len(self.rows)):
            return None
        if not (0 <= row_index < len(self._descriptors)):
            return None
        try:
            k = int(iteration)
        except (TypeError, ValueError):
            return None
        descriptor = self._descriptors[row_index]
        row = self.rows[row_index]
        max_k = int(descriptor.get("max_iteration", -1))
        if max_k < 0 or k < 0 or k > max_k:
            row.set_iteration_error(
                k, f"No visible trajectory point at iteration {k}."
            )
            return None
        key = snapshot_cache_key(
            descriptor["entry"],
            k,
            ext_params=descriptor["ext_params"],
            sim_params=descriptor["sim_params"],
        )
        cached = self.iteration_cache.get(key)
        if cached is not None:
            return cached
        if key in self._trace_pending:
            self._prioritize_trace_key(key)
            return None
        payload = self._iteration_job(row_index, k)
        if payload is None:
            row.set_iteration_error(
                k, f"No visible trajectory point at iteration {k}."
            )
            return None
        request = {
            "key": key,
            "row_index": row_index,
            "k": k,
            "payload": payload,
            "token": self._trace_generation,
        }
        self._submit_trace_request(request, priority=True)
        return None

    def _submit_trace_request(self, request: dict, *, priority=False) -> None:
        key = request["key"]
        if key in self._trace_pending:
            self._prioritize_trace_key(key)
            return
        self._trace_pending[key] = request
        runner = getattr(self.plugin, "inverse_view_job_runner", None)
        if callable(runner):
            self._run_trace_request_sync(runner, request)
            return
        if priority:
            self._trace_queue.appendleft(key)
        else:
            self._trace_queue.append(key)
        self._start_next_trace_request()

    def _prioritize_trace_key(self, key) -> None:
        if self._trace_inflight is not None and (
            self._trace_inflight.get("key") == key
        ):
            return
        try:
            self._trace_queue.remove(key)
        except ValueError:
            return
        self._trace_queue.appendleft(key)

    def _run_trace_request_sync(self, runner, request: dict) -> None:
        token = request.get("token")
        try:
            raw = _invoke_job_runner(runner, request["payload"])
        except Exception as exc:
            if token == self._trace_generation:
                self._finish_trace_request(
                    request,
                    error=f"{type(exc).__name__}: {exc}",
                )
            return
        if token != self._trace_generation:
            return
        result = _single_result(raw)
        if _is_error_item(result):
            self._finish_trace_request(
                request, error=_error_text(result)
            )
            return
        trace = _unwrap_trace_item(result)
        if not _looks_like_trace(trace):
            self._finish_trace_request(
                request, error="Invalid trace result."
            )
            return
        self._finish_trace_request(request, trace=trace)

    def _start_next_trace_request(self) -> None:
        if self._trace_inflight is not None:
            return
        while self._trace_queue:
            key = self._trace_queue.popleft()
            request = self._trace_pending.get(key)
            if request is None:
                continue
            if request.get("token") != self._trace_generation:
                continue
            self._trace_inflight = request
            self.trace_controller.request_payload(request["payload"])
            return

    def _on_trace_finished(self, seq, result) -> None:
        request = self._trace_inflight
        self._trace_inflight = None
        if request is not None and (
            request.get("token") == self._trace_generation
        ):
            item = _single_result(result)
            if _is_error_item(item):
                self._finish_trace_request(
                    request, error=_error_text(item)
                )
            else:
                trace = _unwrap_trace_item(item)
                if _looks_like_trace(trace):
                    self._finish_trace_request(request, trace=trace)
                else:
                    self._finish_trace_request(
                        request, error="Invalid trace result."
                    )
        self._start_next_trace_request()

    def _on_trace_failed(self, seq, message) -> None:
        request = self._trace_inflight
        self._trace_inflight = None
        if request is not None and (
            request.get("token") == self._trace_generation
        ):
            self._finish_trace_request(request, error=str(message))
        self._start_next_trace_request()

    def _on_trace_cancelled(self, seq) -> None:
        request = self._trace_inflight
        self._trace_inflight = None
        if request is not None and (
            request.get("token") == self._trace_generation
        ):
            self._finish_trace_request(request, error="Cancelled.")
        self._start_next_trace_request()

    def _finish_trace_request(
        self, request: dict, *, trace=None, error: str | None = None
    ) -> None:
        key = request.get("key")
        if self._trace_pending.get(key) is request:
            del self._trace_pending[key]
        if self._trace_inflight is request:
            self._trace_inflight = None
        if request.get("token") != self._trace_generation:
            return
        row_index = int(request.get("row_index", -1))
        if not (0 <= row_index < len(self.rows)):
            return
        row = self.rows[row_index]
        k = int(request.get("k", 0))
        if error is not None:
            row.set_iteration_error(k, error)
            self._set_status(f"Iteration {k} failed: {error}")
            return
        if trace is None:
            row.set_iteration_error(k, "Invalid trace result.")
            self._set_status(f"Iteration {k} failed: invalid trace result.")
            return
        self.iteration_cache[key] = trace
        row.set_iteration_trace(k, trace)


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
