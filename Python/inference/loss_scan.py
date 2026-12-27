"""Ground-truth loss-function scan helpers.

The helpers here are Qt-free so both the inverse GUI and backend subprocesses
can share the same validation and points/step dependency rules.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np


EXCLUDED_SCAN_PARAMETERS = frozenset({
    "N",
    "X0",
    "X_0",
    "X0_initial",
    "initial_kind",
})

DEFAULT_SCAN_POINTS = 21
MIN_SCAN_POINTS = 2
MAX_SCAN_POINTS = 100_000


def normalize_scan_spacing(value: Any, default: str = "linear") -> str:
    text = str(value or "").strip().lower()
    if text in ("log", "log10", "logarithmic", "log-space", "logspace"):
        return "log"
    if text in ("linear", "lin", "linearly", "linspace"):
        return "linear"
    return default


def validate_scan_bounds(min_value: Any, max_value: Any) -> Tuple[float, float]:
    try:
        lo = float(min_value)
        hi = float(max_value)
    except (TypeError, ValueError):
        raise ValueError("Loss scan range min and max must be numbers.") from None
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise ValueError("Loss scan range min and max must be finite.")
    if hi <= lo:
        raise ValueError("Loss scan max must be greater than min.")
    return lo, hi


def validate_scan_points(value: Any) -> int:
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError("Number of points must be an integer.") from None
    if not math.isfinite(number) or abs(number - round(number)) > 1e-9:
        raise ValueError("Number of points must be an integer.")
    points = int(round(number))
    if points < MIN_SCAN_POINTS:
        raise ValueError(
            f"Number of points must be at least {MIN_SCAN_POINTS}."
        )
    if points > MAX_SCAN_POINTS:
        raise ValueError(
            f"Number of points must not exceed {MAX_SCAN_POINTS}."
        )
    return points


def validate_scan_step(value: Any, spacing: str = "linear") -> float:
    try:
        step = float(value)
    except (TypeError, ValueError):
        raise ValueError("Step size must be a number.") from None
    if not math.isfinite(step) or step <= 0.0:
        raise ValueError("Step size must be a positive finite number.")
    if normalize_scan_spacing(spacing) == "log" and math.isclose(
        step, 1.0, rel_tol=1e-12, abs_tol=1e-15
    ):
        raise ValueError("Log-spaced step ratio must differ from 1.")
    return step


def step_for_points(
    min_value: Any,
    max_value: Any,
    points: Any,
    spacing: Any = "linear",
) -> float:
    """Return the canonical step for a fixed number of points.

    For linear spacing the step is the additive difference between adjacent
    values.  For log spacing it is the multiplicative ratio between adjacent
    values.
    """
    lo, hi = validate_scan_bounds(min_value, max_value)
    n = validate_scan_points(points)
    mode = normalize_scan_spacing(spacing)
    if mode == "log":
        if lo <= 0.0:
            raise ValueError(
                "Log-spaced loss scan requires a positive range minimum."
            )
        ratio = hi / lo
        if ratio <= 0.0 or not math.isfinite(ratio):
            raise ValueError("Log-spaced loss scan range is invalid.")
        return float(ratio ** (1.0 / (n - 1)))
    return float((hi - lo) / (n - 1))


def points_for_step(
    min_value: Any,
    max_value: Any,
    step: Any,
    spacing: Any = "linear",
) -> int:
    """Return the number of points implied by a step size."""
    lo, hi = validate_scan_bounds(min_value, max_value)
    mode = normalize_scan_spacing(spacing)
    step_value = validate_scan_step(step, mode)
    if mode == "log":
        if lo <= 0.0:
            raise ValueError(
                "Log-spaced loss scan requires a positive range minimum."
            )
        ratio = hi / lo
        if ratio <= 0.0 or not math.isfinite(ratio):
            raise ValueError("Log-spaced loss scan range is invalid.")
        raw = math.log(ratio) / math.log(step_value)
    else:
        raw = (hi - lo) / step_value
    if not math.isfinite(raw):
        raise ValueError("Step size does not produce a finite grid.")
    points = int(round(raw)) + 1
    if points < MIN_SCAN_POINTS:
        points = MIN_SCAN_POINTS
    if points > MAX_SCAN_POINTS:
        raise ValueError(
            f"Step size implies more than {MAX_SCAN_POINTS} points."
        )
    return points


def grid_from_points(
    min_value: Any,
    max_value: Any,
    points: Any,
    spacing: Any = "linear",
) -> np.ndarray:
    """Build a validated scan grid with exact endpoints."""
    lo, hi = validate_scan_bounds(min_value, max_value)
    n = validate_scan_points(points)
    mode = normalize_scan_spacing(spacing)
    if mode == "log":
        if lo <= 0.0:
            raise ValueError(
                "Log-spaced loss scan requires a positive range minimum."
            )
        values = np.geomspace(lo, hi, n)
    else:
        values = np.linspace(lo, hi, n)
    values = np.asarray(values, dtype=float)
    # Preserve exact user-provided endpoints despite floating rounding.
    if values.size >= 2:
        values[0] = lo
        values[-1] = hi
    return values


def _resolve_true_value(
    base_int_params: Dict[str, Any],
    true_params: Dict[str, Any],
    param: str,
) -> float:
    for mapping in (true_params, base_int_params):
        if param in mapping and mapping[param] is not None:
            try:
                value = float(mapping[param])
            except (TypeError, ValueError):
                continue
            if math.isfinite(value):
                return value
    raise ValueError(f"Ground-truth value for parameter {param!r} is unavailable.")


def compute_loss_scan(
    config: Dict[str, Any],
    *,
    model_adapter: Any = None,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Simulate the ground truth once and evaluate loss across a parameter grid.

    Every grid point changes one internal parameter while all other internal
    parameters stay fixed at their ground-truth values, matching the inverse
    engine's energy-normalized MSE objective.
    """
    from forward.simulation import simulate_grid
    from inference.workflow import _default_loss_fn

    config = dict(config or {})
    if model_adapter is None:
        from model_plugins import get_model_adapter

        model_adapter = get_model_adapter()

    param = str(config.get("loss_scan_param") or "").strip()
    if not param:
        raise ValueError("A loss-scan parameter is required.")
    if param in EXCLUDED_SCAN_PARAMETERS:
        raise ValueError(f"Parameter {param!r} cannot be loss-scanned.")

    lo, hi = validate_scan_bounds(
        config.get("loss_scan_min"), config.get("loss_scan_max")
    )
    spacing = normalize_scan_spacing(config.get("loss_scan_spacing"))
    points = config.get("loss_scan_points")
    if points is None:
        if config.get("loss_scan_step") is not None:
            points = points_for_step(
                lo, hi, config.get("loss_scan_step"), spacing
            )
        else:
            points = DEFAULT_SCAN_POINTS
    points = validate_scan_points(points)
    values = grid_from_points(lo, hi, points, spacing)

    true_params = dict(config.get("true_params") or {})
    base_int = dict(config.get("base_int_params") or {})
    for key, value in true_params.items():
        if key in ("initial_kind",):
            continue
        if isinstance(value, (int, float, np.number)) and not isinstance(
            value, bool
        ):
            base_int[key] = value
    if param not in base_int:
        raise ValueError(f"Parameter {param!r} is not an internal parameter.")
    true_value = _resolve_true_value(base_int, true_params, param)

    center_raw = config.get("loss_scan_center")
    try:
        center = (
            float(center_raw)
            if center_raw is not None and str(center_raw).strip() != ""
            else true_value
        )
    except (TypeError, ValueError):
        center = true_value
    if not math.isfinite(center):
        center = true_value

    base_ext = dict(config.get("base_ext_params") or {})
    initial_kind = (
        str(config.get("initial_kind") or true_params.get("initial_kind") or "Straight")
    )
    sim_time = dict(config.get("sim_time_params") or {})
    t_sim_max = float(config.get("t_sim_max", 20.0))
    if "T_sim_max" not in sim_time:
        sim_time["T_sim_max"] = t_sim_max

    def emit(text: str) -> None:
        if progress_callback is not None:
            try:
                progress_callback(str(text))
            except Exception:
                pass

    emit(
        f"Simulating ground truth for {len(values)}-point loss scan "
        f"over {param}..."
    )
    dataset = simulate_grid(
        model_class=None,
        int_param_ranges={},
        ext_param_ranges=config.get("ext_param_ranges", None),
        param_keys_to_infer=[param],
        checkpoint_str=config.get(
            "checkpoint_str", "./checkpoints_inverse"
        ),
        base_int_params=base_int,
        base_ext_params=base_ext,
        initial_kind=initial_kind,
        force_dynamic=bool(config.get("dynamic", False)),
        sim_time_params=sim_time,
        t_sim_max=t_sim_max,
        model_adapter=model_adapter,
        ext_batch_mode=config.get("ext_batch_mode", None),
        ext_param_rows=config.get("ext_param_rows", None),
        sim_batch_mode=config.get("sim_batch_mode", None),
        sim_param_ranges=config.get("sim_param_ranges", None),
        sim_param_rows=config.get("sim_param_rows", None),
        combine_mode=config.get("combine_mode", None),
    )
    entries = list(getattr(dataset, "entries", []) or [])
    if not entries:
        raise ValueError("Loss scan simulation produced no ground-truth conditions.")

    model_class = model_adapter.model_class()
    losses: List[float] = []
    total = len(values)
    for idx, raw_value in enumerate(values, start=1):
        value = float(raw_value)
        total_loss = 0.0
        finite = True
        for entry in entries:
            full_params = dict(entry.int_params)
            full_params[param] = value
            instance = model_class(
                full_params,
                dict(entry.ext_params),
                dict(entry.sim_params),
            )
            predicted = instance.simulate_single()["value"]
            point_loss = float(
                _default_loss_fn(predicted, entry.ground_truth)
            )
            if not math.isfinite(point_loss):
                finite = False
                break
            total_loss += point_loss
        losses.append(total_loss if finite else math.nan)
        emit(
            f"Loss scan {idx}/{total}: {param}={value:.10g}, "
            + (
                f"loss={total_loss:.10g}"
                if finite else "loss=nan"
            )
        )

    return {
        "param": param,
        "values": [float(v) for v in values],
        "losses": [float(v) for v in losses],
        "center": float(center),
        "true_value": float(true_value),
        "min": float(lo),
        "max": float(hi),
        "points": int(points),
        "step": float(step_for_points(lo, hi, points, spacing)),
        "spacing": spacing,
        "n_conditions": len(entries),
    }


__all__ = [
    "DEFAULT_SCAN_POINTS",
    "EXCLUDED_SCAN_PARAMETERS",
    "MAX_SCAN_POINTS",
    "MIN_SCAN_POINTS",
    "compute_loss_scan",
    "grid_from_points",
    "normalize_scan_spacing",
    "points_for_step",
    "step_for_points",
    "validate_scan_bounds",
    "validate_scan_points",
    "validate_scan_step",
]
