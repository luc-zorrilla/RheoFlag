"""Simulation layer: forward simulations for ground-truth generation.

This module decouples forward simulation from inference. It runs the viscoelastic
filament model over a grid of (internal_params x external_params) combinations and
produces a cached :class:`GroundTruthDataset` that can be saved to disk and reused
across multiple inference runs without re-simulating.

Simulation is extracted into its own layer so figure scripts can generate data
once and run many inference configurations against the same ground truths.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import dill as pickle
import numpy as np

from models.core import Model, ModelList


def _resolve_adapter(model_adapter=None):
    if model_adapter is not None:
        return model_adapter, None
    from model_plugins import get_model_adapter

    return get_model_adapter(), get_model_adapter


def _initial_state(N: int, initial_kind: str = "Straight", adapter=None):
    """Build an initial state using the active model adapter."""
    if adapter is None:
        adapter, _ = _resolve_adapter()
    return adapter.initial_state(int(N), initial_kind)


def _emit_progress(callback, message: str) -> None:
    if callback is None:
        return
    try:
        callback(str(message))
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Ground-truth parameter helpers
# ---------------------------------------------------------------------------
def make_ground_truth_int_params(
    Sp4: float = 1e0,
    N: int = 10,
    k0: float = 1e13,
    bool_EI: bool = True,
    Beta: float = 0.0,
    tau_b: float = 0.0,
    tau_s: float = 0.0,
    gamma: float = 2.0,
    n_L: List[int] = None,
    m_L: int = 0,
    X_0: np.ndarray = None,
) -> Dict[str, Any]:
    """Legacy filament helper; delegates to the active model adapter."""
    adapter, _ = _resolve_adapter()
    values = {
        "Sp4": Sp4, "N": N, "k0": k0, "bool_EI": bool_EI,
        "Beta": Beta, "tau_b": tau_b, "tau_s": tau_s, "gamma": gamma,
        "n_L": [0, 0] if n_L is None else n_L, "m_L": m_L,
    }
    if X_0 is not None:
        values["X_0"] = np.asarray(X_0, dtype=float)
    return adapter.build_int_params(values, initial_kind="Straight")


def make_ground_truth_ext_params(
    Lambdas=None,
    Zetas=None,
    A: float = 1e-6,
    w0: float = 0.0,
    psi: float = np.pi / 2,
) -> Dict[str, Any]:
    """Legacy helper; delegates to the active model adapter."""
    adapter, _ = _resolve_adapter()
    return adapter.build_ext_params({
        "Lambdas": Lambdas, "Zetas": Zetas, "A": A, "w0": w0, "psi": psi,
    })


def make_ground_truth_sim_params(
    T_span: Tuple[float, float] = (1e6, 2e6),
    T_eval: np.ndarray = None,
    method: str = "hybr",
    T_sim_max: float = 300.0,
) -> Dict[str, Any]:
    """Legacy helper; delegates to the active model adapter."""
    adapter, _ = _resolve_adapter()
    values = {
        "T_span": T_span, "method": method, "T_sim_max": T_sim_max,
    }
    if T_eval is not None:
        values["T_eval"] = T_eval
    return adapter.build_sim_params(values)


def make_sim_params_for_w0(w0: float, T_sim_max: float = 300.0) -> Dict[str, Any]:
    """Legacy helper; delegates to the active model adapter."""
    adapter, _ = _resolve_adapter()
    return adapter.sim_params_for_w0(float(w0), t_sim_max=T_sim_max)


# ---------------------------------------------------------------------------
# Batch condition resolution (external + simulation parameters)
# ---------------------------------------------------------------------------
def _normalize_batch_mode(value, default: str = "product") -> str:
    try:
        from inference.inverse_gui.schema import normalize_batch_mode

        return normalize_batch_mode(value, default=default)
    except Exception:
        text = str(value or "").strip().lower().replace("-", "_")
        if text in ("rows", "row", "explicit", "explicit_rows", "linear"):
            return "rows"
        return default


def _normalize_combine_mode(value, default: str = "one_to_one") -> str:
    try:
        from inference.inverse_gui.schema import normalize_combine_mode

        return normalize_combine_mode(value, default=default)
    except Exception:
        text = str(value or "").strip().lower().replace("-", "_")
        if text in ("cross_product", "cross", "product", "cartesian"):
            return "cross_product"
        return default


def _value_list(values, name: str) -> List[float]:
    if isinstance(values, np.ndarray):
        values = values.tolist()
    if not isinstance(values, (list, tuple)) or not values:
        raise ValueError(f"{name}: enter at least one numeric value.")
    out: List[float] = []
    for raw in values:
        try:
            value = float(raw)
        except (TypeError, ValueError):
            raise ValueError(f"{name}: {raw!r} is not a number.") from None
        if not np.isfinite(value):
            raise ValueError(f"{name}: values must be finite.")
        out.append(value)
    return out


def _expand_batch_items(
    *,
    mode: str,
    parameter_ranges: Optional[Dict[str, Any]],
    explicit_rows: Optional[List[Dict[str, Any]]],
    default_values: Dict[str, Any],
    label: str,
) -> List[Dict[str, Any]]:
    """Expand a product/rows batch description into full parameter dicts."""
    from itertools import product

    if mode == "rows":
        raw_rows = list(explicit_rows or [])
        if not raw_rows:
            raise ValueError(f"{label}: enter at least one explicit row.")
        out: List[Dict[str, Any]] = []
        for idx, row in enumerate(raw_rows):
            if not isinstance(row, dict):
                raise ValueError(f"{label}: row {idx + 1} must be a dict.")
            merged = dict(default_values)
            merged.update(row)
            out.append(merged)
        return out

    ranges = dict(parameter_ranges or {})
    if not ranges:
        return [dict(default_values)]
    names = list(ranges.keys())
    value_lists = [
        _value_list(ranges[name], f"{label}.{name}") for name in names
    ]
    out = []
    for combo in product(*value_lists):
        merged = dict(default_values)
        merged.update(dict(zip(names, combo)))
        out.append(merged)
    return out


def _validated_ext_spec(raw: Dict[str, Any], adapter) -> Dict[str, Any]:
    """Validate one external condition and build the final parameter dict."""
    merged = dict(raw)
    for key in ("A", "w0", "psi"):
        if key in merged and merged[key] is not None:
            try:
                value = float(merged[key])
            except (TypeError, ValueError):
                raise ValueError(
                    f"External batch: {key} must be a number."
                ) from None
            if not np.isfinite(value):
                raise ValueError(f"External batch: {key} must be finite.")
            merged[key] = value
    try:
        built = adapter.build_ext_params(merged)
    except Exception:
        built = dict(merged)
    built = dict(built)
    for key in ("A", "w0", "psi"):
        if key in built and built[key] is not None:
            try:
                value = float(built[key])
            except (TypeError, ValueError):
                raise ValueError(
                    f"External batch: {key} must be a number."
                ) from None
            if not np.isfinite(value):
                raise ValueError(f"External batch: {key} must be finite.")
            built[key] = value
    w0 = float(built.get("w0", merged.get("w0", 0.0)))
    if w0 < 0.0:
        raise ValueError("External batch: w0 must be non-negative.")
    a_val = float(built.get("A", merged.get("A", 1e-3)))
    if a_val < 0.0:
        raise ValueError("External batch: A must be non-negative.")
    return built


def _validated_sim_spec(
    spec: Dict[str, Any], t_sim_max: float = 300.0
) -> Dict[str, Any]:
    """Validate one simulation batch row, including static conditions."""
    t_min_raw = spec.get("T_min", 0.0)
    t_max_raw = spec.get("T_max", 10.0)
    n_raw = spec.get("N_T", 200)
    wall_raw = spec.get("T_sim_max", t_sim_max)
    try:
        t_min = float(t_min_raw)
        t_max = float(t_max_raw)
        wall = float(wall_raw)
        n_float = float(n_raw)
    except (TypeError, ValueError):
        raise ValueError(
            "Simulation batch: T_min, T_max, N_T and T_sim_max "
            "must be numbers."
        ) from None
    if not (np.isfinite(t_min) and np.isfinite(t_max)):
        raise ValueError("Simulation batch: T_min and T_max must be finite.")
    if t_max <= t_min:
        raise ValueError(
            "Simulation batch: T_max must be greater than T_min."
        )
    if not np.isfinite(n_float) or abs(n_float - round(n_float)) > 1e-9:
        raise ValueError("Simulation batch: N_T must be an integer.")
    n_t = int(round(n_float))
    if n_t < 2:
        raise ValueError("Simulation batch: N_T must be at least 2.")
    if not np.isfinite(wall) or wall <= 0.0:
        raise ValueError(
            "Simulation batch: T_sim_max must be a positive finite number."
        )
    return {
        "T_min": t_min,
        "T_max": t_max,
        "N_T": n_t,
        "T_sim_max": wall,
    }


def _effective_batch_modes(
    ext_batch_mode,
    ext_param_ranges,
    ext_param_rows,
    sim_batch_mode,
    sim_param_ranges,
    sim_param_rows,
    combine_mode,
):
    new_batch = any(
        value is not None
        for value in (
            ext_batch_mode,
            ext_param_rows,
            sim_batch_mode,
            sim_param_ranges,
            sim_param_rows,
            combine_mode,
        )
    )
    ext_mode = _normalize_batch_mode(ext_batch_mode, default="product")
    if ext_batch_mode is None and ext_param_rows and not ext_param_ranges:
        ext_mode = "rows"
    sim_mode = _normalize_batch_mode(sim_batch_mode, default="product")
    if sim_batch_mode is None and sim_param_rows and not sim_param_ranges:
        sim_mode = "rows"
    combine = _normalize_combine_mode(combine_mode, default="one_to_one")
    return new_batch, ext_mode, sim_mode, combine


def resolve_simulation_conditions(
    adapter,
    *,
    ext_batch_mode: Optional[str] = None,
    ext_param_ranges: Optional[Dict[str, Any]] = None,
    ext_param_rows: Optional[List[Dict[str, Any]]] = None,
    base_ext_params: Optional[Dict[str, Any]] = None,
    sim_batch_mode: Optional[str] = None,
    sim_param_ranges: Optional[Dict[str, Any]] = None,
    sim_param_rows: Optional[List[Dict[str, Any]]] = None,
    sim_time_params: Optional[Dict[str, Any]] = None,
    combine_mode: Optional[str] = None,
    t_sim_max: float = 300.0,
    force_dynamic: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Resolve batch specs into aligned external and simulation lists.

    External and simulation batches each support a Cartesian product of
    per-parameter value lists or explicit full rows. The two batches are then
    combined either one-to-one (equal counts required) or as a cross product.
    Each resolved condition selects its solver from its own ``w0``:
    ``w0 == 0`` is static (hybr), ``w0 > 0`` is dynamic (BDF) using the paired
    simulation batch time grid directly. Cross-product order is external-major.

    Legacy callers without the new batch arguments derive simulation settings
    per external condition via :meth:`adapter.sim_params_for_w0`.
    """
    base_ext = dict(base_ext_params or {})
    (
        new_batch,
        ext_mode,
        sim_mode,
        combine,
    ) = _effective_batch_modes(
        ext_batch_mode,
        ext_param_ranges,
        ext_param_rows,
        sim_batch_mode,
        sim_param_ranges,
        sim_param_rows,
        combine_mode,
    )

    # Build external conditions.
    if ext_mode == "rows" and new_batch:
        ext_dicts = _expand_batch_items(
            mode="rows",
            parameter_ranges=None,
            explicit_rows=ext_param_rows,
            default_values=base_ext,
            label="External batch",
        )
    else:
        ranges = ext_param_ranges
        if not ranges and not new_batch:
            ranges = dict(adapter.default_ext_ranges())
        ext_dicts = _expand_batch_items(
            mode="product",
            parameter_ranges=ranges,
            explicit_rows=None,
            default_values=base_ext,
            label="External batch",
        )
    ext_params_list = [
        _validated_ext_spec(spec, adapter) for spec in ext_dicts
    ]

    # Legacy path: no new batch metadata supplied; derive sim params per w0.
    if not new_batch:
        sim_params_list = [
            adapter.sim_params_for_w0(
                float(ext.get("w0", 0.0)), t_sim_max=float(t_sim_max)
            )
            for ext in ext_params_list
        ]
        return ext_params_list, sim_params_list

    sim_defaults = {
        "T_min": 0.0,
        "T_max": 10.0,
        "N_T": 200,
        "T_sim_max": float(t_sim_max),
    }
    if isinstance(sim_time_params, dict):
        for key in ("T_min", "T_max", "N_T", "T_sim_max"):
            if key in sim_time_params:
                sim_defaults[key] = sim_time_params[key]
    if sim_mode == "rows":
        sim_dicts = _expand_batch_items(
            mode="rows",
            parameter_ranges=None,
            explicit_rows=sim_param_rows,
            default_values=sim_defaults,
            label="Simulation batch",
        )
    else:
        sim_dicts = _expand_batch_items(
            mode="product",
            parameter_ranges=sim_param_ranges,
            explicit_rows=None,
            default_values=sim_defaults,
            label="Simulation batch",
        )
    sim_specs = [
        _validated_sim_spec(spec, t_sim_max) for spec in sim_dicts
    ]

    resolved_ext: List[Dict[str, Any]] = []
    resolved_sim: List[Dict[str, Any]] = []

    def _pair(ext: Dict[str, Any], sim_spec: Dict[str, Any]) -> None:
        w0 = float(ext.get("w0", 0.0))
        try:
            sim = adapter.sim_params_for_condition(
                w0, sim_spec, t_sim_max=float(t_sim_max)
            )
        except AttributeError:
            # Adapters without the batch helper still produce a valid
            # w0-dependent configuration.
            sim = adapter.sim_params_for_w0(
                w0,
                t_sim_max=float(sim_spec.get("T_sim_max", t_sim_max)),
            )
        resolved_ext.append(ext)
        resolved_sim.append(sim)

    if combine == "one_to_one":
        if len(ext_params_list) != len(sim_specs):
            raise ValueError(
                "One-to-one combination requires equal external and "
                f"simulation batch sizes (got {len(ext_params_list)} external "
                f"and {len(sim_specs)} simulation)."
            )
        for ext, sim_spec in zip(ext_params_list, sim_specs):
            _pair(ext, sim_spec)
    else:
        for ext in ext_params_list:
            for sim_spec in sim_specs:
                _pair(ext, sim_spec)
    return resolved_ext, resolved_sim


# ---------------------------------------------------------------------------
# Model reduction (embedding)
# ---------------------------------------------------------------------------
def model_params_only_flow(
    ground_truth_int_params: Dict[str, Any],
    param_keys_to_infer: List[str],
    *,
    model_adapter=None,
    model_class=None,
) -> type:
    """Create a composed model that only varies ``param_keys_to_infer``."""
    adapter, _ = _resolve_adapter(model_adapter)
    return adapter.compose_model(
        ground_truth_int_params, list(param_keys_to_infer),
        model_class=model_class,
    )


# ---------------------------------------------------------------------------
# Ground-truth dataset
# ---------------------------------------------------------------------------
@dataclass
class GroundTruthEntry:
    """A single simulated ground truth for one (int_idx, ext_idx) pair."""

    int_idx: int
    ext_idx: int
    int_params: Dict[str, Any]
    ext_params: Dict[str, Any]
    sim_params: Dict[str, Any]
    ground_truth: np.ndarray  # sim_result["value"]


@dataclass
class GroundTruthDataset:
    """Cached forward-simulation results over an (int x ext) grid.

    Attributes:
        entries: List of :class:`GroundTruthEntry`, one per (int_idx, ext_idx).
        int_param_ranges: Input internal parameter ranges.
        ext_param_ranges: Input external parameter ranges.
        int_params_metadata: Metadata dict per int_idx (e.g. {'Sp4': 1.0}).
        ext_params_list: Resolved external condition dicts.
        sim_params_list: Resolved simulation parameter dicts aligned with
            ``ext_params_list``.
        param_keys_to_infer: Parameters tracked for inference.
        ext_batch_mode / sim_batch_mode: ``"product"`` or ``"rows"`` batch
            authoring modes used to create the dataset.
        ext_param_rows / sim_param_rows: Explicit batch rows when rows mode
            was used.
        sim_param_ranges: Per-parameter simulation value lists when product
            mode was used.
        combine_mode: ``"one_to_one"`` or ``"cross_product"``.
    """

    entries: List[GroundTruthEntry] = field(default_factory=list)
    int_param_ranges: Dict[str, List] = field(default_factory=dict)
    ext_param_ranges: Dict[str, List] = field(default_factory=dict)
    int_params_metadata: List[Dict[str, Any]] = field(default_factory=list)
    ext_params_list: List[Dict[str, Any]] = field(default_factory=list)
    sim_params_list: List[Dict[str, Any]] = field(default_factory=list)
    param_keys_to_infer: List[str] = field(default_factory=list)
    ext_batch_mode: str = "product"
    ext_param_rows: List[Dict[str, Any]] = field(default_factory=list)
    sim_batch_mode: str = "product"
    sim_param_ranges: Dict[str, List] = field(default_factory=dict)
    sim_param_rows: List[Dict[str, Any]] = field(default_factory=list)
    combine_mode: str = "one_to_one"

    # ------------------------------------------------------------------ indexing
    def get(self, int_idx: int, ext_idx: int) -> Optional[GroundTruthEntry]:
        for entry in self.entries:
            if entry.int_idx == int_idx and entry.ext_idx == ext_idx:
                return entry
        return None

    def by_int(self, int_idx: int) -> List[GroundTruthEntry]:
        return [e for e in self.entries if e.int_idx == int_idx]

    def by_ext(self, ext_idx: int) -> List[GroundTruthEntry]:
        return [e for e in self.entries if e.ext_idx == ext_idx]

    @property
    def n_int(self) -> int:
        return len({e.int_idx for e in self.entries})

    @property
    def n_ext(self) -> int:
        return len({e.ext_idx for e in self.entries})

    # ------------------------------------------------------------------ serialisation
    def save(self, path: str | Path) -> None:
        """Save dataset to disk (dill pickle)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str | Path) -> "GroundTruthDataset":
        """Load dataset from disk."""
        with open(path, "rb") as f:
            return pickle.load(f)


# ---------------------------------------------------------------------------
# Simulation grid
# ---------------------------------------------------------------------------
def simulate_grid(
    model_class: type = None,
    int_param_ranges: Dict[str, List] = None,
    ext_param_ranges: Dict[str, List] = None,
    param_keys_to_infer: List[str] = None,
    sim_param_ranges: Dict[str, List] = None,
    n_jobs: int = 1,
    checkpoint_str: Optional[str] = None,
    base_int_params: Optional[Dict[str, Any]] = None,
    base_ext_params: Optional[Dict[str, Any]] = None,
    initial_kind: str = "Straight",
    force_dynamic: bool = False,
    sim_time_params: Optional[Dict[str, Any]] = None,
    t_sim_max: float = 300.0,
    progress_callback: Optional[Callable[[str], None]] = None,
    model_adapter: Any = None,
    *,
    ext_batch_mode: Optional[str] = None,
    ext_param_rows: Optional[List[Dict[str, Any]]] = None,
    sim_batch_mode: Optional[str] = None,
    sim_param_rows: Optional[List[Dict[str, Any]]] = None,
    combine_mode: Optional[str] = None,
) -> GroundTruthDataset:
    """Run forward simulations for internal × resolved batch conditions.

    External and simulation batches can each be authored as per-parameter
    Cartesian products or explicit full rows, and combined one-to-one or as a
    cross product. Each resolved condition is static when its ``w0 == 0`` and
    dynamic when ``w0 > 0``; dynamic conditions use the paired simulation
    batch grid (``T_min``/``T_max``/``N_T``) with BDF, while static conditions
    use ``hybr``.

    Legacy callers that omit all new batch arguments retain per-``w0``
    simulation resolution via :meth:`adapter.sim_params_for_w0`.
    """
    from itertools import product

    adapter, _ = _resolve_adapter(model_adapter)

    if int_param_ranges is None:
        int_param_ranges = dict(adapter.default_int_ranges())
    if param_keys_to_infer is None:
        param_keys_to_infer = list(int_param_ranges.keys())

    (
        new_batch,
        ext_mode_meta,
        sim_mode_meta,
        combine_meta,
    ) = _effective_batch_modes(
        ext_batch_mode,
        ext_param_ranges,
        ext_param_rows,
        sim_batch_mode,
        sim_param_ranges,
        sim_param_rows,
        combine_mode,
    )

    base_int = dict(base_int_params or {})
    base_ext = dict(base_ext_params or {})

    # --- Build internal parameter grid ---
    int_param_names = list(int_param_ranges.keys())
    int_param_values = [int_param_ranges[name] for name in int_param_names]
    int_params_raw = [
        dict(zip(int_param_names, combo))
        for combo in product(*int_param_values)
    ]
    int_params_list = []
    for combo in int_params_raw:
        merged = dict(base_int)
        merged.update(combo)
        int_params_list.append(
            adapter.build_int_params(merged, initial_kind=initial_kind)
        )
    int_params_metadata = [
        adapter.int_params_metadata(ip) for ip in int_params_list
    ]

    # --- Resolve external and simulation condition batches ---
    ext_params_list, sim_params_list = resolve_simulation_conditions(
        adapter,
        ext_batch_mode=ext_batch_mode,
        ext_param_ranges=ext_param_ranges,
        ext_param_rows=ext_param_rows,
        base_ext_params=base_ext,
        sim_batch_mode=sim_batch_mode,
        sim_param_ranges=sim_param_ranges,
        sim_param_rows=sim_param_rows,
        sim_time_params=sim_time_params,
        combine_mode=combine_mode,
        t_sim_max=float(t_sim_max),
        force_dynamic=force_dynamic,
    )

    if new_batch:
        ext_rows_meta = list(ext_param_rows or [])
        sim_rows_meta = list(sim_param_rows or [])
        sim_ranges_meta = dict(sim_param_ranges or {})
        ext_ranges_meta = dict(ext_param_ranges or {})
    else:
        ext_rows_meta = []
        sim_rows_meta = []
        sim_ranges_meta = {}
        ext_ranges_meta = dict(ext_param_ranges or {})

    _emit_progress(
        progress_callback,
        f"Forward simulations: {len(int_params_list)} internal × "
        f"{len(ext_params_list)} condition(s)",
    )

    # --- Reduced model class per int_params combination ---
    reduced_model_list = [
        adapter.compose_model(
            ip, param_keys_to_infer, model_class=model_class
        )
        for ip in int_params_list
    ]

    # --- Run simulations ---
    # Use the existing parallel simulation machinery from workflow if available,
    # otherwise fall back to a simple sequential implementation.
    try:
        from inference.workflow import parallel_simulate_nested
        from inference.workflow import CheckpointManager

        ckpt_dir = Path(checkpoint_str or "./test_checkpoints_simulations_only")
        ckpt_mgr = CheckpointManager(ckpt_dir)
        model_lists = parallel_simulate_nested(
            int_params_list=int_params_list,
            ext_params_list=ext_params_list,
            sim_params_list=sim_params_list,
            model_class_list=reduced_model_list,
            checkpoint_mgr=ckpt_mgr,
            n_jobs=n_jobs,
        )
    except Exception:
        # Simple sequential fallback
        model_lists = {}
        for int_idx, (int_params, model_cls) in enumerate(
            zip(int_params_list, reduced_model_list)
        ):
            model_list = ModelList.from_params(
                model_class=model_cls,
                int_params_batch=[int_params] * len(ext_params_list),
                ext_params_batch=ext_params_list,
                sim_params_batch=sim_params_list,
            )
            model_list.simulate(n_jobs=n_jobs, parallel=(n_jobs != 1))
            model_lists[int_idx] = model_list
            _emit_progress(
                progress_callback,
                f"Simulated internal grid {int_idx + 1}/{len(int_params_list)}",
            )

    # --- Flatten into GroundTruthEntry list ---
    entries: List[GroundTruthEntry] = []
    for int_idx in range(len(int_params_list)):
        model_list = (
            model_lists[int_idx]
            if isinstance(model_lists, dict)
            else model_lists[int_idx]
        )
        models = model_list.models
        for ext_idx, model in enumerate(models):
            sim_output = model.sim_output
            gt = sim_output["value"] if sim_output is not None else None
            entries.append(
                GroundTruthEntry(
                    int_idx=int_idx,
                    ext_idx=ext_idx,
                    int_params=int_params_list[int_idx],
                    ext_params=ext_params_list[ext_idx],
                    sim_params=sim_params_list[ext_idx],
                    ground_truth=np.asarray(gt, dtype=float),
                )
            )

    return GroundTruthDataset(
        entries=entries,
        int_param_ranges=int_param_ranges,
        ext_param_ranges=ext_ranges_meta,
        int_params_metadata=int_params_metadata,
        ext_params_list=ext_params_list,
        sim_params_list=sim_params_list,
        param_keys_to_infer=list(param_keys_to_infer),
        ext_batch_mode=ext_mode_meta,
        ext_param_rows=ext_rows_meta,
        sim_batch_mode=sim_mode_meta,
        sim_param_ranges=sim_ranges_meta,
        sim_param_rows=sim_rows_meta,
        combine_mode=combine_meta,
    )
