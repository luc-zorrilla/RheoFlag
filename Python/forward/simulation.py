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

from models.filament import (
    ProximalBend,
    StraightLine,
    ViscoElasticFilament_FlowParams_ScalarBending,
)
from models.core import Model, ModelList


def _initial_state(N: int, initial_kind: str = "Straight"):
    """Build an initial filament state from the GUI-friendly kind name."""
    kind = (initial_kind or "Straight").strip().lower()
    if kind in ("straight", "straight line", "straightline"):
        return StraightLine(N)
    if kind in ("proximal bend", "proximal", "proximalbend"):
        return ProximalBend(N)
    raise ValueError(
        f"Unsupported initial condition {initial_kind!r}; "
        "use 'Straight' or 'Proximal bend'."
    )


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
    """Build a full internal-parameter dict used as ground truth."""
    if n_L is None:
        n_L = [0, 0]
    if X_0 is None:
        X_0 = StraightLine(N)
    else:
        assert X_0.shape[0] == N + 2, f"{X_0.shape[0]} is not of shape {N + 2}"

    return {
        "Sp4": Sp4,
        "N": N,
        "k0": k0,
        "bool_EI": bool_EI,
        "Beta": Beta,
        "tau_b": tau_b,
        "tau_s": tau_s,
        "gamma": gamma,
        "n_L": n_L,
        "m_L": m_L,
        "X_0": X_0,
    }


def make_ground_truth_ext_params(
    Lambdas=None,
    Zetas=None,
    A: float = 1e-6,
    w0: float = 0.0,
    psi: float = np.pi / 2,
) -> Dict[str, Any]:
    """Build an external-parameter dict."""
    return {
        "Lambdas": Lambdas,
        "Zetas": Zetas,
        "A": A,
        "w0": w0,
        "psi": psi,
    }


def make_ground_truth_sim_params(
    T_span: Tuple[float, float] = (1e6, 2e6),
    T_eval: np.ndarray = None,
    method: str = "hybr",
    T_sim_max: float = 300.0,
) -> Dict[str, Any]:
    """Build a simulation-parameter dict."""
    if T_eval is None:
        T_eval = np.linspace(1e6, 2e6, int(1e0))
    return {
        "T_span": T_span,
        "T_eval": T_eval,
        "method": method,
        "T_sim_max": T_sim_max,
    }


def make_sim_params_for_w0(w0: float, T_sim_max: float = 300.0) -> Dict[str, Any]:
    """Create simulation parameters based on the flow frequency ``w0``.

    Static flow (w0 == 0) uses a short hybrid integration; oscillatory flow
    (w0 != 0) integrates over several periods with a BDF solver.
    """
    if w0 == 0.0:
        sim_params_dict = {
            "T_span": (1e6, 2e6),
            "T_eval": np.linspace(1e6, 2e6, int(1e0)),
            "method": "hybr",
            "T_sim_max": float(T_sim_max),
        }
    else:
        T0 = 2.0 * np.pi / w0
        T_start = 10.0 * T0
        T_end = 20.0 * T0
        dT = (1.0 / 10.0) * T0
        N_T = int((T_end - T_start) / dT) + 1
        sim_params_dict = {
            "T_span": (T_start, T_end),
            "T_eval": np.linspace(T_start, T_end, N_T),
            "method": "BDF",
            "T_sim_max": float(T_sim_max),
        }
    return make_ground_truth_sim_params(**sim_params_dict)


# ---------------------------------------------------------------------------
# Model reduction (embedding)
# ---------------------------------------------------------------------------
def model_params_only_flow(
    ground_truth_int_params: Dict[str, Any],
    param_keys_to_infer: List[str],
) -> type:
    """Create a composed model that only varies ``param_keys_to_infer``.

    The embedding function accepts a reduced parameter dict
    ``{key: value, ...}`` and embeds it into the full internal parameters,
    keeping all other parameters fixed at their ground-truth values.
    """
    fixed_params = ground_truth_int_params.copy()

    def embed_params_flow(
        reduced_int_params: Dict[str, float],
        ext_params: Any,
        sim_params: Any,
    ) -> Dict[str, Any]:
        full_params = fixed_params.copy()
        for key in param_keys_to_infer:
            if key in reduced_int_params:
                full_params[key] = reduced_int_params[key]
        return full_params

    ComposedModel = ViscoElasticFilament_FlowParams_ScalarBending.compose(
        compose_int_params=embed_params_flow,
    )
    return ComposedModel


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
        ext_params_list: List of external parameter dicts.
        sim_params_list: List of simulation parameter dicts.
        param_keys_to_infer: Parameters tracked for inference.
    """

    entries: List[GroundTruthEntry] = field(default_factory=list)
    int_param_ranges: Dict[str, List] = field(default_factory=dict)
    ext_param_ranges: Dict[str, List] = field(default_factory=dict)
    int_params_metadata: List[Dict[str, Any]] = field(default_factory=list)
    ext_params_list: List[Dict[str, Any]] = field(default_factory=list)
    sim_params_list: List[Dict[str, Any]] = field(default_factory=list)
    param_keys_to_infer: List[str] = field(default_factory=list)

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
) -> GroundTruthDataset:
    """Run forward simulations over the Cartesian product of internal and external
    parameters, producing a cached :class:`GroundTruthDataset`.

    Args:
        model_class: Model subclass (defaults to
            ``ViscoElasticFilament_FlowParams_ScalarBending``).
        int_param_ranges: Dict mapping param names to lists of values. An empty
            dict produces a single ground truth using ``base_int_params``.
        ext_param_ranges: Dict mapping param names to lists of values.
        param_keys_to_infer: Parameters tracked for inference.
            Defaults to all keys in ``int_param_ranges``.
        sim_param_ranges: Optional simulation parameter ranges.
        n_jobs: Parallel jobs across internal-parameter combinations (-1 = all cores).
        checkpoint_str: Base path for checkpoint directory (default:
            ``./test_checkpoints_simulations_only``).
        base_int_params: Full internal-parameter defaults (e.g. from a GUI
            truth panel); range entries override these values.
        base_ext_params: Full external-parameter defaults; range entries
            override these values.
        initial_kind: Initial filament shape (``"Straight"`` or
            ``"Proximal bend"``).
        force_dynamic: Integrate all conditions dynamically (BDF) over
            ``sim_time_params`` instead of choosing static/dynamic by w0.
        sim_time_params: ``T_min``, ``T_max``, ``N_T`` used when
            ``force_dynamic`` is true.
        t_sim_max: Per-simulation wall-clock limit forwarded to the model.
        progress_callback: Optional ``callback(message: str)``.

    Returns:
        A :class:`GroundTruthDataset` with one entry per (int_idx, ext_idx) pair.
    """
    from itertools import product

    if model_class is None:
        model_class = ViscoElasticFilament_FlowParams_ScalarBending

    if int_param_ranges is None:
        int_param_ranges = {"Sp4": [1.0]}
    if ext_param_ranges is None:
        ext_param_ranges = {"A": [1e-6]}
    if param_keys_to_infer is None:
        param_keys_to_infer = list(int_param_ranges.keys())

    base_int = dict(base_int_params or {})
    base_ext = dict(base_ext_params or {})

    # --- Build internal parameter grid ---
    int_param_names = list(int_param_ranges.keys())
    int_param_values = [int_param_ranges[name] for name in int_param_names]
    int_params_raw = [
        dict(zip(int_param_names, combo)) for combo in product(*int_param_values)
    ]
    _int_keys = (
        "Sp4", "N", "k0", "bool_EI", "Beta", "tau_b", "tau_s", "gamma",
        "n_L", "m_L", "X_0",
    )
    int_params_list = []
    for combo in int_params_raw:
        merged = dict(base_int)
        merged.update(combo)
        N = int(merged.get("N", 10))
        if not merged.get("X_0"):
            merged["X_0"] = _initial_state(N, initial_kind)
        kwargs = {k: v for k, v in merged.items() if k in _int_keys}
        int_params_list.append(make_ground_truth_int_params(**kwargs))
    int_params_metadata = []
    for ip in int_params_list:
        meta = {}
        for key, value in ip.items():
            if key in ("n_L", "X_0") or isinstance(value, (str, bytes, list, dict)):
                continue
            if isinstance(value, (bool, int, float, np.number)):
                meta[key] = value.item() if isinstance(value, np.generic) else value
        int_params_metadata.append(meta)

    # --- Build external parameter grid ---
    ext_param_names = list(ext_param_ranges.keys())
    ext_param_values = [ext_param_ranges[name] for name in ext_param_names]
    ext_params_raw = [
        dict(zip(ext_param_names, combo)) for combo in product(*ext_param_values)
    ]
    _ext_keys = ("Lambdas", "Zetas", "A", "w0", "psi")
    ext_params_list = []
    for combo in ext_params_raw:
        merged = dict(base_ext)
        merged.update(combo)
        kwargs = {k: v for k, v in merged.items() if k in _ext_keys}
        ext_params_list.append(make_ground_truth_ext_params(**kwargs))

    # --- Build simulation parameters ---
    if sim_param_ranges is not None:
        sim_param_names = list(sim_param_ranges.keys())
        sim_param_values = [sim_param_ranges[name] for name in sim_param_names]
        sim_params_raw = [
            dict(zip(sim_param_names, combo)) for combo in product(*sim_param_values)
        ]
        for p in sim_params_raw:
            p.setdefault("T_sim_max", float(t_sim_max))
        sim_params_list = [make_ground_truth_sim_params(**p) for p in sim_params_raw]
    elif force_dynamic:
        tp = sim_time_params or {}
        t_min = float(tp.get("T_min", 0.0))
        t_max = float(tp.get("T_max", 10.0))
        n_t = max(2, int(tp.get("N_T", 200)))
        if t_max <= t_min:
            raise ValueError("T_max must be greater than T_min.")
        wall = float(tp.get("T_sim_max", t_sim_max))
        sim_params_list = [
            {
                "T_span": (t_min, t_max),
                "T_eval": np.linspace(t_min, t_max, n_t),
                "method": "BDF",
                "T_sim_max": wall,
            }
            for _ in ext_params_list
        ]
    else:
        sim_params_list = [
            make_sim_params_for_w0(ep.get("w0", 0.0), T_sim_max=t_sim_max)
            for ep in ext_params_list
        ]

    _emit_progress(
        progress_callback,
        f"Forward simulations: {len(int_params_list)} internal × "
        f"{len(ext_params_list)} external condition(s)",
    )

    # --- Reduced model class per int_params combination ---
    reduced_model_list = [
        model_params_only_flow(ip, param_keys_to_infer)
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
        model_list = model_lists[int_idx] if isinstance(model_lists, dict) else model_lists[int_idx]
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
        ext_param_ranges=ext_param_ranges,
        int_params_metadata=int_params_metadata,
        ext_params_list=ext_params_list,
        sim_params_list=sim_params_list,
        param_keys_to_infer=list(param_keys_to_infer),
    )
