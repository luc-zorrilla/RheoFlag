"""Qt-free configuration schema for inverse-problem GUIs.

Model-specific defaults (true-parameter values, passes and batch grid ranges)
are supplied by the active model plugin's ``default_config()``.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Dict, List, Optional


def normalize_batch_mode(value: Any, default: str = "product") -> str:
    """Normalize UI/config names for per-parameter product vs explicit rows."""
    text = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    if text in ("rows", "row", "explicit", "explicit_rows", "linear"):
        return "rows"
    if text in (
        "product", "cartesian", "cartesian_product", "multiplicative", "auto",
        "custom",
    ):
        return "product"
    return default


def normalize_combine_mode(value: Any, default: str = "one_to_one") -> str:
    """Normalize external/simulation batch pairing mode."""
    text = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    if text in (
        "cross_product", "crossproduct", "cross", "product", "cartesian",
        "cartesian_product",
    ):
        return "cross_product"
    if text in ("one_to_one", "one_to_1", "onetoone", "zip", "paired", "pair"):
        return "one_to_one"
    return default


@dataclass
class InferenceConfig:
    # Ground truth source. The internal true-parameter panel is authoritative;
    # loading a parameter file simply populates that panel.
    ground_truth_mode: str = "synthetic"  # "synthetic" or "file"
    ground_truth_file: str = ""
    # True internal parameters (including initial condition when supported).
    true_params: Dict[str, Any] = field(default_factory=dict)
    initial_kind: str = "Straight"
    # Passes: list of {name, params, data_filter, fixed_params}
    passes: List[Dict[str, Any]] = field(default_factory=list)
    compute_hessian: bool = True

    # Batch external parameters: either per-parameter value lists combined as a
    # Cartesian product, or explicit full parameter rows.
    ext_batch_mode: str = "product"  # "product" | "rows"
    ext_param_ranges: Dict[str, List] = field(default_factory=dict)
    ext_param_rows: List[Dict[str, Any]] = field(default_factory=list)

    # Batch simulation parameters, in the same two modes. Time grids are used
    # directly for dynamic (w0 > 0) conditions; static (w0 == 0) conditions use
    # the static solver.
    sim_batch_mode: str = "product"  # "product" | "rows"
    sim_param_ranges: Dict[str, List] = field(default_factory=dict)
    sim_param_rows: List[Dict[str, Any]] = field(default_factory=list)

    # How external and simulation batches are combined.
    combine_mode: str = "one_to_one"  # "one_to_one" | "cross_product"

    # Ground-truth functional loss scan settings.
    loss_scan_param: str = "Sp4"
    loss_scan_center: Optional[float] = None
    loss_scan_min: Optional[float] = None
    loss_scan_max: Optional[float] = None
    loss_scan_points: int = 21
    loss_scan_step: Optional[float] = None
    loss_scan_spacing: str = "linear"  # "linear" | "log"
    loss_scan_quantity: str = "loss"  # "loss" | "gradient" | "hessian"

    # Single internal-truth batch and legacy workflow metadata.
    int_param_ranges: Dict[str, List] = field(default_factory=dict)
    base_int_params: Dict[str, Any] = field(default_factory=dict)
    base_ext_params: Dict[str, Any] = field(default_factory=dict)
    sim_time_params: Dict[str, Any] = field(default_factory=dict)
    initial_guess: Optional[Dict[str, float]] = None
    optimizer: str = "basinhopping_optimizer"
    optimizer_kwargs: Optional[Dict[str, Any]] = None
    n_jobs_simulation: int = 1
    n_jobs_inference: int = 1
    n_jobs_per_pass: int = -1
    checkpoint_str: str = "./checkpoints_inverse"
    t_sim_max: float = 20.0

    # ------------------------------------------------------------------ serialisation
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "InferenceConfig":
        # Migrate legacy fields and ignore other unknown keys (e.g.
        # "inference_mode" from older configs) so saved configs keep loading.
        data = dict(d or {})
        legacy_ext_grid_mode = data.pop("ext_grid_mode", None)
        data.pop("dynamic", None)

        if "ext_batch_mode" not in data:
            data["ext_batch_mode"] = normalize_batch_mode(
                legacy_ext_grid_mode, default="product"
            )
        else:
            data["ext_batch_mode"] = normalize_batch_mode(
                data.get("ext_batch_mode"), default="product"
            )
        data["sim_batch_mode"] = normalize_batch_mode(
            data.get("sim_batch_mode"), default="product"
        )
        data["combine_mode"] = normalize_combine_mode(
            data.get("combine_mode"), default="one_to_one"
        )
        spacing = str(
            data.get("loss_scan_spacing", "linear") or "linear"
        ).strip().lower()
        data["loss_scan_spacing"] = (
            "log"
            if spacing in ("log", "log10", "logarithmic", "logspace")
            else "linear"
        )
        quantity = str(
            data.get("loss_scan_quantity", "loss") or "loss"
        ).strip().lower()
        data["loss_scan_quantity"] = (
            quantity
            if quantity in ("loss", "gradient", "hessian")
            else "loss"
        )

        valid = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in valid})

    def save(self, path: str):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "InferenceConfig":
        with open(path) as f:
            return cls.from_dict(json.load(f))
