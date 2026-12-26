"""Qt-free configuration schema for inverse-problem GUIs.

Model-specific defaults (true-parameter values, passes and grid ranges) are
supplied by the active model plugin's ``default_config()``.
"""

import json
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Dict, List, Optional


@dataclass
class InferenceConfig:
    # Ground truth source. The true-parameter panel is authoritative; loading
    # a parameter file simply populates that panel.
    ground_truth_mode: str = "synthetic"  # "synthetic" or "file"
    ground_truth_file: str = ""
    # Complete panel true parameters (internal, external and simulation)
    true_params: Dict[str, Any] = field(default_factory=dict)
    initial_kind: str = "Straight"
    # Force dynamic integration for every external condition; when off,
    # conditions are simulated statically/dynamically according to w0.
    dynamic: bool = False
    # Passes: list of {name, params, data_filter, fixed_params}
    passes: List[Dict[str, Any]] = field(default_factory=list)
    compute_hessian: bool = True
    # Single panel-authoritative internal condition and derived external grid.
    int_param_ranges: Dict[str, List] = field(default_factory=dict)
    ext_param_ranges: Dict[str, List] = field(default_factory=dict)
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
        # Ignore unknown keys (e.g. "inference_mode" from older configs) so
        # previously saved configs keep loading.
        valid = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in valid})

    def save(self, path: str):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "InferenceConfig":
        with open(path) as f:
            return cls.from_dict(json.load(f))
