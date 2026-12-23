"""Configuration schema for the inverse-problem GUI."""

import json
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Dict, List

# Reuse forward ParamSpec for true-parameter editing
from forward.forward_gui.schema import PARAM_SPECS, ParamSpec, default_values


@dataclass
class InferenceConfig:
    # Ground truth source
    ground_truth_mode: str = "synthetic"  # "synthetic" or "file"
    ground_truth_file: str = ""
    # True parameters (used for synthetic ground truth)
    true_params: Dict[str, Any] = field(default_factory=default_values)
    initial_kind: str = "Straight"
    dynamic: bool = False
    # Passes: list of {name, params, data_filter, fixed_params}
    #   data_filter: "w0_eq_0" (elastic), "w0_gt_0" (viscous), "all" (single pass)
    passes: List[Dict[str, Any]] = field(default_factory=lambda: [
        {"name": "Elastic", "params": ["Sp4"], "data_filter": "w0_eq_0",
         "fixed_params": {"tau_b": 0.0, "tau_s": 0.0}},
        {"name": "Viscous", "params": ["tau_b"], "data_filter": "w0_gt_0",
         "fixed_params": {}},
    ])
    compute_hessian: bool = True
    int_param_ranges: Dict[str, List] = field(default_factory=lambda: {"Sp4": [1.0]})
    ext_param_ranges: Dict[str, List] = field(default_factory=lambda: {"A": [1e-6], "w0": [0.0, 1.0]})
    optimizer: str = "basinhopping_optimizer"
    n_jobs_simulation: int = 1
    n_jobs_inference: int = 1
    n_jobs_per_pass: int = -1
    checkpoint_str: str = "./checkpoints_inverse"
    t_sim_max: float = 300.0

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
