"""Configuration schema for the inverse-problem GUI."""

from dataclasses import dataclass, field
from typing import List, Dict, Any

# Reuse forward ParamSpec for true-parameter editing
from live_gui.schema import PARAM_SPECS, ParamSpec, default_values


@dataclass
class InferenceConfig:
    # Ground truth source
    ground_truth_mode: str = "synthetic"  # "synthetic" or "file"
    ground_truth_file: str = ""
    # True parameters (used for synthetic ground truth)
    true_params: Dict[str, Any] = field(default_factory=default_values)
    initial_kind: str = "Straight"
    dynamic: bool = False
    # Inference setup
    elastic_params: List[str] = field(default_factory=lambda: ["Sp4"])
    viscous_params: List[str] = field(default_factory=lambda: ["tau_b"])
    inference_mode: str = "single_inference"  # or "cumulative_inference"
    int_param_ranges: Dict[str, List] = field(default_factory=lambda: {"Sp4": [1.0]})
    ext_param_ranges: Dict[str, List] = field(default_factory=lambda: {"A": [1e-6], "w0": [0.0, 1.0]})
    optimizer: str = "basinhopping_optimizer"
    n_jobs_simulation: int = 1
    n_jobs_inference: int = 1
    n_jobs_per_pass: int = -1
    checkpoint_str: str = "./checkpoints_inverse"
    t_sim_max: float = 300.0
