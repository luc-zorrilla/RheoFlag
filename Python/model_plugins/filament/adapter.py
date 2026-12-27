"""Qt-free adapter describing the viscoelastic-filament mathematical model.

The GUI and workflow shells only talk to this small object (or an equivalent
adapter supplied by another plugin).  Physics and subprocess entry points in
this package never import Qt.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, Iterable, List, Sequence

import numpy as np

FILAMENT_BACKEND_ENTRY = "model_plugins.filament.backend:run_forward"
FILAMENT_INFERENCE_BACKEND_ENTRY = "model_plugins.filament.backend:run_inference"
FILAMENT_LOSS_SCAN_BACKEND_ENTRY = "model_plugins.filament.backend:run_loss_scan"
FILAMENT_SNAPSHOT_BACKEND_ENTRY = "model_plugins.filament.backend:run_snapshot"
FILAMENT_INVERSE_VIEW_BACKEND_ENTRY = FILAMENT_SNAPSHOT_BACKEND_ENTRY


def filament_model_class():
    """Return the composed filament model class used for ground truths."""
    from models.filament import ViscoElasticFilament_FlowParams_ScalarBending

    return ViscoElasticFilament_FlowParams_ScalarBending


def filament_bounds(param_keys: Sequence[str]):
    """Model-specific optimization bounds for filament parameter names."""
    from scipy.optimize import Bounds

    lb: List[float] = []
    for key in param_keys:
        key = str(key)
        if key in ("Sp4",) or "Sp4" in key:
            lb.append(0.0)
        else:
            lb.append(1e-6)
    return Bounds(lb=lb, ub=[1e6] * len(lb))


def filament_default_initial_guess(param_keys: Sequence[str]) -> Dict[str, float]:
    """Default starting values for inferred filament parameters."""
    defaults: Dict[str, float] = {}
    for key in param_keys:
        key = str(key)
        if key == "tau_b":
            defaults[key] = 0.0
        elif key.startswith("Sp"):
            defaults[key] = 1e-1
        else:
            defaults[key] = 1.0
    return defaults


def filament_pass_specs():
    """Default two-pass elastic/viscous configuration for the filament."""
    from inference.passes import elastic_viscous_passes

    return elastic_viscous_passes(["Sp4"], ["tau_b"])


@dataclass(frozen=True)
class FilamentModelAdapter:
    """Generic-model operations required by simulation/inference shells."""

    model_id: str = "filament"
    display_title: str = "RheoFlag"
    display_subtitle: str = "Live viscoelastic filament simulator"
    forward_backend_entry: str = FILAMENT_BACKEND_ENTRY
    inference_backend_entry: str = FILAMENT_INFERENCE_BACKEND_ENTRY

    # -- model / inference policy ----------------------------------------
    def model_class(self):
        return filament_model_class()

    def bounds(self, param_keys: Sequence[str]):
        return filament_bounds(param_keys)

    def default_initial_guess(self, param_keys: Sequence[str]) -> Dict[str, float]:
        return filament_default_initial_guess(param_keys)

    def default_pass_specs(self):
        return filament_pass_specs()

    # -- grid simulation parameter construction -------------------------
    def default_int_ranges(self) -> Dict[str, Any]:
        return {"Sp4": [1.0]}

    def default_ext_ranges(self) -> Dict[str, Any]:
        return {"A": [1e-6]}

    def initial_state(self, N: int, initial_kind: str = "Default"):
        from forward.forward_gui.simulator import initial_state

        kind = "Straight" if not initial_kind or initial_kind == "Default" else initial_kind
        return initial_state(int(N), kind)

    def build_int_params(self, values: Dict[str, Any], *,
                         initial_kind: str = "Default"):
        from forward.forward_gui.initial_position import validate_x0
        from models.filament import StraightLine

        merged = dict(values)
        N = int(merged.get("N", 10))
        raw_x0 = merged.get("X_0")
        use_initial = raw_x0 is None
        if isinstance(raw_x0, np.ndarray):
            use_initial = raw_x0.size == 0
        elif isinstance(raw_x0, (list, tuple)):
            use_initial = len(raw_x0) == 0
        elif raw_x0 is not None:
            try:
                use_initial = not bool(raw_x0)
            except Exception:
                use_initial = False
        if use_initial:
            kind = "Straight" if (not initial_kind or initial_kind == "Default") else initial_kind
            merged["X_0"] = self.initial_state(N, kind)
        else:
            merged["X_0"] = validate_x0(
                np.asarray(raw_x0, dtype=float).ravel(), N
            )
        defaults = {
            "Sp4": 1.0,
            "N": 10,
            "k0": 1e13,
            "bool_EI": True,
            "Beta": 0.0,
            "tau_b": 0.0,
            "tau_s": 0.0,
            "gamma": 2.0,
            "n_L": [0, 0],
            "m_L": 0,
        }
        out = {"X_0": np.asarray(merged["X_0"], dtype=float)}
        for key, default in defaults.items():
            out[key] = merged.get(key, default)
        out["N"] = int(round(float(out["N"])))
        return out

    @staticmethod
    def int_params_metadata(int_params: Dict[str, Any]) -> Dict[str, Any]:
        meta = {}
        for key, value in int_params.items():
            if key in ("n_L", "X_0") or isinstance(value, (str, bytes, list, dict)):
                continue
            if isinstance(value, (bool, int, float, np.number)):
                meta[key] = value.item() if isinstance(value, np.generic) else value
        return meta

    def build_ext_params(self, values: Dict[str, Any]):
        merged = dict(values)
        defaults = {
            "Lambdas": None,
            "Zetas": None,
            "A": 1e-6,
            "w0": 0.0,
            "psi": float(np.pi / 2.0),
        }
        out = {}
        for key, default in defaults.items():
            out[key] = merged.get(key, default)
        return out

    def build_sim_params(self, values: Dict[str, Any]):
        merged = dict(values)
        T_span = merged.get("T_span", (1e6, 2e6))
        T_eval = merged.get("T_eval")
        if T_eval is None:
            T_eval = np.linspace(1e6, 2e6, 1)
        return {
            "T_span": T_span,
            "T_eval": T_eval,
            "method": merged.get("method", "hybr"),
            "T_sim_max": merged.get("T_sim_max", 300.0),
        }

    def sim_params_for_condition(
        self,
        w0: float,
        sim_params: Dict[str, Any] | None = None,
        *,
        t_sim_max: Optional[float] = None,
    ):
        """Build one simulation configuration from batch time-grid values.

        Conditions with ``w0 == 0`` are static and use the static solver.
        Conditions with ``w0 > 0`` are dynamic and use the supplied
        ``T_min`` / ``T_max`` / ``N_T`` grid with the BDF solver.
        """
        spec = dict(sim_params or {})
        wall = spec.get("T_sim_max", t_sim_max if t_sim_max is not None else 20.0)
        wall = float(wall)
        if not math.isfinite(wall) or wall <= 0.0:
            raise ValueError("T_sim_max must be a positive finite number.")
        w0 = float(w0)
        if not math.isfinite(w0) or w0 < 0.0:
            raise ValueError("w0 must be a non-negative finite number.")
        if w0 == 0.0:
            return self.build_sim_params({
                "T_span": (0.0, 0.0),
                "T_eval": np.array([0.0], dtype=float),
                "method": "hybr",
                "T_sim_max": wall,
            })
        t_min = float(spec.get("T_min", 0.0))
        t_max = float(spec.get("T_max", 10.0))
        n_t = int(round(float(spec.get("N_T", 200))))
        if not (math.isfinite(t_min) and math.isfinite(t_max)):
            raise ValueError("T_min and T_max must be finite.")
        if t_max <= t_min:
            raise ValueError("T_max must be greater than T_min for dynamic w0 > 0.")
        if n_t < 2:
            raise ValueError("N_T must be at least 2 for dynamic w0 > 0.")
        return self.build_sim_params({
            "T_span": (t_min, t_max),
            "T_eval": np.linspace(t_min, t_max, n_t),
            "method": "BDF",
            "T_sim_max": wall,
        })

    def sim_params_for_w0(self, w0: float, t_sim_max: float = 300.0):
        if w0 == 0.0:
            sim_params_dict = {
                "T_span": (1e6, 2e6),
                "T_eval": np.linspace(1e6, 2e6, 1),
                "method": "hybr",
                "T_sim_max": float(t_sim_max),
            }
        else:
            T0 = 1.0 / w0
            T_start = 10.0 * T0
            T_end = 20.0 * T0
            dT = (1.0 / 10.0) * T0
            N_T = int(round((T_end - T_start) / dT)) + 1
            sim_params_dict = {
                "T_span": (T_start, T_end),
                "T_eval": np.linspace(T_start, T_end, N_T),
                "method": "BDF",
                "T_sim_max": float(t_sim_max),
            }
        return self.build_sim_params(sim_params_dict)

    def compose_model(self, int_params, param_keys_to_infer,
                      model_class=None):
        from models.filament import ViscoElasticFilament_FlowParams_ScalarBending

        base = model_class or ViscoElasticFilament_FlowParams_ScalarBending
        fixed_params = dict(int_params)
        keys = list(param_keys_to_infer)

        def embed_params_flow(reduced_int_params, ext_params, sim_params):
            full_params = fixed_params.copy()
            for key in keys:
                if key in reduced_int_params:
                    full_params[key] = reduced_int_params[key]
            return full_params

        return base.compose(compose_int_params=embed_params_flow)

    # -- forward simulation ----------------------------------------------
    def simulate(
        self,
        params: Dict[str, Any],
        initial_kind: str = "Proximal bend",
        initial_position=None,
    ):
        from forward.forward_gui.simulator import run_simulation

        return run_simulation(
            params, initial_kind, initial_position=initial_position
        )

    @staticmethod
    def validate_forward_params(params: Dict[str, Any]) -> str | None:
        """Validate generic forward request limits before launching a job."""
        from forward.forward_gui.simulator import MAX_SIMULATION_SAMPLES

        dynamic = bool(params.get("dynamic", False))
        if not dynamic:
            return None
        try:
            n_t = int(round(float(params.get("N_T", 0))))
        except (TypeError, ValueError):
            return "N_T must be an integer."
        if n_t > MAX_SIMULATION_SAMPLES:
            return (
                f"**Simulation not started:** N_T = {n_t:,} exceeds the "
                f"safe limit of {MAX_SIMULATION_SAMPLES:,} samples for the "
                "dynamic solver. Reduce N_T or run a static simulation."
            )
        return None


def default_adapter() -> FilamentModelAdapter:
    return FilamentModelAdapter()


__all__ = [
    "FILAMENT_BACKEND_ENTRY",
    "FILAMENT_INFERENCE_BACKEND_ENTRY",
    "FILAMENT_LOSS_SCAN_BACKEND_ENTRY",
    "FILAMENT_SNAPSHOT_BACKEND_ENTRY",
    "FILAMENT_INVERSE_VIEW_BACKEND_ENTRY",
    "FilamentModelAdapter",
    "default_adapter",
    "filament_bounds",
    "filament_default_initial_guess",
    "filament_model_class",
    "filament_pass_specs",
]
