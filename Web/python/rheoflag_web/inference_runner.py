"""Browser inference runner.

Reuses the desktop ``InferenceEngine`` / ``PassSpec`` code (synced into
``desktop_inference/inference``) with the browser forward model (``model.py``)
and a slim, sequential, cancellable orchestration layer:

* no joblib/dill/signal, no filesystem checkpoints, no multiprocessing;
* default basin-hopping (desktop defaults) with a bounded random-displacement
  step and L-BFGS-B local searches, plus legacy single-start optimizers;
* finite-difference Hessian always computed at the converged optimum;
* relative MSE loss over the full state trajectory, matching the desktop workflow;
* per-observation static/dynamic simulation settings and time grids;
* automatic pass kinds (elastic / viscous / joint) with no fixed-value UI;
* progress events emitted as JSON strings through an optional callback.

Run natively: python3 python/test_inference.py
"""

from __future__ import annotations

import ast
import inspect
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
from scipy.optimize import Bounds, OptimizeResult, minimize

try:  # Available in both local SciPy and the Pyodide distribution.
    from scipy.optimize import basinhopping as _basinhopping
except Exception:  # pragma: no cover - exercised only if SciPy omits it
    _basinhopping = None

# Make the synced desktop inference package importable as ``inference``.
_DESKTOP = Path(__file__).resolve().parent / "desktop_inference"
if str(_DESKTOP) not in sys.path:
    sys.path.insert(0, str(_DESKTOP))

from inference.engine import InferenceEngine, InferenceResult  # noqa: E402
from inference.passes import PassSpec  # noqa: E402

from .model import (  # noqa: E402
    FIXED,
    INITIAL_KINDS,
    MAX_N_T,
    MUTABLE_INTERNAL,
    FlowModel,
    build_case,
    simulate_states,
    states_to_geometry,
)

MAX_PASSES = 8
MAX_STARTS = 10

# Desktop Python GUI defaults for basin-hopping and its local L-BFGS-B.
BASINHOPPING_DEFAULTS = {
    "niter": 49,
    "stepsize": 10.0,
    "T": 1.0,
    "tol": 1e-10,
}
LOCAL_LBFGSB_DEFAULTS = {
    "ftol": 1e-10,
    "gtol": 1e-10,
    "eps": 1e-8,
    "jac": "3-point",
}

# Automatic pass semantics selected by ``kind`` (no per-pass fixed-values UI).
AUTO_PASS_KINDS = {
    "elastic": {
        "name": "Elastic",
        "params": ["Sp4"],
        "filter": "w0_eq_0",
        "fixed": {"tau_b": 0.0, "tau_s": 0.0},
    },
    "viscous": {
        "name": "Viscous",
        "params": ["tau_b"],
        "filter": "w0_gt_0",
        "fixed": {"tau_s": 0.0},
    },
    "joint": {
        "name": "Joint",
        "params": ["Sp4", "tau_b"],
        "filter": "all",
        "fixed": {"tau_s": 0.0},
    },
}

# ``build_case`` fixes N=10; kept as module-level alias for readability.
FIXED_N = int(FIXED["N"])


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _relative_mse(predicted, ground_truth) -> float:
    """Energy-normalized MSE matching the desktop workflow loss.

    ``MSE / mean(ground_truth**2)`` keeps O(1) loss curvature for weak
    trajectories instead of scaling the objective down by their tiny energy.
    """
    predicted = np.asarray(predicted, dtype=float).ravel()
    ground_truth = np.asarray(ground_truth, dtype=float).ravel()
    if predicted.size != ground_truth.size:
        return float("nan")
    mse = float(np.mean((predicted - ground_truth) ** 2))
    energy = float(np.mean(ground_truth ** 2))
    if not np.isfinite(energy) or energy <= 0.0:
        return mse
    return float(mse / energy)


def _finite_or_none(value: Any) -> Any:
    if isinstance(value, (float, np.floating)):
        v = float(value)
        return v if math.isfinite(v) else None
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return value


def _message_text(value: Any) -> str:
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            try:
                parsed = ast.literal_eval(stripped)
            except (SyntaxError, ValueError):
                return stripped
            if isinstance(parsed, (list, tuple)):
                return _message_text(parsed)
        return stripped
    if isinstance(value, (list, tuple, np.ndarray)):
        parts = [str(item).strip() for item in list(value) if str(item).strip()]
        return "; ".join(parts)
    return str(value or "")


def _sanitize(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize(v) for v in value]
    if isinstance(value, np.ndarray):
        return _sanitize(value.tolist())
    if isinstance(value, np.generic):
        return _finite_or_none(value.item())
    return _finite_or_none(value)


def _flat(arr: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=np.float64).ravel()


def _pack_states(states: np.ndarray, N: int) -> dict:
    nodes, angles = states_to_geometry(states, N)
    return {
        "states": _flat(states),
        "states_shape": [int(x) for x in states.shape],
        "nodes": _flat(nodes),
        "nodes_shape": [int(x) for x in nodes.shape],
        "theta": _flat(angles),
        "theta_shape": [int(x) for x in angles.shape],
    }


def _validate_case_params(values: dict) -> dict:
    out = {}
    for key in MUTABLE_INTERNAL:
        try:
            v = float(values[key])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Missing or invalid internal parameter: {key}") from exc
        if not np.isfinite(v):
            raise ValueError(f"Parameter {key} must be finite.")
        out[key] = v
    if out["Sp4"] <= 0:
        raise ValueError("Sp4 must be positive.")
    for key in ("Beta", "tau_b", "tau_s"):
        if out[key] < 0:
            raise ValueError(f"{key} must be >= 0.")
    return out


# Oscillatory dynamic inference needs a smoother objective than adaptive BDF at
# default tolerances. LSODA is one of the forward GUI's supported dynamic
# methods and gives stable finite-difference gradients at practical cost.
INFERENCE_DYNAMIC_SOLVER = "BDF"


def _case_cfg(base_internal: dict, condition: dict) -> dict:
    dynamic = bool(condition["dynamic"])
    cfg = {
        **base_internal,
        "dynamic": dynamic,
        "initial_kind": condition["initial_kind"],
        "T_min": float(condition["T_min"]),
        "T_max": float(condition["T_max"]),
        "N_T": int(condition["N_T"]),
        "A": float(condition["A"]),
        "w0": float(condition["w0"]),
        "psi": float(condition["psi"]),
    }
    if dynamic:
        cfg["solver_method"] = INFERENCE_DYNAMIC_SOLVER
    return cfg


def _parse_condition(raw: dict, sim_raw: dict, idx: int) -> dict:
    """Parse one observation condition (per-observation static/dynamic grid)."""
    label = str(raw.get("label") or f"Observation {idx + 1}")
    try:
        A = float(raw.get("A", 0.0))
        w0 = float(raw.get("w0", 0.0))
        psi = float(raw.get("psi", math.pi / 2))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Observation {idx + 1} has invalid external parameters.") from exc
    if not all(math.isfinite(v) for v in (A, w0, psi)):
        raise ValueError(f"Observation {idx + 1} external parameters must be finite.")
    if A < 0:
        raise ValueError(f"Observation {idx + 1}: A must be >= 0.")
    if w0 < 0:
        raise ValueError(f"Observation {idx + 1}: w0 must be >= 0.")

    if "dynamic" in raw:
        dynamic = bool(raw["dynamic"])
    elif "dynamic" in sim_raw:
        dynamic = bool(sim_raw["dynamic"])
    else:
        dynamic = w0 > 0

    if "initial_kind" in raw:
        initial_kind = str(raw["initial_kind"])
    elif "initial_kind" in sim_raw:
        initial_kind = str(sim_raw["initial_kind"])
    else:
        initial_kind = "Straight"
    if initial_kind not in INITIAL_KINDS:
        raise ValueError(f"Unknown initial condition: {initial_kind!r}")

    if dynamic:
        if w0 <= 0:
            raise ValueError(
                f"Observation {idx + 1}: dynamic simulations require w0 > 0."
            )
        # Derived dynamic grid: [10 T0, 20 T0] sampled at dT = T0/50
        # (501 samples), where T0 = 1/f0 = 2*pi/w0. For w0 = 1 this is
        # [20*pi, 40*pi] with dT = pi/25.
        period = 2.0 * math.pi / w0
        auto_min = 10.0 * period
        auto_max = 20.0 * period
        auto_nt = 501
        has_grid = any(k in raw for k in ("T_min", "T_max", "N_T"))
        legacy_grid = (
            not has_grid
            and bool(sim_raw.get("dynamic"))
            and ("T_max" in sim_raw or "N_T" in sim_raw)
        )
        if has_grid:
            t_min = float(raw.get("T_min", auto_min))
            t_max = float(raw.get("T_max", auto_max))
            n_t = int(raw.get("N_T", auto_nt))
        elif legacy_grid:
            t_min = float(raw.get("T_min", sim_raw.get("T_min", FIXED["T_min"])))
            t_max = float(raw.get("T_max", sim_raw.get("T_max", auto_max)))
            n_t = int(raw.get("N_T", sim_raw.get("N_T", auto_nt)))
        else:
            t_min, t_max, n_t = auto_min, auto_max, auto_nt
        if not (math.isfinite(t_min) and math.isfinite(t_max)):
            raise ValueError(f"Observation {idx + 1}: time grid must be finite.")
        if t_min < 0:
            raise ValueError(f"Observation {idx + 1}: T_min must be >= 0.")
        if t_max <= t_min:
            raise ValueError(
                f"Observation {idx + 1}: T_max must be greater than T_min."
            )
        if not (2 <= n_t <= MAX_N_T):
            raise ValueError(
                f"Observation {idx + 1}: N_T must be between 2 and {MAX_N_T}."
            )
    else:
        if abs(w0) > 0.0:
            raise ValueError(
                f"Observation {idx + 1}: static simulations require w0 = 0."
            )
        t_min = 0.0
        if "T_min" in raw:
            t_min = float(raw["T_min"])
            if not math.isfinite(t_min) or t_min != 0.0:
                raise ValueError(
                    f"Observation {idx + 1}: static simulations require T_min = 0."
                )
        if "T_max" in raw:
            t_max = float(raw["T_max"])
        elif "T_max" in sim_raw:
            t_max = float(sim_raw["T_max"])
        else:
            t_max = 10.0
        if not math.isfinite(t_max) or t_max <= 0:
            raise ValueError(f"Observation {idx + 1}: T_max must be > 0.")
        n_t = 1

    return {
        "label": label,
        "A": A,
        "w0": w0,
        "psi": psi,
        "dynamic": dynamic,
        "initial_kind": initial_kind,
        "T_min": t_min,
        "T_max": t_max,
        "N_T": n_t,
    }


def _resolve_filter(name: str):
    if name in ("all", None, ""):
        return None
    if name == "w0_eq_0":
        return lambda w0: w0 == 0.0
    if name == "w0_gt_0":
        return lambda w0: w0 != 0.0
    raise ValueError(f"Unknown pass data filter: {name!r}")


def _json_progress(progress: Optional[Callable[[str], None]], payload: dict) -> None:
    if progress is None:
        return
    try:
        progress(json.dumps(_sanitize(payload), allow_nan=False))
    except Exception:
        # Progress reporting must never break the optimization.
        pass


class _BudgetExceeded(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Request parsing: target/observations
# ---------------------------------------------------------------------------
def _prepare_target(request: dict):
    target = request.get("target") or {}
    source = str(target.get("source", "synthetic"))
    if source not in ("synthetic", "observations"):
        raise ValueError(f"Unknown target source: {source!r}")

    sim_raw = target.get("sim") or {}
    base_internal = _validate_case_params(target.get("base_internal") or {})
    true_raw = target.get("true_internal")
    true_internal = _validate_case_params(true_raw) if true_raw else None
    # Synthetic data are generated from the "true" internal parameters, while
    # ``base_internal`` holds assumed background values for parameters not
    # inferred (unless a pass overrides them automatically).
    truth_internal = true_internal if true_internal is not None else base_internal

    if source == "synthetic":
        conditions = target.get("conditions") or []
        if not conditions:
            raise ValueError("At least one synthetic observation condition is required.")
    else:
        conditions = target.get("observations") or []
        if not conditions:
            raise ValueError("No captured or loaded observations were provided.")

    parsed_conditions = [
        _parse_condition(raw, sim_raw, idx)
        for idx, raw in enumerate(conditions)
    ]

    if (
        source == "synthetic"
        and true_internal is not None
        and true_internal.get("tau_b", 0.0) == 0.0
        and any(c["dynamic"] for c in parsed_conditions)
    ):
        raise ValueError(
            "When the ground-truth viscosity tau = 0, only static "
            "observations with w0 = 0 are allowed."
        )

    entries = []
    observations_out = []
    for idx, (raw, condition) in enumerate(zip(conditions, parsed_conditions)):
        label = condition["label"]
        if source == "synthetic":
            cfg = _case_cfg(truth_internal, condition)
            case = build_case(cfg)
            states = simulate_states(
                case["int_params"], case["ext_params"], case["sim_params"], case["N"])
            time_values = np.asarray(
                case["time_values"][: states.shape[1]], dtype=float)
        else:
            cfg = _case_cfg(base_internal, condition)
            case = build_case(cfg)
            try:
                flat = np.asarray(raw.get("states"), dtype=float).ravel()
            except Exception as exc:
                raise ValueError(f"Observation {idx + 1} has invalid state data.") from exc
            expected = (case["N"] + 2) * case["expected_n_t"]
            if flat.size != expected:
                raise ValueError(
                    f"Observation {idx + 1} has {flat.size} state values; "
                    f"expected {expected} for this simulation setting."
                )
            if not np.isfinite(flat).all():
                raise ValueError(f"Observation {idx + 1} contains non-finite values.")
            states = flat.reshape(case["N"] + 2, case["expected_n_t"])
            time_values = np.asarray(
                case["time_values"][: states.shape[1]], dtype=float)

        entries.append({
            "label": label,
            "condition": condition,
            "int_params": case["int_params"],
            "ext_params": case["ext_params"],
            "sim_params": case["sim_params"],
            "ground_truth": _flat(states),
            "states": states,
            "time": time_values,
            "N": case["N"],
        })
        observations_out.append({
            "label": label,
            "A": condition["A"],
            "w0": condition["w0"],
            "psi": condition["psi"],
            "dynamic": condition["dynamic"],
            "initial_kind": condition["initial_kind"],
            "T_min": condition["T_min"],
            "T_max": condition["T_max"],
            "N_T": condition["N_T"],
            "states": states,
            "time": time_values,
        })

    # Backwards-compatible top-level ``sim`` metadata (first observation).
    first = parsed_conditions[0]
    sim = {
        "dynamic": first["dynamic"],
        "initial_kind": first["initial_kind"],
        "T_min": first["T_min"],
        "T_max": first["T_max"],
        "N_T": first["N_T"],
    }

    return {
        "source": source,
        "sim": sim,
        "base_internal": base_internal,
        "true_internal": true_internal,
        "entries": entries,
        "observations": observations_out,
        "N": FIXED_N,
    }


# ---------------------------------------------------------------------------
# Optimizers
# ---------------------------------------------------------------------------
def _make_bounds(keys: List[str], params_by_key: dict) -> Bounds:
    lb, ub = [], []
    for key in keys:
        setting = params_by_key[key]
        lb.append(float(setting["lower"]))
        ub.append(float(setting["upper"]))
    return Bounds(lb=lb, ub=ub)


def _build_optimizer(method: str, options: dict, progress_cb, run_info: dict):
    """Return a callable compatible with InferenceEngine.optimizer."""
    deadline = run_info["deadline"]
    stats = run_info["stats"]

    def check_budget():
        if time.perf_counter() > deadline:
            raise _BudgetExceeded(
                f"Inference exceeded the {options.get('time_budget_s', 600):g} s time budget."
            )

    def optimizer(objective, x0, **kwargs):
        bounds = kwargs.get("bounds")
        max_iter = int(options.get("max_iter", 300))
        max_evals = int(options.get("max_evals", 2000))
        if max_iter < 1 or max_evals < 1:
            raise ValueError("Optimizer limits must be positive.")

        def guarded(x):
            check_budget()
            x_arr = np.asarray(x, dtype=float)
            stats["nfev"] += 1
            value = objective(x_arr)
            stats["last_x"] = x_arr
            stats["last_loss"] = value
            return value

        def emit_iteration(x_arr: np.ndarray, loss: float, *, phase: str) -> None:
            stats["nit"] += 1
            params_map = {
                key: float(x_arr[i]) for i, key in enumerate(run_info["keys"])
            }
            entry = {
                "event": "iter",
                "pass_name": run_info["pass_name"],
                "start": run_info.get("start"),
                "iteration": stats["nit"],
                "loss": loss,
                "nfev": stats["nfev"],
                "elapsed_s": time.perf_counter() - run_info["started"],
                "params": params_map,
                "phase": phase,
            }
            progress_cb(entry)

        def callback(xk, *args):
            check_budget()
            x_arr = np.asarray(xk, dtype=float)
            last_x = stats.get("last_x")
            if last_x is not None and np.allclose(x_arr, last_x, rtol=1e-9, atol=1e-12):
                loss = stats.get("last_loss")
            else:
                loss = guarded(x_arr)
            emit_iteration(x_arr, loss, phase="local")

        if bounds is not None and len(bounds.lb) != len(x0):
            bounds = None

        if method == "lbfgsb":
            lbfgsb_options = {
                "maxiter": max_iter,
                "maxfun": max_evals,
                "ftol": float(options.get("ftol", LOCAL_LBFGSB_DEFAULTS["ftol"])),
                "gtol": float(options.get("gtol", LOCAL_LBFGSB_DEFAULTS["gtol"])),
                "eps": float(options.get("eps", LOCAL_LBFGSB_DEFAULTS["eps"])),
                "finite_diff_rel_step": None,
            }
            res = minimize(
                guarded, x0, method="L-BFGS-B", jac=LOCAL_LBFGSB_DEFAULTS["jac"],
                bounds=bounds, callback=callback, options=lbfgsb_options,
            )
        elif method == "nelder-mead":
            res = minimize(
                guarded, x0, method="Nelder-Mead", bounds=bounds, callback=callback,
                options={"maxiter": max_iter, "maxfev": max_evals,
                         "xatol": 1e-6, "fatol": 1e-8},
            )
        elif method == "powell":
            res = minimize(
                guarded, x0, method="Powell", bounds=bounds, callback=callback,
                options={"maxiter": max_iter, "maxfev": max_evals,
                         "xtol": 1e-5, "ftol": 1e-8},
            )
        elif method == "basinhopping":
            if _basinhopping is None:
                raise ValueError("basinhopping unavailable")
            seed = int(options.get("seed", 0))
            niter = int(options.get("niter", BASINHOPPING_DEFAULTS["niter"]))
            stepsize = float(options.get("stepsize", BASINHOPPING_DEFAULTS["stepsize"]))
            T = float(options.get("T", BASINHOPPING_DEFAULTS["T"]))
            tol = float(options.get("tol", BASINHOPPING_DEFAULTS["tol"]))
            if niter < 1 or stepsize <= 0 or T <= 0:
                raise ValueError("Invalid basin-hopping configuration.")

            rng = np.random.default_rng(seed)
            step_rng = np.random.default_rng(seed + 1000003)

            def take_step(x):
                x_arr = np.asarray(x, dtype=float)
                if bounds is None:
                    lo = np.full_like(x_arr, -stepsize)
                    hi = np.full_like(x_arr, stepsize)
                else:
                    sl, sb = bounds.residual(x_arr)
                    lo = np.maximum(-sl, -stepsize)
                    hi = np.minimum(sb, stepsize)
                    lo = np.minimum(lo, hi)
                step = step_rng.uniform(low=lo, high=hi, size=x_arr.shape)
                return x_arr + step

            def local_callback(intermediate_result):
                check_budget()
                if hasattr(intermediate_result, "x"):
                    x_arr = np.asarray(intermediate_result.x, dtype=float)
                    raw_loss = getattr(intermediate_result, "fun", None)
                    if raw_loss is not None and math.isfinite(float(raw_loss)):
                        loss = float(raw_loss)
                    else:
                        loss = guarded(x_arr)
                else:
                    x_arr = np.asarray(intermediate_result, dtype=float)
                    last_x = stats.get("last_x")
                    if last_x is not None and np.allclose(
                        x_arr, last_x, rtol=1e-9, atol=1e-12
                    ):
                        loss = stats.get("last_loss")
                    else:
                        loss = guarded(x_arr)
                emit_iteration(x_arr, loss, phase="local")

            def global_callback(x, f, accept):
                check_budget()
                stats["basin_iter"] = int(stats.get("basin_iter", 0)) + 1
                try:
                    return bool(math.isfinite(float(f)) and float(f) < tol)
                except (TypeError, ValueError):
                    return False

            local_options = {
                "maxiter": max_iter,
                "maxfun": max_evals,
                "ftol": float(options.get("ftol", LOCAL_LBFGSB_DEFAULTS["ftol"])),
                "gtol": float(options.get("gtol", LOCAL_LBFGSB_DEFAULTS["gtol"])),
                "eps": float(options.get("eps", LOCAL_LBFGSB_DEFAULTS["eps"])),
                "finite_diff_rel_step": None,
            }
            minimizer_kwargs = {
                "method": "L-BFGS-B",
                "jac": LOCAL_LBFGSB_DEFAULTS["jac"],
                "options": local_options,
                "callback": local_callback,
            }
            if bounds is not None:
                minimizer_kwargs["bounds"] = bounds

            bh_kwargs: Dict[str, Any] = {}
            try:
                bh_params = set(inspect.signature(_basinhopping).parameters)
            except (TypeError, ValueError):  # pragma: no cover
                bh_params = set()
            if "seed" in bh_params:
                bh_kwargs["seed"] = seed
            elif "rng" in bh_params:
                bh_kwargs["rng"] = rng
            if "stepwise_factor" in bh_params:
                # Keep the desktop wrapper's effectively constant step size.
                bh_kwargs["stepwise_factor"] = 1.0 - 1e-16

            res = _basinhopping(
                func=guarded,
                x0=np.asarray(x0, dtype=float),
                niter=niter,
                T=T,
                stepsize=stepsize,
                minimizer_kwargs=minimizer_kwargs,
                take_step=take_step,
                callback=global_callback,
                **bh_kwargs,
            )
        else:
            raise ValueError(f"Unknown optimizer method: {method!r}")

        res.nfev = stats["nfev"]
        res.nit = max(int(getattr(res, "nit", 0) or 0), stats["nit"])
        return res

    return optimizer


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------
def run_inference(request: dict, progress: Optional[Callable[[str], None]] = None) -> dict:
    """Run the configured inference workflow and return a structured result."""
    started = time.perf_counter()

    target = _prepare_target(request)
    entries = target["entries"]
    base_int = target["base_internal"]
    N = target["N"]

    params_in = request.get("params") or []
    if not params_in:
        raise ValueError("Select at least one parameter to infer.")
    params_by_key: Dict[str, dict] = {}
    param_order: List[str] = []
    for p in params_in:
        key = str(p.get("key", ""))
        if key not in MUTABLE_INTERNAL:
            raise ValueError(f"Parameter {key!r} cannot be inferred in the browser (fixed or unknown).")
        if key in params_by_key:
            raise ValueError(f"Duplicate inference parameter: {key}")
        try:
            guess = float(p["guess"])
            lower = float(p["lower"])
            upper = float(p["upper"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Parameter {key} needs numeric guess/lower/upper values.") from exc
        if not all(math.isfinite(v) for v in (guess, lower, upper)):
            raise ValueError(f"Parameter {key} bounds/guess must be finite.")
        if not lower < upper:
            raise ValueError(f"Parameter {key}: lower bound must be less than upper bound.")
        if key == "Sp4" and lower <= 0:
            raise ValueError("Sp4 lower bound must be strictly positive.")
        if key != "Sp4" and lower < 0:
            raise ValueError(f"{key}: lower bound must be >= 0.")
        if key == "Sp4" and guess <= 0:
            raise ValueError("Sp4 initial guess must be positive.")
        if guess < 0:
            raise ValueError(f"{key}: initial guess must be >= 0.")
        if guess > upper:
            raise ValueError(f"{key}: initial guess must not exceed upper bound.")
        # Desktop SciPy clips starting values into the finite bounds, so the
        # default tau_b = 0 guess is accepted against the 1e-6 lower bound.
        params_by_key[key] = {"key": key, "guess": guess, "lower": lower, "upper": upper}
        param_order.append(key)

    passes_in = request.get("passes") or []
    if not passes_in:
        raise ValueError("At least one inference pass is required.")
    if len(passes_in) > MAX_PASSES:
        raise ValueError(f"At most {MAX_PASSES} passes are supported.")
    pass_specs: List[PassSpec] = []
    pass_meta: List[dict] = []
    for idx, spec in enumerate(passes_in):
        kind_raw = spec.get("kind")
        if kind_raw is not None:
            kind = str(kind_raw)
            template = AUTO_PASS_KINDS.get(kind)
            if template is None:
                raise ValueError(f"Unknown automatic pass kind: {kind!r}")
            name = str(spec.get("name") or template["name"])
            pkeys = list(template["params"])
            missing = [k for k in pkeys if k not in params_by_key]
            if missing:
                raise ValueError(
                    f"Pass {name!r} requires parameters not supplied: {', '.join(missing)}"
                )
            filter_name = str(template["filter"])
            data_filter = _resolve_filter(filter_name)
            fixed = dict(template["fixed"])
            pass_specs.append(PassSpec(name=name, params=pkeys, data_filter=data_filter,
                                       fixed_params=fixed))
            pass_meta.append({"name": name, "kind": kind, "params": pkeys,
                              "filter": filter_name, "fixed": dict(fixed)})
            continue

        # Legacy explicit pass configuration (kept for native/library callers).
        name = str(spec.get("name") or f"Pass {idx + 1}")
        pkeys = [str(k) for k in (spec.get("params") or [])]
        unknown = [k for k in pkeys if k not in params_by_key]
        if unknown:
            raise ValueError(
                f"Pass {name!r} asks for parameters not selected for inference: {', '.join(unknown)}"
            )
        if len(set(pkeys)) != len(pkeys):
            raise ValueError(f"Pass {name!r} lists a parameter more than once.")
        filter_name = str(spec.get("filter", "all") or "all")
        data_filter = _resolve_filter(filter_name)
        fixed_in = spec.get("fixed") or {}
        fixed = {}
        for k, v in fixed_in.items():
            if k in pkeys:
                raise ValueError(
                    f"Pass {name!r} both infers and fixes parameter {k!r}."
                )
            if k not in MUTABLE_INTERNAL:
                raise ValueError(f"Pass {name!r} fixes unknown parameter {k!r}.")
            fv = float(v)
            if not math.isfinite(fv):
                raise ValueError(f"Pass {name!r} fixed parameter {k} must be finite.")
            if k == "Sp4" and fv <= 0:
                raise ValueError(f"Pass {name!r} fixed Sp4 must be positive.")
            if k != "Sp4" and fv < 0:
                raise ValueError(f"Pass {name!r} fixed {k} must be >= 0.")
            fixed[k] = fv
        pass_specs.append(PassSpec(name=name, params=pkeys, data_filter=data_filter,
                                   fixed_params=fixed))
        pass_meta.append({"name": name, "kind": "custom", "params": pkeys,
                          "filter": filter_name, "fixed": fixed})

    opt_in = request.get("optimizer") or {}
    method = str(opt_in.get("method", "basinhopping"))
    messages: List[str] = []
    if method == "multistart-lbfgsb":
        base_method = "lbfgsb"
        starts = int(opt_in.get("starts", 3))
        if not (1 <= starts <= MAX_STARTS):
            raise ValueError(f"Multistart count must be between 1 and {MAX_STARTS}.")
    elif method in ("lbfgsb", "nelder-mead", "powell", "basinhopping"):
        base_method = method
        starts = 1
    else:
        raise ValueError(f"Unknown optimizer method: {method!r}")
    if base_method == "basinhopping" and _basinhopping is None:
        base_method = "lbfgsb"
        messages.append("Basin-hopping is unavailable in this SciPy build; using L-BFGS-B fallback.")
    budget = float(opt_in.get("time_budget_s", 600.0))
    if not math.isfinite(budget) or budget <= 0:
        raise ValueError("Time budget must be > 0.")
    default_max_iter = 300 if base_method == "basinhopping" else 200
    default_max_evals = 2000 if base_method == "basinhopping" else 1000
    options = {
        "max_iter": int(opt_in.get("max_iter", default_max_iter)),
        "max_evals": int(opt_in.get("max_evals", default_max_evals)),
        "time_budget_s": budget,
        "niter": int(opt_in.get("niter", BASINHOPPING_DEFAULTS["niter"])),
        "stepsize": float(opt_in.get("stepsize", BASINHOPPING_DEFAULTS["stepsize"])),
        "T": float(opt_in.get("T", BASINHOPPING_DEFAULTS["T"])),
        "tol": float(opt_in.get("tol", BASINHOPPING_DEFAULTS["tol"])),
        "ftol": float(opt_in.get("ftol", LOCAL_LBFGSB_DEFAULTS["ftol"])),
        "gtol": float(opt_in.get("gtol", LOCAL_LBFGSB_DEFAULTS["gtol"])),
        "eps": float(opt_in.get("eps", LOCAL_LBFGSB_DEFAULTS["eps"])),
        "seed": int(opt_in.get("seed", 0)),
    }
    seed = options["seed"]

    deadline = started + budget
    progress_cb = lambda payload: _json_progress(progress, payload)
    loss_history: List[dict] = []
    passes_out: List[dict] = []
    rows: List[dict] = []
    merged: Dict[str, float] = {}
    rng = np.random.default_rng(seed)

    def remember_progress(event: dict) -> None:
        progress_cb(event)
        if event.get("event") == "iter":
            loss_history.append({
                "pass_name": event["pass_name"],
                "start": event.get("start"),
                "iteration": event["iteration"],
                "loss": event["loss"],
                "nfev": event.get("nfev"),
                "elapsed_s": event["elapsed_s"],
                "params": event["params"],
                "phase": event.get("phase", "local"),
            })

    # Working internal-parameter state carried across passes. Start from a
    # full model parameter dict (N, k0, X_0, ...) and overlay the mutable
    # background values, then persist fixed/inferred values across passes.
    background = dict(entries[0]["int_params"])
    background.update(base_int)
    true_internal = target["true_internal"]
    first_initial_full: Optional[Dict[str, float]] = None
    inferred_so_far = set()

    for spec_idx, (spec, meta) in enumerate(zip(pass_specs, pass_meta)):
        pass_name = spec.name
        pkeys = list(spec.params)
        if not pkeys:
            passes_out.append({**meta, "skipped": True, "skip_reason": "no parameters",
                               "initial": {}, "result": None})
            continue

        # Filter observations for this pass.
        pass_entries = entries
        if spec.data_filter is not None:
            pass_entries = [
                e for e in entries if spec.data_filter(e["ext_params"].get("w0", 0.0))
            ]
        if not pass_entries:
            msg = f"Pass {pass_name!r} skipped: no observation matches its data filter."
            messages.append(msg)
            remember_progress({"event": "note", "message": msg})
            passes_out.append({**meta, "skipped": True, "skip_reason": "no matching observations",
                               "initial": {}, "result": None})
            continue

        # Automatic viscous semantics: fix Sp4 to the previously inferred
        # elasticity, or to the ground-truth elasticity on a first pass.
        pass_fixed = dict(spec.fixed_params)
        if meta.get("kind") == "viscous":
            if "Sp4" in inferred_so_far and "Sp4" in merged:
                sp4_fixed = float(merged["Sp4"])
            elif true_internal is not None and "Sp4" in true_internal:
                sp4_fixed = float(true_internal["Sp4"])
            else:
                sp4_fixed = float(background["Sp4"])
            pass_fixed = {"Sp4": sp4_fixed, "tau_s": 0.0}

        gt_for_pass = dict(background)
        gt_for_pass.update(pass_fixed)
        initial_map = {k: params_by_key[k]["guess"] for k in pkeys}
        if first_initial_full is None:
            first_state = dict(gt_for_pass)
            first_state.update(initial_map)
            first_initial_full = first_state
        bounds = _make_bounds(pkeys, params_by_key)

        gt_list = [e["ground_truth"] for e in pass_entries]
        ext_list = [e["ext_params"] for e in pass_entries]
        sim_list = [e["sim_params"] for e in pass_entries]

        # Starts for this pass.
        start_vectors: List[Dict[str, float]] = [dict(initial_map)]
        if starts > 1:
            lb = np.asarray(bounds.lb, dtype=float)
            ub = np.asarray(bounds.ub, dtype=float)
            for _ in range(starts - 1):
                sample = rng.uniform(0.0, 1.0, size=len(pkeys))
                vec = lb + sample * (ub - lb)
                start_vectors.append({k: float(vec[i]) for i, k in enumerate(pkeys)})

        remember_progress({"event": "pass_start", "pass_name": pass_name,
                           "pass_kind": meta.get("kind", "custom"),
                           "param_keys": pkeys, "starts": starts})

        best: Optional[InferenceResult] = None
        best_start = 0
        best_vector: Optional[List[float]] = None
        best_nfev = 0
        for start_idx, start_map in enumerate(start_vectors):
            stats = {"nfev": 0, "nit": 0, "basin_iter": 0,
                     "last_x": None, "last_loss": None}
            run_info = {
                "deadline": deadline,
                "stats": stats,
                "keys": pkeys,
                "pass_name": pass_name,
                "start": start_idx + 1 if starts > 1 else None,
                "started": started,
            }
            optimizer_step = _build_optimizer(base_method, options, remember_progress, run_info)
            engine = InferenceEngine(
                model_class=FlowModel,
                ground_truths=gt_list,
                ext_params_list=ext_list,
                sim_params_list=sim_list,
                loss_fn=_relative_mse,
                optimizer=optimizer_step,
                optimizer_kwargs={"bounds": bounds},
                compute_hessian=False,
            )
            result = engine.run(
                initial_guess=start_map,
                ground_truth_int_params=gt_for_pass,
                param_keys_to_infer=pkeys,
            )
            result_nfev = stats["nfev"]
            if best is None or (result.loss < best.loss):
                best = result
                best_start = start_idx
                best_vector = [float(result.params[k]) for k in pkeys]
                best_nfev = result_nfev

        assert best is not None

        # Hessian is always computed (no user checkbox).
        hessian = None
        covariance = None
        std_errors = None
        hessian_ok = False
        remember_progress({"event": "hessian", "pass_name": pass_name})
        try:
            hess_engine = InferenceEngine(
                model_class=FlowModel,
                ground_truths=gt_list,
                ext_params_list=ext_list,
                sim_params_list=sim_list,
                loss_fn=_relative_mse,
                optimizer=lambda objective, x0, **kwargs: None,
                optimizer_kwargs={"bounds": bounds},
                compute_hessian=False,
            )
            hessian, covariance = hess_engine.hessian_at(
                np.asarray(best_vector, dtype=float), pkeys, gt_for_pass)
            if hessian is not None and not np.isfinite(hessian).all():
                hessian = None
            if covariance is not None and not np.all(np.isfinite(covariance)):
                covariance = None
            elif covariance is not None:
                diag = np.diag(covariance)
                if np.any(diag < 0):
                    covariance = None
                else:
                    std_errors = np.sqrt(np.abs(diag))
            if hessian is None:
                covariance = None
                std_errors = None
            elif covariance is None:
                messages.append(
                    f"Pass {pass_name!r}: Hessian covariance is unavailable "
                    "(singular or indefinite Hessian); standard errors omitted."
                )
            hessian_ok = hessian is not None
        except Exception as exc:
            messages.append(f"Pass {pass_name!r}: Hessian computation failed: {exc}")

        result_out = {
            "params": {k: float(v) for k, v in best.params.items()},
            "loss": _finite_or_none(float(best.loss)),
            "converged": bool(best.converged),
            "message": _message_text(best.message),
            "n_iter": int(best.n_iter),
            "nfev": int(best_nfev),
            "std_errors": ([_finite_or_none(float(v)) for v in std_errors]
                           if std_errors is not None else None),
            "hessian": (_sanitize(np.asarray(hessian).tolist())
                        if hessian is not None else None),
            "covariance": (_sanitize(np.asarray(covariance).tolist())
                           if covariance is not None else None),
            "starts": int(starts),
            "best_start": int(best_start + 1),
        }
        merged.update(result_out["params"])
        inferred_so_far.update(pkeys)
        background.update(pass_fixed)
        background.update(result_out["params"])

        meta_fixed = dict(pass_fixed)
        messages.append(f"Pass {pass_name!r}: {result_out['message']}")
        for key in pkeys:
            inferred = float(best.params[key])
            true_v = true_internal.get(key) if true_internal else None
            if true_v is not None:
                rel = (abs(inferred - float(true_v)) / abs(float(true_v))
                       if float(true_v) != 0 else None)
            else:
                rel = None
            sigma = None
            if std_errors is not None and hessian_ok:
                idx = pkeys.index(key)
                sigma = _finite_or_none(float(std_errors[idx]))
            rows.append({
                "pass_name": pass_name,
                "param": key,
                "true": float(true_v) if true_v is not None else None,
                "initial": float(initial_map[key]),
                "inferred": inferred,
                "rel_error": _finite_or_none(rel),
                "loss": result_out["loss"],
                "converged": result_out["converged"],
                "n_iter": result_out["n_iter"],
                "nfev": result_out["nfev"],
                "std_error": sigma,
            })

        passes_out.append({**meta, "fixed": meta_fixed, "skipped": False,
                           "initial": initial_map, "result": result_out})
        remember_progress({"event": "pass_done", "pass_name": pass_name,
                           "result": _sanitize(result_out)})

    if not any(not p["skipped"] for p in passes_out):
        raise ValueError("No pass could run against the selected observations.")

    # ------------------------------------------------------------------ fit data
    def predict(internal_values: Dict[str, float]):
        internal_full = {k: float(internal_values[k]) for k in MUTABLE_INTERNAL}
        packed = []
        total = 0.0
        valid_count = 0
        for entry in entries:
            int_params = dict(entry["int_params"])
            int_params.update(internal_full)
            try:
                states = simulate_states(
                    int_params, entry["ext_params"], entry["sim_params"], entry["N"])
                pack = _pack_states(states, entry["N"])
                flat_pred = _flat(states)
                loss = _relative_mse(flat_pred, entry["ground_truth"])
                if not math.isfinite(loss):
                    loss = None
                else:
                    total += loss
                    valid_count += 1
            except Exception:
                pack = None
                loss = None
            packed.append({"pack": pack, "loss": loss})
        total_loss = (total / valid_count) if valid_count == len(entries) else None
        return packed, (_finite_or_none(total_loss) if total_loss is not None else None)

    initial_full = dict(base_int)
    initial_full.update({k: params_by_key[k]["guess"] for k in param_order})
    if first_initial_full is not None:
        initial_full = dict(first_initial_full)
    inferred_full = dict(background)
    initial_pack, _ = predict(initial_full)
    inferred_pack, _ = predict(inferred_full)

    observations_out = []
    for idx, obs in enumerate(target["observations"]):
        states = obs["states"]
        obs_pack = _pack_states(states, N)
        init = initial_pack[idx]
        inf = inferred_pack[idx]
        obs_pack["label"] = obs["label"]
        obs_pack["A"] = obs["A"]
        obs_pack["w0"] = obs["w0"]
        obs_pack["psi"] = obs["psi"]
        obs_pack["dynamic"] = bool(obs["dynamic"])
        obs_pack["static"] = not bool(obs["dynamic"])
        obs_pack["initial_kind"] = obs["initial_kind"]
        obs_pack["T_min"] = float(obs["T_min"])
        obs_pack["T_max"] = float(obs["T_max"])
        obs_pack["N_T"] = int(obs["N_T"])
        obs_pack["time"] = _flat(np.asarray(obs["time"], dtype=float))
        obs_pack["initial"] = {
            **(init["pack"] or {}),
            "loss": init["loss"],
        } if init["pack"] is not None else {"loss": None}
        obs_pack["inferred"] = {
            **(inf["pack"] or {}),
            "loss": inf["loss"],
        } if inf["pack"] is not None else {"loss": None}
        observations_out.append(obs_pack)

    # Aggregate relative MSE at the initial and inferred parameters (mean over cases).
    def _agg_loss(packs):
        vals = [p["loss"] for p in packs]
        if any(v is None for v in vals):
            return None
        return _finite_or_none(sum(vals) / len(vals))

    elapsed = float(time.perf_counter() - started)
    return {
        "ok": True,
        "elapsed_s": elapsed,
        "optimizer_method": base_method,
        "target": {
            "source": target["source"],
            "sim": target["sim"],
            "base_internal": base_int,
            "true_internal": true_internal,
        },
        "observations": observations_out,
        "passes": passes_out,
        "rows": rows,
        "merged": merged,
        "fitted_internal": inferred_full,
        "initial_internal": initial_full,
        "initial_loss": _agg_loss(initial_pack),
        "inferred_loss": _agg_loss(inferred_pack),
        "loss_history": loss_history,
        "messages": messages,
    }
