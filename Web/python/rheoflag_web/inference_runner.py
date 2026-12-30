"""Browser inference runner.

Reuses the desktop ``InferenceEngine`` / ``PassSpec`` code (synced into
``desktop_inference/inference``) with the browser forward model (``model.py``)
and a slim, sequential, cancellable orchestration layer:

* no joblib/dill/signal, no filesystem checkpoints, no multiprocessing;
* SciPy L-BFGS-B / Nelder-Mead / Powell, plus sequential L-BFGS-B multistart;
* optional finite-difference Hessian at the converged optimum;
* MSE loss over the full state trajectory, matching the desktop workflow;
* progress events emitted as JSON strings through an optional callback.

Run natively: python3 python/test_inference.py
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
from scipy.optimize import Bounds, minimize

# Make the synced desktop inference package importable as ``inference``.
_DESKTOP = Path(__file__).resolve().parent / "desktop_inference"
if str(_DESKTOP) not in sys.path:
    sys.path.insert(0, str(_DESKTOP))

from inference.engine import InferenceEngine, InferenceResult  # noqa: E402
from inference.passes import PassSpec, elastic_viscous_passes, single_pass  # noqa: E402

from .model import (  # noqa: E402
    FIXED,
    INITIAL_KINDS,
    MAX_N_T,
    MUTABLE_INTERNAL,
    FlowModel,
    build_case,
    initial_state,
    simulate_states,
    states_to_geometry,
)

MAX_PASSES = 8
MAX_STARTS = 10


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _mse(predicted, ground_truth) -> float:
    predicted = np.asarray(predicted, dtype=float).ravel()
    ground_truth = np.asarray(ground_truth, dtype=float).ravel()
    if predicted.size != ground_truth.size:
        return float("nan")
    return float(np.mean((predicted - ground_truth) ** 2))


def _finite_or_none(value: Any) -> Any:
    if isinstance(value, (float, np.floating)):
        v = float(value)
        return v if math.isfinite(v) else None
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return value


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


def _case_cfg(base_internal: dict, sim: dict, condition: dict) -> dict:
    return {
        **base_internal,
        "dynamic": bool(sim.get("dynamic", False)),
        "initial_kind": str(sim.get("initial_kind", "Straight")),
        "T_max": float(sim.get("T_max", 10.0)),
        "N_T": int(sim.get("N_T", 50)),
        "A": float(condition.get("A", 0.0)),
        "w0": float(condition.get("w0", 0.0)),
        "psi": float(condition.get("psi", math.pi / 2)),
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

    sim_in = target.get("sim") or {}
    dynamic = bool(sim_in.get("dynamic", False))
    initial_kind = str(sim_in.get("initial_kind", "Straight"))
    if initial_kind not in INITIAL_KINDS:
        raise ValueError(f"Unknown initial condition: {initial_kind!r}")
    t_max = float(sim_in.get("T_max", 10.0))
    n_t = int(sim_in.get("N_T", 50))
    if not math.isfinite(t_max) or t_max <= 0:
        raise ValueError("T_max must be > 0.")
    if dynamic and not (2 <= n_t <= MAX_N_T):
        raise ValueError(f"N_T must be between 2 and {MAX_N_T} in dynamic mode.")
    if source == "synthetic" and not dynamic:
        # Static integration uses a single equilibrium sample.
        n_t_effective = 1
    else:
        n_t_effective = n_t

    base_internal = _validate_case_params(target.get("base_internal") or {})
    true_raw = target.get("true_internal")
    true_internal = _validate_case_params(true_raw) if true_raw else None
    # Synthetic data are generated from the "true" internal parameters, while
    # ``base_internal`` holds the assumed values for parameters not inferred
    # (unless a pass overrides them via ``fixed_params``).
    truth_internal = true_internal if true_internal is not None else base_internal
    sim = {"dynamic": dynamic, "initial_kind": initial_kind, "T_max": t_max, "N_T": n_t}

    if source == "synthetic":
        conditions = target.get("conditions") or []
        if not conditions:
            raise ValueError("At least one synthetic observation condition is required.")
        entries = []
        observations_out = []
        for idx, cond in enumerate(conditions):
            label = str(cond.get("label") or f"Observation {idx + 1}")
            condition = {
                "label": label,
                "A": float(cond.get("A", 0.0)),
                "w0": float(cond.get("w0", 0.0)),
                "psi": float(cond.get("psi", math.pi / 2)),
            }
            cfg = _case_cfg(truth_internal, sim, condition)
            case = build_case(cfg)
            states = simulate_states(
                case["int_params"], case["ext_params"], case["sim_params"], case["N"])
            entries.append({
                "label": label,
                "condition": condition,
                "int_params": case["int_params"],
                "ext_params": case["ext_params"],
                "sim_params": case["sim_params"],
                "ground_truth": _flat(states),
                "states": states,
                "N": case["N"],
            })
            observations_out.append({
                "label": label, "A": condition["A"], "w0": condition["w0"],
                "psi": condition["psi"], "states": states,
            })
    else:
        obs_in = target.get("observations") or []
        if not obs_in:
            raise ValueError("No captured or loaded observations were provided.")
        entries = []
        observations_out = []
        for idx, obs in enumerate(obs_in):
            label = str(obs.get("label") or f"Observation {idx + 1}")
            condition = {
                "label": label,
                "A": float(obs.get("A", 0.0)),
                "w0": float(obs.get("w0", 0.0)),
                "psi": float(obs.get("psi", math.pi / 2)),
            }
            cfg = _case_cfg(base_internal, sim, condition)
            case = build_case(cfg)
            try:
                flat = np.asarray(obs.get("states"), dtype=float).ravel()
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
            entries.append({
                "label": label,
                "condition": condition,
                "int_params": case["int_params"],
                "ext_params": case["ext_params"],
                "sim_params": case["sim_params"],
                "ground_truth": flat,
                "states": states,
                "N": case["N"],
            })
            observations_out.append({
                "label": label, "A": condition["A"], "w0": condition["w0"],
                "psi": condition["psi"], "states": states,
            })

    return {
        "source": source,
        "sim": sim,
        "base_internal": base_internal,
        "true_internal": true_internal,
        "entries": entries,
        "observations": observations_out,
        "N": FIXED_N,
    }


# ``build_case`` fixes N=10; kept as module-level alias for readability.
FIXED_N = int(FIXED["N"])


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

    def optimizer(objective, x0, **kwargs):
        bounds = kwargs.get("bounds")
        max_iter = int(options.get("max_iter", 200))
        max_evals = int(options.get("max_evals", 1000))
        if max_iter < 1 or max_evals < 1:
            raise ValueError("Optimizer limits must be positive.")

        def guarded(x):
            if time.perf_counter() > deadline:
                raise _BudgetExceeded(
                    f"Inference exceeded the {options.get('time_budget_s', 90):g} s time budget."
                )
            x_arr = np.asarray(x, dtype=float)
            stats["nfev"] += 1
            value = objective(x_arr)
            stats["last_x"] = x_arr
            stats["last_loss"] = value
            return value

        def callback(xk, *args):
            if time.perf_counter() > deadline:
                raise _BudgetExceeded(
                    f"Inference exceeded the {options.get('time_budget_s', 90):g} s time budget."
                )
            stats["nit"] += 1
            x_arr = np.asarray(xk, dtype=float)
            # Reuse the last evaluation when the optimizer already evaluated the
            # accepted iterate; otherwise pay one extra evaluation for the live point.
            last_x = stats.get("last_x")
            if last_x is not None and np.allclose(x_arr, last_x, rtol=1e-9, atol=1e-12):
                loss = stats.get("last_loss")
            else:
                loss = guarded(x_arr)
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
            }
            progress_cb(entry)

        if bounds is not None and len(bounds.lb) != len(x0):
            bounds = None

        if method == "lbfgsb":
            lbfgsb_options = {"maxiter": max_iter, "maxfun": max_evals}
            if options.get("eps") is not None:
                lbfgsb_options["eps"] = float(options["eps"])
            res = minimize(
                guarded, x0, method="L-BFGS-B", bounds=bounds, callback=callback,
                options=lbfgsb_options,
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
    sim = target["sim"]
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
        if not (lower <= guess <= upper):
            raise ValueError(f"Parameter {key}: initial guess must lie within bounds.")
        if key == "Sp4" and lower <= 0:
            raise ValueError("Sp4 lower bound must be positive.")
        if key != "Sp4" and lower < 0:
            raise ValueError(f"{key}: lower bound must be >= 0.")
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
        pass_meta.append({"name": name, "params": pkeys, "filter": filter_name, "fixed": fixed})

    opt_in = request.get("optimizer") or {}
    method = str(opt_in.get("method", "lbfgsb"))
    if method == "multistart-lbfgsb":
        base_method = "lbfgsb"
        starts = int(opt_in.get("starts", 3))
        if not (1 <= starts <= MAX_STARTS):
            raise ValueError(f"Multistart count must be between 1 and {MAX_STARTS}.")
    elif method in ("lbfgsb", "nelder-mead", "powell"):
        base_method = method
        starts = 1
    else:
        raise ValueError(f"Unknown optimizer method: {method!r}")
    budget = float(opt_in.get("time_budget_s", 90.0))
    if not math.isfinite(budget) or budget <= 0:
        raise ValueError("Time budget must be > 0.")
    options = {
        "max_iter": int(opt_in.get("max_iter", 200)),
        "max_evals": int(opt_in.get("max_evals", 1000)),
        "time_budget_s": budget,
        # Dynamic trajectories are numerically noisier than static roots; a
        # larger finite-difference step keeps L-BFGS-B gradients meaningful.
        "eps": 1e-4 if sim.get("dynamic") else None,
    }
    seed = int(opt_in.get("seed", 0))
    compute_hessian = bool(request.get("compute_hessian", False))

    deadline = started + budget
    progress_cb = lambda payload: _json_progress(progress, payload)
    messages: List[str] = []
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
            })

    # Parameters held fixed during candidate evaluation come from the assumed
    # background (``base_internal``), never from synthetic ground truth.
    true_internal = target["true_internal"]
    base_full = dict(entries[0]["int_params"])
    base_full.update(base_int)
    background = dict(base_full)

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

        # Later passes inherit parameters inferred by earlier passes; explicit
        # ``fixed_params`` override the background for this pass only.
        gt_for_pass = dict(background)
        gt_for_pass.update(spec.fixed_params)
        initial_map = {k: params_by_key[k]["guess"] for k in pkeys}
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
                # Latin-hypercube-ish stratified samples, one per start.
                sample = rng.uniform(0.0, 1.0, size=len(pkeys))
                vec = lb + sample * (ub - lb)
                start_vectors.append({k: float(vec[i]) for i, k in enumerate(pkeys)})

        remember_progress({"event": "pass_start", "pass_name": pass_name,
                           "param_keys": pkeys, "starts": starts})

        best: Optional[InferenceResult] = None
        best_start = 0
        best_vector: Optional[List[float]] = None
        best_nfev = 0
        for start_idx, start_map in enumerate(start_vectors):
            stats = {"nfev": 0, "nit": 0, "last_x": None, "last_loss": None}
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
                loss_fn=_mse,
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

        hessian = None
        covariance = None
        std_errors = None
        hessian_ok = False
        if compute_hessian and best.converged:
            remember_progress({"event": "hessian", "pass_name": pass_name})
            try:
                hess_engine = InferenceEngine(
                    model_class=FlowModel,
                    ground_truths=gt_list,
                    ext_params_list=ext_list,
                    sim_params_list=sim_list,
                    loss_fn=_mse,
                    optimizer=lambda objective, x0, **kwargs: None,
                    optimizer_kwargs={"bounds": bounds},
                    compute_hessian=False,
                )
                hessian, covariance = hess_engine.hessian_at(
                    np.asarray(best_vector, dtype=float), pkeys, gt_for_pass)
                if covariance is not None and not np.all(np.isfinite(covariance)):
                    hessian = None
                    covariance = None
                elif covariance is not None:
                    diag = np.diag(covariance)
                    if np.any(diag < 0):
                        hessian = None
                        covariance = None
                    else:
                        std_errors = np.sqrt(np.abs(diag))
                if hessian is not None and not np.isfinite(hessian).all():
                    hessian = None
                    covariance = None
                    std_errors = None
                hessian_ok = hessian is not None
            except Exception as exc:  # Hessian is optional; never fail the run for it
                messages.append(f"Pass {pass_name!r}: Hessian computation failed: {exc}")

        result_out = {
            "params": {k: float(v) for k, v in best.params.items()},
            "loss": _finite_or_none(float(best.loss)),
            "converged": bool(best.converged),
            "message": str(best.message),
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
        background.update(result_out["params"])

        # Rows for the results table.
        messages.append(f"Pass {pass_name!r}: {result_out['message']}")
        for key in pkeys:
            inferred = float(best.params[key])
            true_v = true_internal.get(key) if true_internal else None
            if true_v is not None:
                rel = abs(inferred - float(true_v)) / abs(float(true_v)) if float(true_v) != 0 else None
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

        passes_out.append({**meta, "skipped": False, "initial": initial_map,
                           "result": result_out})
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
                loss = _mse(flat_pred, entry["ground_truth"])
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
    inferred_full = dict(base_int)
    inferred_full.update(merged)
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
        obs_pack["initial"] = {
            **(init["pack"] or {}),
            "loss": init["loss"],
        } if init["pack"] is not None else {"loss": None}
        obs_pack["inferred"] = {
            **(inf["pack"] or {}),
            "loss": inf["loss"],
        } if inf["pack"] is not None else {"loss": None}
        observations_out.append(obs_pack)

    # Aggregate MSE at the initial and inferred parameters (mean over cases).
    def _agg_loss(packs):
        vals = [p["loss"] for p in packs]
        if any(v is None for v in vals):
            return None
        return _finite_or_none(sum(vals) / len(vals))

    elapsed = float(time.perf_counter() - started)
    return {
        "ok": True,
        "elapsed_s": elapsed,
        "target": {
            "source": target["source"],
            "sim": sim,
            "base_internal": base_int,
            "true_internal": true_internal,
        },
        "observations": observations_out,
        "passes": passes_out,
        "rows": rows,
        "merged": merged,
        "initial_loss": _agg_loss(initial_pack),
        "inferred_loss": _agg_loss(inferred_pack),
        "loss_history": loss_history,
        "messages": messages,
    }


# ---------------------------------------------------------------------------
# 1D cost landscape (optional analysis)
# ---------------------------------------------------------------------------
def run_landscape(request: dict, param_key: str, n_points: int = 31,
                  reference_internal: Optional[dict] = None,
                  progress: Optional[Callable[[str], None]] = None) -> dict:
    """Sweep one internal parameter, holding the others at ``reference_internal``."""
    started = time.perf_counter()
    if param_key not in MUTABLE_INTERNAL:
        raise ValueError(f"Cannot sweep fixed/unknown parameter {param_key!r}.")
    n_points = int(n_points)
    if not (5 <= n_points <= 81):
        raise ValueError("Landscape sweep needs between 5 and 81 points.")

    target = _prepare_target(request)
    entries = target["entries"]
    base_int = target["base_internal"]
    reference = dict(base_int)
    if reference_internal is not None:
        reference.update(_validate_case_params({**base_int, **reference_internal}))

    setting = None
    for p in request.get("params") or []:
        if str(p.get("key")) == param_key:
            setting = p
            break
    if setting is not None:
        lower, upper = float(setting["lower"]), float(setting["upper"])
    else:
        val = max(float(reference[param_key]), 1e-3)
        lower, upper = (max(1e-5, val / 10.0), val * 10.0)
    if not (math.isfinite(lower) and math.isfinite(upper) and lower < upper):
        raise ValueError("Invalid landscape bounds.")
    if param_key == "Sp4":
        lower = max(lower, 1e-6)
    if lower > 0 and upper / lower >= 10:
        values = np.geomspace(lower, upper, n_points)
    else:
        values = np.linspace(lower, upper, n_points)

    losses: List[Optional[float]] = []
    for value in values:
        internal = dict(reference)
        internal[param_key] = float(value)
        total = 0.0
        valid = True
        for entry in entries:
            int_params = dict(entry["int_params"])
            int_params.update(internal)
            try:
                states = simulate_states(
                    int_params, entry["ext_params"], entry["sim_params"], entry["N"])
                loss = _mse(_flat(states), entry["ground_truth"])
                if not math.isfinite(loss):
                    valid = False
                    break
                total += loss
            except Exception:
                valid = False
                break
        losses.append(_finite_or_none(total / len(entries)) if valid else None)

    return {
        "param": param_key,
        "values": [float(v) for v in values],
        "losses": losses,
        "reference_internal": reference,
        "elapsed_s": float(time.perf_counter() - started),
    }
