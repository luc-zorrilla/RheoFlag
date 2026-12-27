"""Qt-free subprocess backends for the viscoelastic-filament plugin.

Generic remote workers resolve ``module:callable`` entries; these functions
keep the legacy timeout, capture and progress semantics while accepting plain
JSON-compatible payloads.
"""

from __future__ import annotations

import contextlib
import io
import math
import signal
import time
import traceback
from typing import Any, Callable, Dict

import numpy as np

from inference.optimizers import (
    basinhopping_optimizer,
    dual_annealing_optimizer,
    dual_annealing_optimizer_three_pass,
    identity_optimizer,
    lbfgsb_optimizer,
    nelder_mead_optimizer,
    powell_optimizer,
    slsqp_optimizer,
)
from inference.passes import PassSpec
from inference.loss_scan import compute_loss_scan
from inference.workflow import workflow_elastic_viscous_general


_OPTIMIZERS = {
    "identity_optimizer": identity_optimizer,
    "basinhopping_optimizer": basinhopping_optimizer,
    "dual_annealing_optimizer": dual_annealing_optimizer,
    "dual_annealing_optimizer_three_pass": dual_annealing_optimizer_three_pass,
    "lbfgsb_optimizer": lbfgsb_optimizer,
    "nelder_mead_optimizer": nelder_mead_optimizer,
    "powell_optimizer": powell_optimizer,
    "slsqp_optimizer": slsqp_optimizer,
}


class SimulationTimeout(Exception):
    pass


class InferenceTimeout(Exception):
    pass


def _alarm_handler(signum, frame):
    raise SimulationTimeout("Simulation exceeded T_sim_max and was aborted.")


def _inference_alarm_handler(signum, frame):
    raise InferenceTimeout("Inference exceeded its wall-clock limit and was aborted.")


def _run_with_timeout(params, initial_kind, initial_position=None):
    """Enforce T_sim_max as a wall-clock limit, including for root solves."""
    from model_plugins.filament.adapter import default_adapter

    timeout = max(1e-12, float(params.get("T_sim_max", 20.0)))
    started = time.perf_counter()
    old_handler = None
    if hasattr(signal, "SIGALRM") and hasattr(signal, "setitimer"):
        old_handler = signal.signal(signal.SIGALRM, _alarm_handler)
        signal.setitimer(signal.ITIMER_REAL, timeout)
    try:
        return default_adapter().simulate(
            params, initial_kind, initial_position=initial_position
        )
    except Exception:
        elapsed = time.perf_counter() - started
        if elapsed >= timeout and hasattr(signal, "SIGALRM"):
            raise SimulationTimeout(
                "Simulation exceeded T_sim_max and was aborted."
            ) from None
        raise
    finally:
        if hasattr(signal, "SIGALRM") and hasattr(signal, "setitimer"):
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            if old_handler is not None:
                signal.signal(signal.SIGALRM, old_handler)


def run_forward(payload: dict, progress: Callable[[str], None] | None = None):
    """Backend entry point for a forward simulation request."""
    params = dict(payload["params"])
    initial_kind = payload.get("initial_kind", "Proximal bend")
    raw_initial = payload.get("initial_position", payload.get("initial_state"))
    if raw_initial is not None:
        initial_position = np.asarray(raw_initial, dtype=float).ravel()
    else:
        initial_position = None

    captured = io.StringIO()
    with contextlib.redirect_stdout(captured), contextlib.redirect_stderr(captured):
        result = _run_with_timeout(
            params, initial_kind, initial_position=initial_position
        )
    try:
        result.verbose = captured.getvalue().strip()
    except Exception:
        pass
    return result


def _make_data_filter(filter_kind):
    """Build a data_filter from a kind string while preserving callables.

    ``w0_min`` stays a named filter so :func:`inference.passes.run_passes`
    can resolve it against the minimum selected ``w0`` in the dataset.
    """
    if callable(filter_kind) or filter_kind is None:
        return filter_kind
    if filter_kind == "w0_min":
        return "w0_min"
    if filter_kind == "w0_eq_0":
        return lambda w0: abs(float(w0)) <= 1e-12
    if filter_kind == "w0_gt_0":
        return lambda w0: float(w0) > 1e-12
    if filter_kind == "all":
        return None
    raise ValueError(f"Unknown data_filter kind: {filter_kind!r}")


def _build_passes(passes_raw):
    """Convert a list of pass dicts (JSON-serialisable) into PassSpec objects."""
    if passes_raw is None:
        return None
    if not isinstance(passes_raw, list):
        raise ValueError("'passes' must be a list.")
    if not passes_raw:
        raise ValueError("At least one inference pass is required.")

    passes = []
    for idx, p in enumerate(passes_raw):
        if not isinstance(p, dict):
            raise ValueError(f"Pass {idx + 1} must be a dict.")
        name = str(p.get("name") or f"Pass {idx + 1}")
        params = [str(x).strip() for x in p.get("params", []) if str(x).strip()]
        if not params:
            raise ValueError(f"Pass '{name}' has no parameters to infer.")
        fixed = p.get("fixed_params", {})
        if fixed is None:
            fixed = {}
        if not isinstance(fixed, dict):
            raise ValueError(f"Pass '{name}' fixed_params must be a dict.")
        fixed_clean = {}
        for key, value in fixed.items():
            try:
                fixed_clean[str(key)] = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Pass '{name}' fixed parameter {key!r} must be numeric."
                ) from exc
        raw_guess = p.get("initial_guess", {})
        if raw_guess is None:
            raw_guess = {}
        if not isinstance(raw_guess, dict):
            raise ValueError(
                f"Pass '{name}' initial_guess must be a dict."
            )
        guess_clean = {}
        for key, value in raw_guess.items():
            try:
                guess_clean[str(key)] = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Pass '{name}' initial guess for {key!r} must be numeric."
                ) from exc
        passes.append(PassSpec(
            name=name,
            params=params,
            data_filter=_make_data_filter(p.get("data_filter", "all")),
            fixed_params=fixed_clean,
            initial_guess=guess_clean,
            pass_index=idx + 1,
        ))
    return passes


def _approx_tasks(int_ranges, ext_ranges):
    n = 1
    for values in (int_ranges or {}).values():
        n *= max(1, len(values) if isinstance(values, (list, tuple)) else 1)
    for values in (ext_ranges or {}).values():
        n *= max(1, len(values) if isinstance(values, (list, tuple)) else 1)
    return n


def _approx_batch_conditions(config):
    """Estimate the number of resolved batch conditions for timeout sizing."""
    def _mode_count(mode, ranges, rows):
        if str(mode or "product").strip().lower() in (
            "rows", "row", "explicit", "explicit_rows",
        ):
            return max(1, len(rows or []))
        n = 1
        for values in (ranges or {}).values():
            n *= max(
                1,
                len(values) if isinstance(values, (list, tuple)) else 1,
            )
        return max(1, n)

    ext_mode = config.get("ext_batch_mode", "product")
    if config.get("ext_batch_mode") is None and config.get("ext_param_rows") and not config.get("ext_param_ranges"):
        ext_mode = "rows"
    ext_ranges = config.get("ext_param_ranges")
    if ext_ranges is None and config.get("ext_batch_mode") is None:
        ext_ranges = config.get("ext_param_ranges", None)
    n_ext = _mode_count(
        ext_mode, ext_ranges, config.get("ext_param_rows")
    )
    sim_mode = config.get("sim_batch_mode", "product")
    if config.get("sim_batch_mode") is None and config.get("sim_param_rows") and not config.get("sim_param_ranges"):
        sim_mode = "rows"
    n_sim = _mode_count(
        sim_mode, config.get("sim_param_ranges"), config.get("sim_param_rows")
    )
    combine = str(config.get("combine_mode", "one_to_one") or "").strip().lower()
    if combine in (
        "cross_product", "cross", "crossproduct", "product", "cartesian",
        "cartesian_product",
    ):
        return n_ext * n_sim
    return max(n_ext, n_sim)


def run_inference(
    config: dict,
    progress: Callable[[str], None] | None = None,
    live: Callable[[dict], None] | None = None,
) -> dict:
    """Backend entry point for one cancellable inverse workflow run."""
    config = dict(config)
    optimizer = _OPTIMIZERS.get(
        config.get("optimizer", "basinhopping_optimizer"),
        basinhopping_optimizer,
    )
    passes = _build_passes(config.get("passes", None))
    compute_hessian = bool(config.get("compute_hessian", True))

    int_ranges = config.get("int_param_ranges", None)
    ext_ranges = config.get("ext_param_ranges", None)
    base_int = config.get("base_int_params", None)
    base_ext = config.get("base_ext_params", None)
    initial_kind = config.get("initial_kind", "Straight")
    force_dynamic = bool(config.get("dynamic", False))
    sim_time_params = config.get("sim_time_params", None)
    t_sim_max = float(config.get("t_sim_max", 300.0))
    initial_guess = config.get("initial_guess", None)

    def emit(text):
        if progress is not None:
            progress(text)

    live_states = {
        "evaluation": {"last": 0.0, "count": 0},
        "trajectory": {"last": 0.0, "count": 0},
    }

    def emit_live(event):
        if live is None:
            return
        try:
            payload = dict(event or {})
            kind = payload.get("type")
            state = live_states.get(kind)
            if state is not None:
                state["count"] += 1
                now = time.monotonic()
                if (
                    state["count"] > 1
                    and now - state["last"] < 0.05
                ):
                    return
                state["last"] = now
            live(payload)
        except Exception:
            pass

    n_int_tasks = max(1, _approx_tasks(int_ranges, {}))
    n_conditions = _approx_batch_conditions(config)
    n_tasks = max(1, n_int_tasks * n_conditions)
    n_passes = max(1, len(passes) if passes is not None else 2)
    timeout = max(60.0, t_sim_max * n_tasks * n_passes * 2.0)

    captured = io.StringIO()
    old_handler = None
    if hasattr(signal, "SIGALRM") and hasattr(signal, "setitimer"):
        old_handler = signal.signal(signal.SIGALRM, _inference_alarm_handler)
        signal.setitimer(signal.ITIMER_REAL, timeout)
    try:
        emit("Starting inference request...")
        with contextlib.redirect_stdout(captured), contextlib.redirect_stderr(captured):
            result = workflow_elastic_viscous_general(
                int_param_ranges=int_ranges,
                ext_param_ranges=ext_ranges,
                elastic_params_list=config.get("elastic_params", ["Sp4"]),
                viscous_params_list=config.get("viscous_params", ["tau_b"]),
                passes=passes,
                optimizer=optimizer,
                optimizer_kwargs=config.get("optimizer_kwargs", None),
                compute_hessian=compute_hessian,
                n_jobs_per_pass=config.get("n_jobs_per_pass", -1),
                n_jobs_simulation=config.get("n_jobs_simulation", 1),
                n_jobs_inference=config.get("n_jobs_inference", 1),
                checkpoint_str=config.get(
                    "checkpoint_str", "./checkpoints_inverse"
                ),
                initial_guess=initial_guess,
                base_int_params=base_int,
                base_ext_params=base_ext,
                initial_kind=initial_kind,
                force_dynamic=force_dynamic,
                sim_time_params=sim_time_params,
                t_sim_max=t_sim_max,
                progress_callback=emit,
                live_callback=emit_live,
                ext_batch_mode=config.get("ext_batch_mode", None),
                ext_param_rows=config.get("ext_param_rows", None),
                sim_batch_mode=config.get("sim_batch_mode", None),
                sim_param_ranges=config.get("sim_param_ranges", None),
                sim_param_rows=config.get("sim_param_rows", None),
                combine_mode=config.get("combine_mode", None),
            )
    finally:
        if hasattr(signal, "SIGALRM") and hasattr(signal, "setitimer"):
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            if old_handler is not None:
                signal.signal(signal.SIGALRM, old_handler)

    gui_result = {
        "results_summary": result.get("results_summary", []),
        "int_param_ranges": result.get("int_param_ranges"),
        "ext_param_ranges": result.get("ext_param_ranges"),
        "inference_mode": "single_inference",
        "n_conditions": result.get("n_conditions"),
        "passed": result.get("passed", 0),
        "failed": result.get("failed", 0),
        "log": captured.getvalue(),
    }
    emit(
        f"Inference finished: passed {gui_result['passed']}, "
        f"failed {gui_result['failed']}."
    )
    return gui_result


def run_loss_scan(
    config: dict,
    progress: Callable[[str], None] | None = None,
) -> dict:
    """Backend entry point for a ground-truth functional loss scan."""
    config = dict(config or {})

    def emit(text):
        if progress is not None:
            progress(str(text))

    captured = io.StringIO()
    with contextlib.redirect_stdout(captured), contextlib.redirect_stderr(captured):
        result = compute_loss_scan(config, progress_callback=emit)
    try:
        result["log"] = captured.getvalue()
    except Exception:
        pass
    emit(
        f"Loss scan finished: {result.get('points', 0)} point(s) for "
        f"{result.get('param', '')}."
    )
    return result


def _snapshot_simulation_params(payload: dict):
    """Translate an inverse-view snapshot payload into forward parameters."""
    from forward.forward_gui.schema import (
        DEFAULT_DYNAMIC_SOLVER,
        DEFAULT_STATIC_SOLVER,
        DYNAMIC_SOLVER_METHODS,
        STATIC_SOLVER_METHODS,
    )
    from model_plugins.filament.adapter import default_adapter

    adapter = default_adapter()
    raw_int = payload.get("int_params")
    if raw_int is None:
        raw_int = {}
    if not isinstance(raw_int, dict):
        raise ValueError("Snapshot int_params must be a dict.")
    initial_kind = str(payload.get("initial_kind") or "Default")
    built_int = adapter.build_int_params(raw_int, initial_kind=initial_kind)

    raw_ext = payload.get("ext_params")
    if raw_ext is None:
        raw_ext = {}
    if not isinstance(raw_ext, dict):
        raise ValueError("Snapshot ext_params must be a dict.")
    ext = adapter.build_ext_params(raw_ext)

    raw_sim = payload.get("sim_params")
    if raw_sim is None:
        raw_sim = {}
    if not isinstance(raw_sim, dict):
        raise ValueError("Snapshot sim_params must be a dict.")
    sim = adapter.build_sim_params(raw_sim)
    raw_t_eval = sim.get("T_eval")
    if raw_t_eval is None:
        t_eval = np.asarray([], dtype=float)
    else:
        t_eval = np.asarray(raw_t_eval, dtype=float).ravel()
    span = sim.get("T_span")
    if span is None:
        if t_eval.size >= 2:
            span = (float(t_eval[0]), float(t_eval[-1]))
        else:
            span = (0.0, 0.0)
    else:
        try:
            span_items = list(span)
            span = (float(span_items[0]), float(span_items[1]))
        except Exception as exc:
            raise ValueError("Snapshot T_span must have two numeric values.") from exc

    w0 = float(ext.get("w0", 0.0))
    dynamic_override = payload.get("dynamic")
    if dynamic_override is None:
        dynamic = bool(w0 > 0.0 and t_eval.size > 1)
    else:
        dynamic = bool(dynamic_override)
    raw_method = str(sim.get("method") or "")
    if dynamic:
        method = (
            raw_method if raw_method in DYNAMIC_SOLVER_METHODS
            else DEFAULT_DYNAMIC_SOLVER
        )
        if t_eval.size >= 2:
            t_min, t_max = float(t_eval[0]), float(t_eval[-1])
            n_t = int(t_eval.size)
        else:
            t_min, t_max = span
            try:
                n_t = int(round(float(payload.get("N_T", 2))))
            except (TypeError, ValueError):
                n_t = 2
            if t_max <= t_min:
                t_max = t_min + 1.0
            n_t = max(2, n_t)
    else:
        method = (
            raw_method if raw_method in STATIC_SOLVER_METHODS
            else DEFAULT_STATIC_SOLVER
        )
        t_min = 0.0
        t_max = 0.0
        n_t = 1

    params = {
        "N": int(built_int.get("N", 10)),
        "Sp4": float(built_int.get("Sp4", 1.0)),
        "k0": float(built_int.get("k0", 1e13)),
        "Beta": float(built_int.get("Beta", 0.0)),
        "tau_b": float(built_int.get("tau_b", 0.0)),
        "tau_s": float(built_int.get("tau_s", 0.0)),
        "gamma": float(built_int.get("gamma", 2.0)),
        "A": float(ext.get("A", 1e-6)),
        "w0": w0,
        "psi": float(ext.get("psi", np.pi / 2.0)),
        "dynamic": dynamic,
        "solver_method": method,
        "N_T": n_t,
        "T_min": t_min,
        "T_max": t_max,
        "T_sim_max": float(sim.get("T_sim_max", 20.0)),
    }
    return params, initial_kind, built_int


def _run_snapshot_single(payload: dict):
    params, initial_kind, built_int = _snapshot_simulation_params(payload)
    initial_position = built_int.get("X_0")
    captured = io.StringIO()
    with contextlib.redirect_stdout(captured), contextlib.redirect_stderr(captured):
        trace = _run_with_timeout(
            params, initial_kind, initial_position=initial_position
        )
    try:
        trace.verbose = captured.getvalue().strip()
    except Exception:
        pass
    return trace


def run_snapshot(
    payload: dict,
    progress: Callable[[str], None] | None = None,
):
    """Qt-free backend entry for inverse-view filament snapshot simulations.

    A payload with ``jobs`` runs each snapshot request in order and returns a
    list whose entries are either traces or ``{"error": ...}`` dicts so one
    failed trace does not discard the others. A plain payload returns one
    trace.
    """
    payload = dict(payload or {})

    def emit(text):
        if progress is not None:
            progress(str(text))

    jobs = payload.get("jobs")
    if jobs is not None:
        if not isinstance(jobs, list):
            raise ValueError("Snapshot jobs must be a list.")
        results = []
        total = len(jobs)
        for index, job in enumerate(jobs, start=1):
            if not isinstance(job, dict):
                results.append({
                    "error": "Snapshot job must be a dict.",
                })
                continue
            label = str(job.get("label") or job.get("job_id") or index)
            emit(f"Snapshot simulation {index}/{total}: {label}")
            try:
                results.append(_run_snapshot_single(job))
            except Exception as exc:
                results.append({
                    "error": f"{type(exc).__name__}: {exc}",
                    "job_id": job.get("job_id"),
                })
        emit(f"Snapshot batch finished: {total} job(s).")
        return results
    try:
        return _run_snapshot_single(payload)
    except Exception as exc:
        return {
            "error": f"{type(exc).__name__}: {exc}",
            "job_id": payload.get("job_id"),
        }


__all__ = [
    "SimulationTimeout",
    "InferenceTimeout",
    "run_forward",
    "run_inference",
    "run_loss_scan",
    "run_snapshot",
]
