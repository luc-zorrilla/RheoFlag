"""Subprocess entry point for running inference (cancellable).

Reads a JSON ``{"config": {...}}`` request from stdin. Writes line-framed
progress messages (``__PROGRESS__``) and one final ``__RESULT__`` frame with a
base64-encoded pickle result.
"""

import base64
import contextlib
import io
import json
import pickle
import signal
import sys
import time
import traceback
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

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
from inference.workflow import workflow_elastic_viscous_general

_REAL_STDOUT = sys.stdout
_REAL_STDERR = sys.stderr


def _emit_progress(text) -> None:
    msg = " ".join(str(text).splitlines()).strip()
    if not msg:
        return
    _REAL_STDOUT.write("__PROGRESS__" + msg + "\n")
    _REAL_STDOUT.flush()


def _emit_result(obj) -> None:
    encoded = base64.b64encode(
        pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    ).decode("ascii")
    _REAL_STDOUT.write("__RESULT__" + encoded + "\n")
    _REAL_STDOUT.flush()


def _emit_live(obj) -> None:
    try:
        encoded = base64.b64encode(
            pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
        ).decode("ascii")
    except Exception:
        return
    _REAL_STDOUT.write("__LIVE__" + encoded + "\n")
    _REAL_STDOUT.flush()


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


class InferenceTimeout(Exception):
    pass


def _alarm_handler(signum, frame):
    raise InferenceTimeout("Inference exceeded its wall-clock limit and was aborted.")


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
    n_ext = _mode_count(
        ext_mode, config.get("ext_param_ranges"), config.get("ext_param_rows")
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


def main():
    try:
        payload = json.loads(sys.stdin.read())
        config = payload["config"]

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

        n_int_tasks = max(1, _approx_tasks(int_ranges, {}))
        n_conditions = _approx_batch_conditions(config)
        n_tasks = max(1, n_int_tasks * n_conditions)
        n_passes = max(1, len(passes) if passes is not None else 2)
        # Outer safety net only; cancellation kills the process. Per-simulation
        # limits are enforced inside the model via sim_params["T_sim_max"].
        timeout = max(60.0, t_sim_max * n_tasks * n_passes * 2.0)

        live_states = {
            "evaluation": {"last": 0.0, "count": 0},
            "trajectory": {"last": 0.0, "count": 0},
        }

        def emit_live_throttled(event):
            payload = dict(event or {})
            state = live_states.get(payload.get("type"))
            if state is not None:
                state["count"] += 1
                now = time.monotonic()
                if (
                    state["count"] > 1
                    and now - state["last"] < 0.05
                ):
                    return
                state["last"] = now
            _emit_live(payload)

        captured = io.StringIO()
        old_handler = None
        if hasattr(signal, "SIGALRM") and hasattr(signal, "setitimer"):
            old_handler = signal.signal(signal.SIGALRM, _alarm_handler)
            signal.setitimer(signal.ITIMER_REAL, timeout)
        try:
            _emit_progress("Starting inference request...")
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
                    checkpoint_str=config.get("checkpoint_str", "./checkpoints_inverse"),
                    initial_guess=initial_guess,
                    base_int_params=base_int,
                    base_ext_params=base_ext,
                    initial_kind=initial_kind,
                    force_dynamic=force_dynamic,
                    sim_time_params=sim_time_params,
                    t_sim_max=t_sim_max,
                    progress_callback=_emit_progress,
                    live_callback=emit_live_throttled,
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

        # Compact result for the GUI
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
        _emit_progress(
            f"Inference finished: passed {gui_result['passed']}, "
            f"failed {gui_result['failed']}."
        )
        _emit_result(gui_result)
        return 0
    except Exception:
        traceback.print_exc(file=_REAL_STDERR)
        _REAL_STDERR.flush()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
