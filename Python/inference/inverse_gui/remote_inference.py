"""Subprocess entry point for running inference (cancellable)."""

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
)
from inference.passes import PassSpec
from inference.workflow import workflow_elastic_viscous_general


_OPTIMIZERS = {
    "identity_optimizer": identity_optimizer,
    "basinhopping_optimizer": basinhopping_optimizer,
    "dual_annealing_optimizer": dual_annealing_optimizer,
    "dual_annealing_optimizer_three_pass": dual_annealing_optimizer_three_pass,
}


class InferenceTimeout(Exception):
    pass


def _alarm_handler(signum, frame):
    raise InferenceTimeout("Inference exceeded T_max and was aborted.")


def _make_data_filter(filter_kind):
    """Build a data_filter callable(w0) -> bool from a kind string.

    The workflow invokes the filter with a single w0 value, so the filter
    must accept exactly one argument.
    """
    if filter_kind == "w0_eq_0":
        return lambda w0: w0 == 0.0
    if filter_kind == "w0_gt_0":
        return lambda w0: w0 != 0.0
    if filter_kind == "all":
        return None
    # Unknown kind -> no filtering (use all data)
    return None


def _build_passes(passes_raw):
    """Convert a list of pass dicts (JSON-serialisable) into PassSpec objects."""
    if not passes_raw:
        return None
    passes = []
    for p in passes_raw:
        passes.append(PassSpec(
            name=p.get("name", "Pass"),
            params=list(p.get("params", [])),
            data_filter=_make_data_filter(p.get("data_filter", "all")),
            fixed_params=dict(p.get("fixed_params", {})),
        ))
    return passes


def main():
    try:
        payload = json.loads(sys.stdin.read())
        config = payload["config"]

        optimizer = _OPTIMIZERS.get(config.get("optimizer", "basinhopping_optimizer"),
                                    basinhopping_optimizer)

        passes = _build_passes(config.get("passes", None))
        compute_hessian = bool(config.get("compute_hessian", True))

        captured = io.StringIO()
        timeout = max(0.1, float(config.get("t_sim_max", 300.0)))
        old_handler = None
        if hasattr(signal, "SIGALRM") and hasattr(signal, "setitimer"):
            old_handler = signal.signal(signal.SIGALRM, _alarm_handler)
            signal.setitimer(signal.ITIMER_REAL, timeout * 10)  # generous wall clock
        try:
            with contextlib.redirect_stdout(captured), contextlib.redirect_stderr(captured):
                result = workflow_elastic_viscous_general(
                    int_param_ranges=config.get("int_param_ranges"),
                    ext_param_ranges=config.get("ext_param_ranges"),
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
                )
        except Exception:
            elapsed = 0.0
            raise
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
            "passed": result.get("passed", 0),
            "failed": result.get("failed", 0),
            "log": captured.getvalue(),
        }

        encoded = base64.b64encode(
            pickle.dumps(gui_result, protocol=pickle.HIGHEST_PROTOCOL)
        ).decode("ascii")
        sys.stdout.write("__RESULT__" + encoded + "\n")
        sys.stdout.flush()
        return 0
    except Exception:
        traceback.print_exc(file=sys.stderr)
        sys.stderr.flush()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
