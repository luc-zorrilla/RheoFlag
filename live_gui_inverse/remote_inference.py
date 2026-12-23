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

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from rheoflag.inference.optimizers import (
    basinhopping_optimizer,
    dual_annealing_optimizer,
    dual_annealing_optimizer_three_pass,
    identity_optimizer,
)
from rheoflag.inference.workflow import workflow_elastic_viscous_general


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


def main():
    try:
        payload = json.loads(sys.stdin.read())
        config = payload["config"]

        optimizer = _OPTIMIZERS.get(config.get("optimizer", "basinhopping_optimizer"),
                                   basinhopping_optimizer)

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
                    inference_mode=config.get("inference_mode", "single_inference"),
                    elastic_params_list=config.get("elastic_params", ["Sp4"]),
                    viscous_params_list=config.get("viscous_params", ["tau_b"]),
                    optimizer=optimizer,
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
            "inference_mode": result.get("inference_mode"),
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
