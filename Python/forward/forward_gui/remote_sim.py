"""Subprocess entry point used by the GUI to run a cancellable simulation.

Reads JSON {params, initial_kind, initial_position} from stdin. Writes a
single line beginning with __RESULT__ containing base64-encoded pickle data
for SimulatedTrace.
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

import numpy as np

# Make sure the Python folder is importable when executed as a script.
CODE_DIR = Path(__file__).resolve().parent.parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from forward.forward_gui.simulator import run_simulation


class SimulationTimeout(Exception):
    pass


def _alarm_handler(signum, frame):
    raise SimulationTimeout("Simulation exceeded T_sim_max and was aborted.")


def _run_with_timeout(params, initial_kind, initial_position=None):
    """Enforce T_sim_max as a wall-clock limit, including for root solves."""
    timeout = max(1e-12, float(params.get("T_sim_max", 20.0)))
    started = time.perf_counter()
    old_handler = None
    if hasattr(signal, "SIGALRM") and hasattr(signal, "setitimer"):
        old_handler = signal.signal(signal.SIGALRM, _alarm_handler)
        signal.setitimer(signal.ITIMER_REAL, timeout)
    try:
        return run_simulation(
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


def main():
    try:
        payload = json.loads(sys.stdin.read())
        params = payload["params"]
        initial_kind = payload.get("initial_kind", "Proximal bend")
        raw_initial = payload.get("initial_position")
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

        encoded = base64.b64encode(
            pickle.dumps(result, protocol=pickle.HIGHEST_PROTOCOL)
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
