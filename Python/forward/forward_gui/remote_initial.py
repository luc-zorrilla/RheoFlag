"""Subprocess entry point for running a custom initial-position script.

Reads a pickle ``{"script_path": str, "N": int}`` from stdin, executes the
script in isolation and writes a base64-encoded pickle of the canonical
``X_0`` vector prefixed with ``__RESULT__`` to stdout.
"""

import base64
import pickle
import sys
import traceback
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))


def main():
    try:
        payload = pickle.loads(sys.stdin.buffer.read())
        from forward.forward_gui.initial_position import run_initial_script

        result = run_initial_script(payload["script_path"], payload["N"])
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
