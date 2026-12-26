"""Generic subprocess runner for model backend entry points.

Usage from the controller::

    python -u gui_common/remote_worker.py module.path:callable

The JSON payload is read from stdin. Progress lines are written as
``__PROGRESS__`` frames and the final object as a base64-pickled ``__RESULT__``
frame, matching the framed protocol understood by
:class:`gui_common.workers.FramedSubprocessController`.
"""

from __future__ import annotations

import base64
import importlib
import inspect
import json
import pickle
import sys
import traceback
from pathlib import Path

# Make sure the project Python root is importable when this file is executed
# as a script (sys.path[0] is gui_common, not the project root).
CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))


def load_entry(entry: str):
    """Resolve a ``module:callable`` (dotted attribute allowed) string."""
    text = str(entry or "").strip()
    if ":" not in text:
        raise ValueError(
            f"Backend entry must look like 'module:callable', got {entry!r}."
        )
    module_name, attr_path = text.split(":", 1)
    module = importlib.import_module(module_name.strip())
    obj = module
    for part in attr_path.strip().split("."):
        obj = getattr(obj, part)
    if not callable(obj):
        raise TypeError(f"Backend entry {entry!r} is not callable.")
    return obj


def _accepts_keyword(fn, name: str) -> bool:
    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in signature.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == name:
            return True
    return False


def _accepts_progress(fn) -> bool:
    return _accepts_keyword(fn, "progress")


def _accepts_live(fn) -> bool:
    return _accepts_keyword(fn, "live")


def main_for_entry(entry: str) -> int:
    real_stdout = sys.stdout
    real_stderr = sys.stderr

    def _emit_progress(text) -> None:
        msg = " ".join(str(text).splitlines()).strip()
        if not msg:
            return
        real_stdout.write("__PROGRESS__" + msg + "\n")
        real_stdout.flush()

    def _emit_result(obj) -> None:
        encoded = base64.b64encode(
            pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
        ).decode("ascii")
        real_stdout.write("__RESULT__" + encoded + "\n")
        real_stdout.flush()

    def _emit_live(obj) -> None:
        encoded = base64.b64encode(
            pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
        ).decode("ascii")
        real_stdout.write("__LIVE__" + encoded + "\n")
        real_stdout.flush()

    try:
        payload = json.loads(sys.stdin.read())
        fn = load_entry(entry)
        kwargs = {}
        if _accepts_progress(fn):
            kwargs["progress"] = _emit_progress
        if _accepts_live(fn):
            kwargs["live"] = _emit_live
        result = fn(payload, **kwargs)
        _emit_result(result)
        return 0
    except Exception:
        traceback.print_exc(file=real_stderr)
        real_stderr.flush()
        return 1


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        sys.stderr.write(
            "Usage: python -m gui_common.remote_worker module:callable\n"
        )
        return 2
    return main_for_entry(args[0])


if __name__ == "__main__":
    raise SystemExit(main())
