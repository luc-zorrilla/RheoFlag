"""Compatibility entry point for isolated custom-script execution."""

import sys
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parent.parent.parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from gui_common.remote_compress import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
