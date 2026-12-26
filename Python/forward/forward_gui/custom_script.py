"""Compatibility wrappers for shared custom-script helpers."""

from pathlib import Path

from gui_common.custom_script import (  # noqa: F401
    DEFAULT_SCRIPT_TIMEOUT_S,
    MAX_LABEL_CHARS,
    MAX_POINTS,
    MAX_SERIES,
    _PALETTE,
    load_compress_entry,
    load_compress_function,
    run_compression,
    run_compression_isolated,
    run_compression_isolated_with_metadata,
)


def default_script_path() -> str:
    return str(
        Path(__file__).resolve().parent / "examples" / "tip_compression.py"
    )
