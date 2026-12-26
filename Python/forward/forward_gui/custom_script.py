"""Loader and result normaliser for user-provided compression/transformation scripts."""

import base64
import importlib.util
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np

from .script_registry import extract_module_metadata


_PALETTE = [
    "#6cb6ff", "#ffb86c", "#7ee787", "#ff7b8a",
    "#c4a7f5", "#f78fb3", "#5ed6e6", "#f7d774",
]
MAX_SERIES = 64
MAX_POINTS = 200_000
MAX_LABEL_CHARS = 300
DEFAULT_SCRIPT_TIMEOUT_S = 10.0


def default_script_path() -> str:
    return str(
        Path(__file__).resolve().parent / "examples" / "tip_compression.py"
    )


def load_compress_entry(script_path):
    """Load the user module and return ``(function, metadata)``."""
    path = Path(script_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Compression script not found: {path}")
    spec = importlib.util.spec_from_file_location("live_gui_user_compress", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load script: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fn = getattr(module, "compress", None)
    if not callable(fn):
        # Transformation scripts may name their entry point transform(trace).
        fn = getattr(module, "transform", None)
    if not callable(fn):
        raise AttributeError(
            f"Script {path} must define a callable function named "
            "compress(trace) or transform(trace)."
        )
    return fn, extract_module_metadata(module)


def load_compress_function(script_path):
    fn, _metadata = load_compress_entry(script_path)
    return fn


def _normalise_series(raw_series, default_x, trace):
    if isinstance(raw_series, dict):
        raw_series = [
            {"label": key, "y": value} for key, value in raw_series.items()
        ]
    if not isinstance(raw_series, (list, tuple)):
        raise ValueError("'series' must be a list or dict of series definitions.")
    if len(raw_series) > MAX_SERIES:
        raise ValueError(f"Too many series returned (max {MAX_SERIES}).")

    normalised = []
    for idx, entry in enumerate(raw_series):
        if not isinstance(entry, dict):
            raise ValueError("Each series must be a dict with at least 'y'.")
        if "y" not in entry:
            raise ValueError("Each series dict must contain 'y'.")
        y = np.asarray(entry["y"], dtype=float)
        if y.ndim != 1:
            raise ValueError("Series 'y' arrays must be one-dimensional.")
        if y.size > MAX_POINTS:
            raise ValueError(
                f"Series 'y' is too large ({y.size} points; max {MAX_POINTS})."
            )
        x = np.asarray(entry.get("x", default_x), dtype=float)
        if x.ndim != 1 or len(x) != len(y):
            raise ValueError("Each series needs 'x' with the same length as 'y'.")
        label = str(entry.get("label", entry.get("name", f"series {idx + 1}")))
        normalised.append({
            "label": label[:MAX_LABEL_CHARS],
            "x": x,
            "y": y,
            "color": str(entry.get("color", _PALETTE[idx % len(_PALETTE)])),
            "symbol": entry.get("symbol", "o"),
        })
    if not normalised:
        raise ValueError("Compression function returned no series.")
    return normalised


def run_compression(fn, trace) -> dict:
    """Call a user compression/transformation function and normalise output.

    The function may either compress the trajectory (e.g. select the tip) or
    transform it (e.g. spatial Fourier transform, autocorrelation). The same
    interface works for static traces with a single snapshot.

    Accepted return values:
      - dict with optional 'title', 'xlabel', 'ylabel', 'x',
        and 'series' (list of dicts with 'y', optional 'x', 'label', 'color')
      - 1D or 2D numpy array / sequence (plotted against trace.time)

    Labels, titles and axis names are rendered as Markdown/LaTeX by the GUI,
    so they may contain e.g. ``$t$`` or ``$|\\hat{z}_k|$``.
    """
    raw = fn(trace)
    default_x = trace.time
    if isinstance(raw, dict):
        title = str(raw.get("title", "Custom compressed output"))
        xlabel = str(raw.get("xlabel", "$t$"))
        ylabel = str(raw.get("ylabel", "value"))
        if "series" not in raw:
            raise ValueError("Dict returned by compress() must contain 'series'.")
        series = _normalise_series(raw["series"], raw.get("x", default_x), trace)
    else:
        array = np.asarray(raw, dtype=float)
        if array.ndim == 1:
            array = array[:, None]
        if array.ndim != 2:
            raise ValueError(
                "compress() must return a dict or a 1D/2D array of values."
            )
        series = _normalise_series(
            [{"label": f"series {i + 1}", "y": array[:, i]}
             for i in range(array.shape[1])],
            default_x,
            trace,
        )
        title = "Custom compressed output"
        xlabel = r"$t$"
        ylabel = "value"

    return {
        "title": title,
        "xlabel": xlabel,
        "ylabel": ylabel,
        "series": series,
    }


def run_compression_isolated_with_metadata(
    script_path,
    trace=None,
    timeout_s: float = DEFAULT_SCRIPT_TIMEOUT_S,
) -> tuple[dict | None, dict]:
    """Execute a script in a child process and return ``(result, metadata)``.

    When ``trace`` is ``None`` the script is only imported/probed for its
    metadata; no transformation is evaluated.
    """
    child = Path(__file__).resolve().parent / "remote_compress.py"
    payload = pickle.dumps(
        {"script_path": str(script_path), "trace": trace},
        protocol=pickle.HIGHEST_PROTOCOL,
    )
    try:
        completed = subprocess.run(
            [sys.executable, "-u", str(child)],
            input=payload,
            capture_output=True,
            timeout=float(timeout_s),
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError(
            f"Custom script timed out after {float(timeout_s):.1f} s."
        ) from exc
    stdout = completed.stdout.decode("utf-8", errors="replace")
    stderr = completed.stderr.decode("utf-8", errors="replace")
    for line in stdout.splitlines():
        if line.startswith("__RESULT__"):
            try:
                envelope = pickle.loads(
                    base64.b64decode(line[len("__RESULT__"):])
                )
            except Exception as exc:
                raise RuntimeError(
                    f"Could not decode custom script result: {exc}"
                ) from exc
            if (
                isinstance(envelope, dict)
                and "result" in envelope
                and "metadata" in envelope
            ):
                return envelope["result"], envelope["metadata"]
            return envelope, {"name": None, "save": False}
    detail = stderr.strip().splitlines()[-1] if stderr.strip() else ""
    if completed.returncode != 0:
        raise RuntimeError(detail or f"Custom script exited with code {completed.returncode}.")
    raise RuntimeError("Custom script produced no result.")


def run_compression_isolated(
    script_path,
    trace,
    timeout_s: float = DEFAULT_SCRIPT_TIMEOUT_S,
) -> dict:
    """Execute a custom script in a child process so it cannot freeze/crash the GUI."""
    result, _metadata = run_compression_isolated_with_metadata(
        script_path, trace, timeout_s=timeout_s
    )
    return result
