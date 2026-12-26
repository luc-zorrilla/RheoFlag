"""Persistent custom-script helpers for the forward GUI.

Scripts can opt into being copied into the project for use across restarts by
defining both ``SCRIPT_NAME`` (a non-empty string) and ``SCRIPT_SAVE = True``.
Otherwise loaded scripts stay only in the running session.
"""

from __future__ import annotations

import ast
import re
import shutil
from pathlib import Path


_SAVED_ROOT = Path(__file__).resolve().parent / "saved_scripts"
_KINDS = ("transformations", "initial_positions")


def extract_module_metadata(module) -> dict:
    """Read the optional script metadata from an imported user module."""
    raw_name = getattr(module, "SCRIPT_NAME", None)
    name = None
    if isinstance(raw_name, str):
        cleaned = raw_name.strip()
        if cleaned:
            name = cleaned
    raw_save = getattr(module, "SCRIPT_SAVE", False)
    save = raw_save is True
    return {"name": name, "save": save}


def _safe_stem(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name).strip()).strip("._")
    return cleaned or "local_script"


def scripts_dir(kind: str) -> Path:
    if kind not in _KINDS:
        raise ValueError(f"Unknown saved-script kind: {kind!r}")
    return _SAVED_ROOT / kind


def destination_for_script(kind: str, name: str) -> Path:
    return scripts_dir(kind) / f"{_safe_stem(name)}.py"


def copy_script_to_project(
    source_path, kind: str, name: str, overwrite: bool = False
) -> Path:
    """Copy a user script into the project-owned persistent directory."""
    source = Path(source_path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Script not found: {source}")
    destination = destination_for_script(kind, name)
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        if source == destination.resolve():
            return destination
    except OSError:
        pass
    if destination.exists() and not overwrite:
        raise FileExistsError(str(destination))
    shutil.copy2(source, destination)
    return destination


def _static_metadata(path: Path) -> dict:
    """Safely read literal top-level metadata without executing the script."""
    meta = {"name": None, "save": False}
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except Exception:
        return meta
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets = node.targets
            value_node = node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets = [node.target]
            value_node = node.value
        else:
            continue
        for target in targets:
            if not isinstance(target, ast.Name):
                continue
            if target.id == "SCRIPT_NAME":
                try:
                    value = ast.literal_eval(value_node)
                except Exception:
                    value = None
                if isinstance(value, str) and value.strip():
                    meta["name"] = value.strip()
            elif target.id == "SCRIPT_SAVE":
                try:
                    value = ast.literal_eval(value_node)
                except Exception:
                    value = False
                meta["save"] = value is True
    return meta


def discover_saved_scripts(kind: str) -> list[dict]:
    """Return saved scripts for a category, in stable display order."""
    directory = scripts_dir(kind)
    if not directory.is_dir():
        return []
    entries = []
    for path in sorted(directory.glob("*.py")):
        meta = _static_metadata(path)
        label = meta["name"] or "Local Script"
        if not label:
            continue
        entries.append({"name": label, "path": str(path)})
    return entries


def read_static_metadata(path) -> dict:
    """Read literal SCRIPT_NAME/SCRIPT_SAVE metadata without running code."""
    return _static_metadata(Path(path).expanduser())


def reference_value(reference) -> str | None:
    """Extract a name or path from a preset script reference."""
    if isinstance(reference, dict):
        reference = reference.get("path") or reference.get("name")
    if reference is None:
        return None
    text = str(reference).strip()
    return text or None


def resolve_saved_script(kind: str, reference) -> str | None:
    """Resolve a preset reference (name or path) to a saved script path."""
    ref = reference_value(reference)
    if ref is None:
        return None
    path = Path(ref).expanduser()
    if path.is_file():
        return str(path)
    for entry in discover_saved_scripts(kind):
        entry_path = Path(entry["path"])
        if (
            entry["name"] == ref
            or entry_path.stem == ref
            or entry_path == path
        ):
            return entry["path"]
    target = destination_for_script(kind, ref)
    if target.is_file():
        return str(target)
    return None
