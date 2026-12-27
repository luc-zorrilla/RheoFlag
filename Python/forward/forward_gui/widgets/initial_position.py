"""Initial-position selector/editor embedded in the internal parameters panel."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from gui_common.ui import NoWheelComboBox

from ..initial_position import (
    NAMED_INITIAL_POSITIONS,
    default_initial_script_path,
    named_initial_state,
    run_initial_isolated,
    run_initial_isolated_with_metadata,
    validate_x0,
)
from ..markdown_math import md_latex
from ..script_registry import (
    copy_script_to_project,
    destination_for_script,
    discover_saved_scripts,
    read_static_metadata,
    resolve_saved_script,
)
from ..theme import TEXT


class InitialPositionControl(QFrame):
    """Selector for the filament's initial position and loaded scripts.

    The combo contains the named initial shapes plus persistent saved scripts
    discovered on startup and scripts loaded during this session.  The Load
    button evaluates a script immediately for the current N and registers it
    according to its ``SCRIPT_NAME`` / ``SCRIPT_SAVE`` metadata.
    """

    changed = Signal()
    current_frame_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._N = 10
        self._mode = "Straight"
        self._source = "named"
        self._x0 = named_initial_state(self._N, "Straight")
        self._error = None
        self._notice = None
        self._loaded_N = self._N
        self._entries = {}
        self._named_keys = {}
        self._session_counter = 0
        self._updating = True
        self._build_ui()
        self._discover_saved()
        self._updating = False

    # ---- UI ----------------------------------------------------------------
    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 1, 0, 1)
        root.setSpacing(2)

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.setSpacing(4)
        label = QLabel()
        label.setTextFormat(Qt.TextFormat.RichText)
        label.setText(md_latex("Initial position $X_0$", color=TEXT, font_px=14))
        label.setMinimumWidth(104)
        label.setMinimumHeight(22)
        label.setToolTip(md_latex(
            "Starting filament shape: a named shape, a persistent saved "
            "script, or a script loaded for this session. Loaded scripts "
            "return either $(N+1, 2)$ centerline nodes or the $(N+2,)$ model "
            "state vector.",
            color=TEXT,
            font_px=13,
        ))
        top.addWidget(label)

        self.combo = NoWheelComboBox()
        self.combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToContents
        )
        self.combo.setSizePolicy(
            QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed
        )
        self.combo.setToolTip(md_latex(
            "Choose the initial filament position. Load a Python script "
            "defining `initial_position(N)` to add another selectable entry.",
            color=TEXT,
            font_px=13,
        ))
        top.addWidget(self.combo)

        self.load_button = QPushButton("Load")
        self.load_button.setMinimumHeight(24)
        self.load_button.setSizePolicy(
            QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed
        )
        self.load_button.setToolTip(md_latex(
            "Load and immediately evaluate an initial-position script for the "
            "current $N$. Scripts with `SCRIPT_NAME` and `SCRIPT_SAVE = True` "
            "are copied into the project for future sessions.",
            color=TEXT,
            font_px=13,
        ))
        top.addWidget(self.load_button)

        self.current_frame_button = QPushButton("Current")
        self.current_frame_button.setMinimumHeight(24)
        self.current_frame_button.setSizePolicy(
            QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed
        )
        self.current_frame_button.setEnabled(False)
        self.current_frame_button.setToolTip(md_latex(
            "Copy the current trace frame's canonical state vector into the "
            "pending initial position (the plotted initial shape updates after "
            "the next simulation or trace import)",
            color=TEXT,
            font_px=13,
        ))
        top.addWidget(self.current_frame_button)
        root.addLayout(top)

        for kind in NAMED_INITIAL_POSITIONS:
            self._add_named_item(kind)
        self._select_key_blocked("named:Straight")

        self.combo.model().rowsInserted.connect(self._update_combo_width)
        self.combo.model().rowsRemoved.connect(self._update_combo_width)
        self.combo.model().dataChanged.connect(self._update_combo_width)
        self._update_combo_width()
        self.combo.currentIndexChanged.connect(self._on_combo_changed)
        self.load_button.clicked.connect(self._load_script_dialog)
        self.current_frame_button.clicked.connect(
            self.current_frame_requested.emit
        )

    def showEvent(self, event):
        super().showEvent(event)
        self._update_combo_width()

    # ---- entry helpers -----------------------------------------------------
    def _update_combo_width(self, *_args):
        """Size the dropdown to its widest selectable option."""
        width = max(70, self.combo.sizeHint().width())
        self.combo.setFixedWidth(width)

    def _add_named_item(self, kind: str):
        key = f"named:{kind}"
        self._named_keys[kind] = key
        self._entries[key] = {
            "key": key,
            "label": kind,
            "path": None,
            "persistent": False,
            "named": True,
            "warning": None,
        }
        self.combo.addItem(kind, key)

    def _discover_saved(self):
        for item in discover_saved_scripts("initial_positions"):
            self._register_entry(
                Path(item["path"]), item["name"], persistent=True,
                warning=None,
            )

    def _register_entry(self, path, label, persistent: bool, warning=None):
        path_text = str(Path(path).expanduser().resolve())
        for key, entry in self._entries.items():
            if entry.get("named") or entry.get("path") is None:
                continue
            try:
                same_path = (
                    str(Path(entry["path"]).expanduser().resolve()) == path_text
                )
            except OSError:
                same_path = entry["path"] == path_text
            if same_path:
                entry["label"] = str(label)
                entry["path"] = path_text
                entry["persistent"] = bool(persistent or entry.get("persistent"))
                entry["warning"] = warning
                idx = self.combo.findData(key)
                if idx >= 0:
                    self.combo.setItemText(idx, entry["label"])
                return key
        if persistent:
            key = f"saved:{path_text}"
        else:
            self._session_counter += 1
            key = f"session:{self._session_counter}"
        self._entries[key] = {
            "key": key,
            "label": str(label),
            "path": path_text,
            "persistent": bool(persistent),
            "named": False,
            "warning": warning,
        }
        self.combo.addItem(str(label), key)
        return key

    def _select_key_blocked(self, key: str):
        idx = self.combo.findData(key)
        if idx < 0:
            return False
        self.combo.blockSignals(True)
        try:
            self.combo.setCurrentIndex(idx)
        finally:
            self.combo.blockSignals(False)
        return True

    def _selected_key(self) -> str | None:
        data = self.combo.currentData()
        if data is not None:
            return str(data)
        text = self.combo.currentText()
        for key, entry in self._entries.items():
            if entry.get("label") == text:
                return key
        return None

    def _current_entry(self):
        key = self._selected_key()
        return None if key is None else self._entries.get(key)

    # ---- persistence/copy helper ------------------------------------------
    def _store_script(self, source_path: str, metadata: dict):
        """Return ``(target_path, label, persistent, warning)`` for a load."""
        source = Path(source_path).expanduser().resolve()
        raw_name = metadata.get("name")
        name = raw_name.strip() if isinstance(raw_name, str) else ""
        save = metadata.get("save") is True
        label = name if name else "Local Script"
        warning = None

        if not save:
            return str(source), label, False, None

        if not name:
            warning = (
                "`SCRIPT_SAVE = True` requires a non-empty `SCRIPT_NAME`; "
                "loaded as **Local Script** for this session only."
            )
            return str(source), "Local Script", False, warning

        destination = destination_for_script("initial_positions", name)
        try:
            same_path = (
                destination.exists()
                and destination.resolve() == source
            )
        except OSError:
            same_path = False
        if same_path:
            return str(destination), label, True, None

        overwrite = False
        if destination.exists():
            try:
                same_content = (
                    destination.read_bytes() == source.read_bytes()
                )
            except OSError:
                same_content = False
            if same_content:
                return str(destination), label, True, None
            answer = QMessageBox.question(
                self,
                "Replace saved initial-position script",
                (
                    f"A saved initial-position script named '{name}' already "
                    f"exists at:\n{destination}\n\nReplace it?"
                ),
                QMessageBox.StandardButton.Yes
                | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                warning = (
                    f"Existing saved script `{name}` was kept; this copy was "
                    "loaded for the session only."
                )
                return str(source), label, False, warning
            overwrite = True

        try:
            target = copy_script_to_project(
                source, "initial_positions", name, overwrite=overwrite
            )
        except Exception as exc:
            raise RuntimeError(
                f"Could not save script into the project: {exc}"
            ) from exc
        return str(target), label, True, None

    # ---- Public API --------------------------------------------------------
    @property
    def mode(self) -> str:
        return self._mode

    @property
    def error(self):
        return self._error

    @property
    def notice(self):
        return self._notice

    def vector(self):
        """Return a copy of the current canonical X_0 vector, or None."""
        if self._x0 is None:
            return None
        return np.asarray(self._x0, dtype=float).copy()

    def is_valid(self) -> bool:
        if self._x0 is None or self._x0.shape != (self._N + 2,):
            return False
        return bool(np.isfinite(self._x0).all())

    def status_text(self) -> str:
        if self._error:
            return self._error
        if self._notice:
            return self._notice
        return ""

    def set_current_frame_enabled(self, enabled: bool):
        self.current_frame_button.setEnabled(bool(enabled))

    def selected_persistent_script_reference(self):
        entry = self._current_entry()
        if (
            entry is not None
            and not entry.get("named")
            and entry.get("persistent")
            and self._source == "script"
        ):
            return entry["label"]
        return None

    def current_script_path(self):
        entry = self._current_entry()
        if (
            entry is not None
            and not entry.get("named")
            and self._source == "script"
        ):
            return entry.get("path")
        return None

    def set_N(self, N, emit: bool = False):
        try:
            n = int(N)
        except (TypeError, ValueError):
            return
        if n < 2:
            return
        changed_N = n != self._N
        self._N = n
        if self._source == "named":
            self._x0 = named_initial_state(n, self._mode)
            self._error = None
            self._notice = None
            self._loaded_N = n
        elif self._source == "script":
            entry = self._current_entry()
            if entry is not None and entry.get("path"):
                self._evaluate_script_entry(entry, emit=False)
            elif changed_N:
                self._error = "No initial-position script selected."
                self._notice = None
                self._x0 = None
                self._loaded_N = None
        elif self._source == "preset":
            if self._x0 is None or self._x0.shape != (n + 2,):
                old_n = (
                    self._x0.shape[0] - 2
                    if self._x0 is not None else None
                )
                self._x0 = None
                self._error = None
                self._notice = (
                    "Preset initial-position vector"
                    + (f" (N={old_n})" if old_n is not None else "")
                    + f" does not match N={n}. Load an initial-position "
                    "script or choose a named shape for the new N."
                )
            else:
                self._loaded_N = n
        if emit:
            self.changed.emit()

    def set_mode(self, mode: str, emit: bool = True):
        key = self._named_keys.get(mode)
        if key is None:
            for entry_key, entry in self._entries.items():
                if not entry.get("named") and entry["label"] == mode:
                    key = entry_key
                    break
        if key is None:
            raise ValueError(f"Unknown initial position mode: {mode!r}")
        self._select_key_blocked(key)
        self._select_key(key, emit=emit)

    def load_preset_vector(
        self, x0=None, N=None, initial_kind=None, notice=None
    ):
        """Restore a preset's canonical X_0 vector (or legacy kind fallback)."""
        if N is not None:
            self._N = int(N)
        if x0 is not None:
            try:
                arr = np.asarray(x0, dtype=float).ravel()
                arr = validate_x0(arr, self._N)
            except Exception as exc:
                key = "preset:vector"
                if key not in self._entries:
                    self._entries[key] = {
                        "key": key,
                        "label": "Preset vector",
                        "path": None,
                        "persistent": False,
                        "named": False,
                        "warning": None,
                    }
                    self.combo.addItem("Preset vector", key)
                self._select_key_blocked(key)
                self._mode = "Preset vector"
                self._source = "preset"
                self._x0 = None
                self._error = f"Invalid preset initial position: {exc}"
                self._notice = None
                return False

            matched = None
            for kind in NAMED_INITIAL_POSITIONS:
                ref = named_initial_state(self._N, kind)
                if arr.shape == ref.shape and np.allclose(
                    arr, ref, rtol=0.0, atol=1e-12
                ):
                    matched = kind
                    break
            if matched is not None:
                key = self._named_keys[matched]
                self._select_key_blocked(key)
                self._mode = matched
                self._source = "named"
                self._x0 = arr
                self._error = None
                self._notice = notice
                self._loaded_N = self._N
                return True

            key = f"preset:vector"
            if key not in self._entries:
                self._entries[key] = {
                    "key": key,
                    "label": "Preset vector",
                    "path": None,
                    "persistent": False,
                    "named": False,
                    "warning": None,
                }
                self.combo.addItem("Preset vector", key)
            self._select_key_blocked(key)
            self._mode = "Preset vector"
            self._source = "preset"
            self._x0 = arr
            self._error = None
            self._notice = (
                notice
                if notice
                else (
                    f"Using preset initial-position vector (N={self._N})."
                )
            )
            self._loaded_N = self._N
            return True

        # Legacy v1 presets stored only initial_kind.
        kind = str(initial_kind or "Straight")
        if kind not in NAMED_INITIAL_POSITIONS:
            kind = "Straight"
        self.set_mode(kind, emit=False)
        return True

    def load_saved_script(self, reference):
        """Select a persistent saved initial-position script by name or path."""
        resolved = resolve_saved_script("initial_positions", reference)
        if resolved is None:
            return False
        path_text = str(Path(resolved).expanduser().resolve())
        key = None
        for entry_key, entry in self._entries.items():
            if entry.get("path") is None:
                continue
            try:
                if str(Path(entry["path"]).expanduser().resolve()) == path_text:
                    key = entry_key
                    break
            except OSError:
                continue
        if key is None:
            meta = read_static_metadata(path_text)
            label = meta.get("name") or "Local Script"
            key = self._register_entry(
                path_text, label, persistent=True, warning=None
            )
        self._select_key_blocked(key)
        self._select_key(key, emit=False)
        return True

    def reset(self, emit: bool = True):
        self._N = max(2, int(self._N))
        key = self._named_keys["Straight"]
        self._select_key_blocked(key)
        self._mode = "Straight"
        self._source = "named"
        self._x0 = named_initial_state(self._N, "Straight")
        self._error = None
        self._notice = None
        self._loaded_N = self._N
        if emit:
            self.changed.emit()

    # ---- Internal handlers -------------------------------------------------
    def _select_key(self, key: str, emit: bool = False):
        entry = self._entries.get(key)
        if entry is None:
            return
        if entry.get("named"):
            self._mode = entry["label"]
            self._source = "named"
            self._x0 = named_initial_state(self._N, self._mode)
            self._error = None
            self._notice = None
            self._loaded_N = self._N
        elif key == "preset:vector":
            self._mode = "Preset vector"
        elif entry.get("path"):
            self._evaluate_script_entry(entry, emit=False)
        if emit:
            self.changed.emit()

    def _evaluate_script_entry(self, entry: dict, emit: bool = False):
        self._source = "script"
        self._mode = entry["label"]
        try:
            x0 = run_initial_isolated(entry["path"], self._N)
        except Exception as exc:
            self._error = f"{type(exc).__name__}: {exc}"
            self._notice = None
            self._x0 = None
            self._loaded_N = None
        else:
            self._x0 = x0
            self._error = None
            self._notice = entry.get("warning")
            self._loaded_N = self._N
        if emit:
            self.changed.emit()

    def _on_combo_changed(self, index: int):
        if self._updating:
            return
        key = self.combo.itemData(index)
        if key is None:
            key = self._selected_key()
        if key is not None:
            self._select_key(str(key), emit=True)

    def _load_script_dialog(self):
        start_dir = str(Path(default_initial_script_path()).parent)
        filename, _ = QFileDialog.getOpenFileName(
            self,
            "Select initial-position script",
            start_dir,
            "Python files (*.py);;All files (*)",
        )
        if filename:
            self._load_script_file(filename)

    def _load_script_file(self, filename: str, emit: bool = True):
        try:
            x0, metadata = run_initial_isolated_with_metadata(
                filename, self._N
            )
        except Exception as exc:
            self._source = "script"
            self._error = f"{type(exc).__name__}: {exc}"
            self._notice = None
            self._x0 = None
            self._loaded_N = None
            if emit:
                self.changed.emit()
            return False

        try:
            target, label, persistent, warning = self._store_script(
                filename, metadata
            )
        except Exception as exc:
            self._source = "script"
            self._error = f"{type(exc).__name__}: {exc}"
            self._notice = None
            self._x0 = None
            self._loaded_N = None
            if emit:
                self.changed.emit()
            return False

        self._updating = True
        try:
            key = self._register_entry(
                target, label, persistent=persistent, warning=warning
            )
            self._select_key_blocked(key)
            entry = self._entries[key]
            self._source = "script"
            self._mode = entry["label"]
            self._x0 = x0
            self._error = None
            self._notice = warning
            self._loaded_N = self._N
        finally:
            self._updating = False
        if emit:
            self.changed.emit()
        return True
