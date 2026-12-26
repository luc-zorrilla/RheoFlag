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
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..initial_position import (
    INITIAL_POSITION_CHOICES,
    NAMED_INITIAL_POSITIONS,
    default_initial_script_path,
    named_initial_state,
    run_initial_isolated,
    validate_x0,
)
from ..markdown_math import md_latex
from ..theme import MUTED, RED, TEXT


class InitialPositionControl(QFrame):
    """Selector for the filament's initial position (with custom-script mode)."""

    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._N = 10
        self._mode = "Straight"
        self._source = "named"
        self._x0 = named_initial_state(self._N, "Straight")
        self._error = None
        self._notice = None
        self._loaded_N = self._N
        self._updating = True
        self._build_ui()
        self._updating = False

    # ---- UI ----------------------------------------------------------------
    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 2, 0, 2)
        root.setSpacing(4)

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.setSpacing(6)
        label = QLabel()
        label.setTextFormat(Qt.TextFormat.RichText)
        label.setText(md_latex("Initial position", color=TEXT, font_px=14))
        label.setMinimumWidth(205)
        label.setMinimumHeight(26)
        label.setToolTip(
            "Starting filament shape: straight, proximal bend, or a custom "
            "script returning initial_position(N)."
        )
        top.addWidget(label)

        self.combo = QComboBox()
        self.combo.addItems(list(INITIAL_POSITION_CHOICES))
        self.combo.setCurrentText("Straight")
        self.combo.setToolTip(
            "Choose the initial filament position. 'Custom script' loads "
            "initial_position(N) from a Python file, returning either "
            "(N+1, 2) centerline nodes or the (N+2,) model state vector."
        )
        top.addWidget(self.combo, 1)
        root.addLayout(top)

        self.custom_controls = QWidget()
        custom_layout = QVBoxLayout(self.custom_controls)
        custom_layout.setContentsMargins(211, 0, 0, 0)
        custom_layout.setSpacing(4)

        path_row = QHBoxLayout()
        path_row.setContentsMargins(0, 0, 0, 0)
        path_row.setSpacing(6)
        self.path_edit = QLineEdit(default_initial_script_path())
        self.path_edit.setToolTip(
            "Python script defining initial_position(N), returning either "
            "(N+1, 2) centerline nodes or the (N+2,) model state vector."
        )
        path_row.addWidget(self.path_edit, 1)
        self.browse_button = QPushButton("Browse...")
        self.browse_button.setToolTip("Choose a custom initial-position script")
        path_row.addWidget(self.browse_button)
        self.reload_button = QPushButton("Reload")
        self.reload_button.setToolTip(
            "Re-evaluate initial_position(N) for the current N"
        )
        path_row.addWidget(self.reload_button)
        custom_layout.addLayout(path_row)

        self.status_label = QLabel("")
        self.status_label.setTextFormat(Qt.TextFormat.RichText)
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet("background: transparent;")
        custom_layout.addWidget(self.status_label)
        self.custom_controls.setVisible(False)
        root.addWidget(self.custom_controls)

        self.combo.currentTextChanged.connect(self._on_mode_changed)
        self.path_edit.editingFinished.connect(self._on_path_changed)
        self.browse_button.clicked.connect(self._browse_script)
        self.reload_button.clicked.connect(self.reload_script)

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

    def set_N(self, N, emit: bool = False):
        try:
            n = int(N)
        except (TypeError, ValueError):
            return
        if n < 2:
            return
        changed_N = n != self._N
        self._N = n
        if self._mode in NAMED_INITIAL_POSITIONS:
            self._source = "named"
            self._x0 = named_initial_state(n, self._mode)
            self._error = None
            self._notice = None
            self._loaded_N = n
        elif self._mode == "Custom script":
            if self._source == "preset":
                if self._x0 is None or self._x0.shape != (n + 2,):
                    old_n = (self._x0.shape[0] - 2
                             if self._x0 is not None else None)
                    self._x0 = None
                    self._error = None
                    self._notice = (
                        "Preset initial-position vector"
                        + (f" (N={old_n})" if old_n is not None else "")
                        + f" does not match N={n}. Press Reload to evaluate "
                        "the custom script for the new N."
                    )
                else:
                    self._loaded_N = n
            elif self._source == "script" or changed_N or self._x0 is None:
                self._load_script(emit=False)
        self._refresh_status()
        if emit:
            self.changed.emit()

    def set_mode(self, mode: str, emit: bool = True):
        if mode not in INITIAL_POSITION_CHOICES:
            raise ValueError(f"Unknown initial position mode: {mode!r}")
        self.combo.blockSignals(True)
        self.combo.setCurrentText(mode)
        self.combo.blockSignals(False)
        self._mode = mode
        if mode in NAMED_INITIAL_POSITIONS:
            self._source = "named"
            self._x0 = named_initial_state(self._N, mode)
            self._error = None
            self._notice = None
            self._loaded_N = self._N
        else:
            self._source = "script"
            self._load_script(emit=False)
        self._sync_visibility()
        self._refresh_status()
        if emit:
            self.changed.emit()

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
                self._x0 = None
                self._error = f"Invalid preset initial position: {exc}"
                self._notice = None
                self._source = "preset"
                self._mode = "Custom script"
                self.combo.blockSignals(True)
                self.combo.setCurrentText("Custom script")
                self.combo.blockSignals(False)
                self._sync_visibility()
                self._refresh_status()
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
                self._mode = matched
                self._source = "named"
                self._x0 = arr
                self._error = None
                self._notice = notice
                self._loaded_N = self._N
            else:
                self._mode = "Custom script"
                self._source = "preset"
                self._x0 = arr
                self._error = None
                self._notice = (
                    notice
                    if notice
                    else (
                        f"Using preset initial-position vector (N={self._N}). "
                        "Press Reload to evaluate the custom script instead."
                    )
                )
                self._loaded_N = self._N
            self.combo.blockSignals(True)
            self.combo.setCurrentText(self._mode)
            self.combo.blockSignals(False)
            self._sync_visibility()
            self._refresh_status()
            return True

        # Legacy v1 presets stored only initial_kind.
        kind = str(initial_kind or "Straight")
        if kind not in NAMED_INITIAL_POSITIONS:
            kind = "Straight"
        self.set_mode(kind, emit=False)
        return True

    def reset(self, emit: bool = True):
        self._N = max(2, int(self._N))
        self._mode = "Straight"
        self._source = "named"
        self._x0 = named_initial_state(self._N, "Straight")
        self._error = None
        self._notice = None
        self._loaded_N = self._N
        self.path_edit.blockSignals(True)
        self.path_edit.setText(default_initial_script_path())
        self.path_edit.blockSignals(False)
        self.combo.blockSignals(True)
        self.combo.setCurrentText("Straight")
        self.combo.blockSignals(False)
        self._sync_visibility()
        self._refresh_status()
        if emit:
            self.changed.emit()

    # ---- Internal handlers -------------------------------------------------
    def _sync_visibility(self):
        self.custom_controls.setVisible(self._mode == "Custom script")

    def _refresh_status(self):
        text = self.status_text()
        if self._error:
            self.status_label.setText(md_latex(
                "**Initial-position error:** "
                + str(self._error).replace("`", "'")[:400],
                color=RED,
                font_px=12,
            ))
        elif self._notice:
            self.status_label.setText(md_latex(
                str(self._notice),
                color=MUTED,
                font_px=12,
            ))
        else:
            self.status_label.setText("")
        self.status_label.setVisible(bool(text))

    def _on_mode_changed(self, mode: str):
        if self._updating:
            return
        self._mode = mode
        if mode in NAMED_INITIAL_POSITIONS:
            self._source = "named"
            self._x0 = named_initial_state(self._N, mode)
            self._error = None
            self._notice = None
            self._loaded_N = self._N
        else:
            self._source = "script"
            self._load_script(emit=False)
        self._sync_visibility()
        self._refresh_status()
        self.changed.emit()

    def _on_path_changed(self):
        if self._updating or self._mode != "Custom script":
            return
        self._source = "script"
        self._load_script(emit=True)

    def _load_script(self, emit: bool = False):
        self._source = "script"
        path_text = self.path_edit.text().strip()
        if not path_text:
            self._error = "No initial-position script selected."
            self._notice = None
            self._x0 = None
            self._loaded_N = None
            self._refresh_status()
            if emit:
                self.changed.emit()
            return
        try:
            x0 = run_initial_isolated(path_text, self._N)
        except Exception as exc:
            self._error = f"{type(exc).__name__}: {exc}"
            self._notice = None
            self._x0 = None
            self._loaded_N = None
            self._refresh_status()
            if emit:
                self.changed.emit()
            return
        self._x0 = x0
        self._error = None
        self._notice = None
        self._loaded_N = self._N
        self._refresh_status()
        if emit:
            self.changed.emit()

    def reload_script(self, *_args):
        if self._mode != "Custom script":
            return
        self._source = "script"
        self._load_script(emit=True)

    def _browse_script(self):
        current = self.path_edit.text().strip()
        start_dir = str(Path(current).expanduser().parent) if current else ""
        if not Path(start_dir).is_dir():
            start_dir = str(Path(default_initial_script_path()).parent)
        filename, _ = QFileDialog.getOpenFileName(
            self,
            "Select initial-position script",
            start_dir,
            "Python files (*.py);;All files (*)",
        )
        if filename:
            self.path_edit.setText(filename)
            if self._mode == "Custom script":
                self._source = "script"
                self._load_script(emit=True)
