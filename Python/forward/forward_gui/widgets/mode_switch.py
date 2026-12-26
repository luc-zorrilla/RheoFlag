"""Two-sided mutually exclusive Static | Dynamic mode control."""

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QHBoxLayout,
    QPushButton,
    QSizePolicy,
    QWidget,
)

from ..markdown_math import md_latex


class SimulationModeControl(QWidget):
    """Segmented Static | Dynamic control (always exactly one selected)."""

    changed = Signal(bool)  # True => Dynamic, False => Static

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.static_button = QPushButton("Static")
        self.dynamic_button = QPushButton("Dynamic")
        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        for button in (self.static_button, self.dynamic_button):
            button.setCheckable(True)
            button.setMinimumHeight(30)
            button.setSizePolicy(
                QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
            )
            self._group.addButton(button)
        self.static_button.setObjectName("simModeLeft")
        self.dynamic_button.setObjectName("simModeRight")
        self.static_button.setStyleSheet(
            "QPushButton {"
            " border: 1px solid #405470; border-right: none;"
            " border-top-left-radius: 6px; border-bottom-left-radius: 6px;"
            " padding: 5px 12px; background: #111a26; color: #a3b4c9;"
            "}"
            "QPushButton:checked {"
            " background: #2563eb; color: #ffffff; border-color: #6cb6ff;"
            " font-weight: 700;"
            "}"
        )
        self.dynamic_button.setStyleSheet(
            "QPushButton {"
            " border: 1px solid #405470;"
            " border-top-right-radius: 6px; border-bottom-right-radius: 6px;"
            " padding: 5px 12px; background: #111a26; color: #a3b4c9;"
            "}"
            "QPushButton:checked {"
            " background: #2563eb; color: #ffffff; border-color: #6cb6ff;"
            " font-weight: 700;"
            "}"
        )
        self.static_button.setChecked(True)
        layout.addWidget(self.static_button)
        layout.addWidget(self.dynamic_button)

        self.static_button.setToolTip(md_latex(
            "Solve for the static equilibrium. Time-grid and flow-frequency "
            "controls are ignored.",
            font_px=13,
        ))
        self.dynamic_button.setToolTip(md_latex(
            "Integrate the time-dependent ODE over $T_{\\mathrm{min}} \\dots "
            "T_{\\mathrm{max}}$ with $N_T$ samples using the selected dynamic "
            "solver method.",
            font_px=13,
        ))
        self.static_button.clicked.connect(
            lambda: self._on_clicked(False)
        )
        self.dynamic_button.clicked.connect(
            lambda: self._on_clicked(True)
        )

    def is_dynamic(self) -> bool:
        return bool(self.dynamic_button.isChecked())

    def set_dynamic(self, dynamic: bool, emit: bool = False):
        dynamic = bool(dynamic)
        self.static_button.blockSignals(True)
        self.dynamic_button.blockSignals(True)
        try:
            self.dynamic_button.setChecked(dynamic)
            self.static_button.setChecked(not dynamic)
        finally:
            self.static_button.blockSignals(False)
            self.dynamic_button.blockSignals(False)
        if emit:
            self.changed.emit(dynamic)

    def _on_clicked(self, dynamic: bool):
        # QButtonGroup enforces mutual exclusivity; keep explicit for safety.
        self.dynamic_button.setChecked(bool(dynamic))
        self.static_button.setChecked(not bool(dynamic))
        self.changed.emit(bool(dynamic))
