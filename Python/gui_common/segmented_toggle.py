"""Reusable two-button segmented toggle for exclusive mode selection."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtGui import QFont, QFontMetrics
from PySide6.QtWidgets import (
    QButtonGroup,
    QHBoxLayout,
    QPushButton,
    QSizePolicy,
    QWidget,
)


class SegmentedToggle(QWidget):
    """Two mutually exclusive buttons styled like the forward Static | Dynamic switch."""

    changed = Signal(str)

    def __init__(
        self,
        left_label: str,
        right_label: str,
        *,
        left_value: str = "left",
        right_value: str = "right",
        parent=None,
    ):
        super().__init__(parent)
        self._left_value = str(left_value)
        self._right_value = str(right_value)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.left_button = QPushButton(str(left_label))
        self.right_button = QPushButton(str(right_label))
        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        for button, label in (
            (self.left_button, str(left_label)),
            (self.right_button, str(right_label)),
        ):
            button.setCheckable(True)
            metrics = QFontMetrics(button.font())
            checked_font = QFont(button.font())
            checked_font.setBold(True)
            checked_metrics = QFontMetrics(checked_font)
            # QSS adds 12px horizontal padding on each side plus borders.
            text_width = max(
                metrics.horizontalAdvance(label),
                checked_metrics.horizontalAdvance(label),
            )
            button.setMinimumWidth(text_width + 34)
            button.setMinimumHeight(32)
            button.setSizePolicy(
                QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
            )
            self._group.addButton(button)
        self.left_button.setObjectName("simModeLeft")
        self.right_button.setObjectName("simModeRight")
        self.left_button.setChecked(True)
        layout.addWidget(self.left_button)
        layout.addWidget(self.right_button)

        self.left_button.clicked.connect(
            lambda: self._on_clicked(self._left_value)
        )
        self.right_button.clicked.connect(
            lambda: self._on_clicked(self._right_value)
        )

    def value(self) -> str:
        return (
            self._right_value
            if self.right_button.isChecked()
            else self._left_value
        )

    def set_value(self, value: str, emit: bool = False) -> None:
        normalized = str(value)
        if normalized not in (self._left_value, self._right_value):
            normalized = self._left_value
        is_right = normalized == self._right_value
        self.left_button.blockSignals(True)
        self.right_button.blockSignals(True)
        try:
            self.right_button.setChecked(is_right)
            self.left_button.setChecked(not is_right)
        finally:
            self.left_button.blockSignals(False)
            self.right_button.blockSignals(False)
        if emit:
            self.changed.emit(normalized)

    def set_left_tooltip(self, text: str) -> None:
        self.left_button.setToolTip(str(text))

    def set_right_tooltip(self, text: str) -> None:
        self.right_button.setToolTip(str(text))

    def _on_clicked(self, value: str) -> None:
        self.set_value(value)
        self.changed.emit(value)
