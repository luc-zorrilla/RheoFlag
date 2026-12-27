"""Reusable segmented toggle for exclusive mode selection."""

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
    """Mutually exclusive segmented buttons styled like Static | Dynamic.

    Two values (``left``/``right``) are the common case.  An optional third
    button supports three-way view selectors such as Value | Error | Loss
    function while keeping the existing two-button API unchanged.
    """

    changed = Signal(str)

    def __init__(
        self,
        left_label: str,
        right_label: str,
        *,
        left_value: str = "left",
        right_value: str = "right",
        third_label: str | None = None,
        third_value: str | None = None,
        parent=None,
    ):
        super().__init__(parent)
        self._left_value = str(left_value)
        self._right_value = str(right_value)
        self._third_value = (
            str(third_value)
            if third_value is not None
            else (str(third_label) if third_label is not None else None)
        )
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.left_button = QPushButton(str(left_label))
        self.right_button = QPushButton(str(right_label))
        self.third_button = (
            QPushButton(str(third_label))
            if third_label is not None else None
        )
        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        specs = [
            (self.left_button, str(left_label), "simModeLeft"),
            (self.right_button, str(right_label), "simModeRight"),
        ]
        if self.third_button is not None:
            specs.append((self.third_button, str(third_label), "simModeThird"))
        for button, label, object_name in specs:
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
            button.setObjectName(object_name)
            self._group.addButton(button)
            layout.addWidget(button)
        self.left_button.setChecked(True)

        self.left_button.clicked.connect(
            lambda: self._on_clicked(self._left_value)
        )
        self.right_button.clicked.connect(
            lambda: self._on_clicked(self._right_value)
        )
        if self.third_button is not None:
            self.third_button.clicked.connect(
                lambda: self._on_clicked(self._third_value)
            )

    def _values(self):
        values = [self._left_value, self._right_value]
        if self.third_button is not None:
            values.append(self._third_value)
        return values

    def _button_for(self, value: str):
        mapping = {
            self._left_value: self.left_button,
            self._right_value: self.right_button,
        }
        if self.third_button is not None:
            mapping[self._third_value] = self.third_button
        return mapping.get(value)

    def value(self) -> str:
        if (
            self.third_button is not None
            and self.third_button.isChecked()
        ):
            return self._third_value
        return (
            self._right_value
            if self.right_button.isChecked()
            else self._left_value
        )

    def set_value(self, value: str, emit: bool = False) -> None:
        normalized = str(value)
        if normalized not in self._values():
            normalized = self._left_value
        selected = self._button_for(normalized)
        for button in self._group.buttons():
            button.blockSignals(True)
        try:
            for button in self._group.buttons():
                button.setChecked(button is selected)
        finally:
            for button in self._group.buttons():
                button.blockSignals(False)
        if emit:
            self.changed.emit(normalized)

    def set_left_tooltip(self, text: str) -> None:
        self.left_button.setToolTip(str(text))

    def set_right_tooltip(self, text: str) -> None:
        self.right_button.setToolTip(str(text))

    def set_third_tooltip(self, text: str) -> None:
        if self.third_button is not None:
            self.third_button.setToolTip(str(text))

    def _on_clicked(self, value: str) -> None:
        self.set_value(value)
        self.changed.emit(value)
