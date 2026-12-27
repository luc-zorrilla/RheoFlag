"""Compact Load/Save controls shared by the forward and inverse GUIs."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QHBoxLayout,
    QMenu,
    QPushButton,
    QSizePolicy,
    QToolButton,
    QWidget,
)


class LoadMenuButton(QToolButton):
    """A compact ``Load`` button whose menu contains presets and Browse."""

    def __init__(self, parent=None, *, tooltip: str = ""):
        super().__init__(parent)
        self.setText("Load")
        self.setMinimumHeight(26)
        self.setPopupMode(
            QToolButton.ToolButtonPopupMode.InstantPopup
        )
        self.setSizePolicy(
            QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed
        )
        self._menu = QMenu(self)
        self.setMenu(self._menu)
        if tooltip:
            self.setToolTip(str(tooltip))
        self._fit_text()

    def _fit_text(self) -> None:
        fm = self.fontMetrics()
        self.setFixedWidth(int(fm.horizontalAdvance("Load") + 30))

    def clear_items(self) -> None:
        self._menu.clear()

    def add_item(
        self,
        label: str,
        callback,
        *,
        checkable: bool = False,
        checked: bool = False,
    ):
        action = self._menu.addAction(str(label))
        if checkable:
            action.setCheckable(True)
            action.setChecked(bool(checked))
        action.triggered.connect(
            lambda _checked=False, cb=callback: cb()
        )
        return action

    def add_separator(self):
        return self._menu.addSeparator()

    def add_browse(self, callback, label: str = "Browse files…"):
        self.add_separator()
        action = self._menu.addAction(str(label))
        action.triggered.connect(
            lambda _checked=False, cb=callback: cb()
        )
        return action


def make_save_button(parent=None, *, tooltip: str = "") -> QPushButton:
    button = QPushButton("Save", parent)
    button.setMinimumHeight(26)
    button.setSizePolicy(
        QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed
    )
    if tooltip:
        button.setToolTip(str(tooltip))
    return button


def make_load_save_widget(
    load_button: QWidget, save_button: QWidget
) -> QWidget:
    container = QWidget()
    layout = QHBoxLayout(container)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(4)
    layout.addWidget(load_button)
    layout.addWidget(save_button)
    return container
