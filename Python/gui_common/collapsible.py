"""Reusable group box with a clickable, accessible fold header."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QGroupBox,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)


class CollapsibleGroupBox(QGroupBox):
    """A ``QGroupBox`` whose body can be folded without losing its state.

    The group's native title is intentionally left empty because the title is
    rendered by a full-width checkable header button.  :meth:`title` and
    :meth:`setTitle` preserve the normal group-box title API for callers and
    tests, while folding only toggles the visibility of an inner content
    container; child widget values, enabled states and explicit visibility
    flags are left untouched.
    """

    def __init__(self, title: str = "", parent=None, *,
                 collapsed: bool = False):
        super().__init__("", parent)
        self._title_text = str(title or "")
        self.setObjectName("collapsibleGroupBox")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 3, 6, 4)
        layout.setSpacing(3)

        self.header_button = QToolButton(self)
        self.header_button.setObjectName("collapsibleGroupHeader")
        self.header_button.setCheckable(True)
        self.header_button.setChecked(not collapsed)
        self.header_button.setToolButtonStyle(
            Qt.ToolButtonStyle.ToolButtonTextBesideIcon
        )
        self.header_button.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        self.header_button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.header_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.header_button.setText(self._title_text)
        self.header_button.toggled.connect(self._on_expanded_toggled)
        layout.addWidget(self.header_button)

        self._content = QWidget(self)
        self._content.setObjectName("collapsibleGroupContent")
        self._content_layout = QVBoxLayout(self._content)
        self._content_layout.setContentsMargins(0, 0, 0, 0)
        self._content_layout.setSpacing(4)
        layout.addWidget(self._content)

        self._apply_expanded(not collapsed)

    def title(self) -> str:
        return self._title_text

    def setTitle(self, title: str) -> None:
        self._title_text = str(title or "")
        self.header_button.setText(self._title_text)

    def content_layout(self) -> QVBoxLayout:
        return self._content_layout

    def content_widget(self) -> QWidget:
        return self._content

    def is_collapsed(self) -> bool:
        return not self.header_button.isChecked()

    def set_collapsed(self, collapsed: bool) -> None:
        self.header_button.setChecked(not bool(collapsed))

    def toggle_collapsed(self) -> None:
        self.header_button.toggle()

    def _on_expanded_toggled(self, expanded: bool) -> None:
        self._apply_expanded(bool(expanded))

    def _apply_expanded(self, expanded: bool) -> None:
        self._content.setVisible(bool(expanded))
        self.header_button.setArrowType(
            Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow
        )
        self.header_button.setToolTip(
            "Collapse panel" if expanded else "Expand panel"
        )
