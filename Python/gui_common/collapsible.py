"""Reusable group box with a clickable, accessible fold header."""

from __future__ import annotations

from PySide6.QtCore import (
    QEasingCurve,
    QPoint,
    QPropertyAnimation,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtWidgets import (
    QGroupBox,
    QHBoxLayout,
    QScrollArea,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)


PANEL_SCROLL_DURATION_MS = 260


class CollapsibleGroupBox(QGroupBox):
    """A ``QGroupBox`` whose body can be folded without losing its state.

    The group's native title is intentionally left empty because the title is
    rendered by a full-width checkable header button.  :meth:`title` and
    :meth:`setTitle` preserve the normal group-box title API for callers and
    tests, while folding only toggles the visibility of an inner content
    container; child widget values, enabled states and explicit visibility
    flags are left untouched.  An optional trailing widget can be attached to
    the header row; it is shown only while the panel is expanded.
    """

    expanded = Signal()
    collapsed = Signal()

    def __init__(self, title: str = "", parent=None, *,
                 collapsed: bool = False, header_widget=None):
        super().__init__("", parent)
        self._title_text = str(title or "")
        self.setObjectName("collapsibleGroupBox")
        self._header_widget = None
        self._header_widget_requested_visible = True
        self._header_widget_hidden_for_collapse = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 3, 6, 4)
        layout.setSpacing(3)

        header_layout = QHBoxLayout()
        header_layout.setContentsMargins(0, 0, 0, 0)
        header_layout.setSpacing(4)
        self._header_layout = header_layout
        layout.addLayout(header_layout)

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
        header_layout.addWidget(self.header_button, 1)

        self._content = QWidget(self)
        self._content.setObjectName("collapsibleGroupContent")
        self._content_layout = QVBoxLayout(self._content)
        self._content_layout.setContentsMargins(0, 0, 0, 0)
        self._content_layout.setSpacing(4)
        layout.addWidget(self._content)

        self._apply_expanded(not collapsed)
        if header_widget is not None:
            self.set_header_widget(header_widget)

    def title(self) -> str:
        return self._title_text

    def setTitle(self, title: str) -> None:
        self._title_text = str(title or "")
        self.header_button.setText(self._title_text)

    def content_layout(self) -> QVBoxLayout:
        return self._content_layout

    def content_widget(self) -> QWidget:
        return self._content

    def set_header_widget(self, widget: QWidget | None) -> None:
        """Attach an optional trailing widget to the header row.

        The widget is hidden while the group is collapsed and restored when
        expanded.  Its own explicit visibility flag, when set by the caller,
        is preserved across collapse/expand cycles.
        """
        if widget is self._header_widget:
            return
        if self._header_widget is not None:
            self._header_layout.removeWidget(self._header_widget)
            self._header_widget.setParent(None)
        self._header_widget = widget
        self._header_widget_requested_visible = (
            widget is not None
            and not self._header_widget_explicitly_hidden(widget)
        )
        self._header_widget_hidden_for_collapse = False
        if widget is not None:
            self._header_layout.addWidget(
                widget, 0, Qt.AlignmentFlag.AlignVCenter
            )
        self._apply_header_widget_visibility(not self.is_collapsed())

    def header_widget(self) -> QWidget | None:
        return self._header_widget

    def is_collapsed(self) -> bool:
        return not self.header_button.isChecked()

    def set_collapsed(self, collapsed: bool) -> None:
        self.header_button.setChecked(not bool(collapsed))

    def toggle_collapsed(self) -> None:
        self.header_button.toggle()

    def _on_expanded_toggled(self, expanded: bool) -> None:
        self._apply_expanded(bool(expanded))
        if expanded:
            self.expanded.emit()
        else:
            self.collapsed.emit()

    @staticmethod
    def _header_widget_explicitly_hidden(widget: QWidget) -> bool:
        return bool(
            widget.isHidden()
            and widget.testAttribute(
                Qt.WidgetAttribute.WA_WState_ExplicitShowHide
            )
        )

    def _apply_header_widget_visibility(self, expanded: bool) -> None:
        widget = self._header_widget
        if widget is None:
            return
        if expanded:
            if self._header_widget_hidden_for_collapse:
                self._header_widget_hidden_for_collapse = False
            widget.setVisible(bool(self._header_widget_requested_visible))
            return
        if self._header_widget_hidden_for_collapse:
            return
        self._header_widget_requested_visible = (
            not self._header_widget_explicitly_hidden(widget)
        )
        if self._header_widget_requested_visible:
            self._header_widget_hidden_for_collapse = True
            widget.setVisible(False)

    def _apply_expanded(self, expanded: bool) -> None:
        self._content.setVisible(bool(expanded))
        self._apply_header_widget_visibility(bool(expanded))
        self.header_button.setArrowType(
            Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow
        )
        self.header_button.setToolTip(
            "Collapse panel" if expanded else "Expand panel"
        )
        self.updateGeometry()


def _panel_header(panel: QWidget) -> QWidget:
    header = getattr(panel, "header_button", None)
    return header if isinstance(header, QWidget) else panel


def smooth_scroll_to_panel(
    scroll_area: QScrollArea,
    content: QWidget,
    panel: QWidget,
    *,
    duration: int = PANEL_SCROLL_DURATION_MS,
    only_upward: bool = False,
) -> None:
    """Animate *scroll_area* until *panel*'s header is at the viewport top."""
    if not isinstance(scroll_area, QScrollArea) or not isinstance(
        panel, QWidget
    ):
        return

    def start() -> None:
        if not scroll_area.isVisible() or not panel.isVisible():
            return
        layout = content.layout()
        if layout is not None:
            layout.activate()
        bar = scroll_area.verticalScrollBar()
        header = _panel_header(panel)
        offset = header.mapTo(content, QPoint(0, 0)).y()
        target = max(bar.minimum(), min(bar.maximum(), int(offset)))

        previous = getattr(scroll_area, "_panel_scroll_animation", None)
        if isinstance(previous, QPropertyAnimation):
            try:
                previous.stop()
            except RuntimeError:
                pass
        current = int(bar.value())
        if only_upward and target >= current:
            return
        if target == current:
            return

        animation = QPropertyAnimation(bar, b"value", scroll_area)
        animation.setDuration(max(0, int(duration)))
        animation.setStartValue(current)
        animation.setEndValue(target)
        animation.setEasingCurve(QEasingCurve.Type.OutCubic)
        scroll_area._panel_scroll_animation = animation
        animation.start()

    QTimer.singleShot(0, start)


def install_collapsible_scroll(
    scroll_area: QScrollArea,
    content: QWidget,
    root: QWidget | None = None,
    *,
    duration: int = PANEL_SCROLL_DURATION_MS,
) -> list[CollapsibleGroupBox]:
    """Connect all collapsible panels under *root* to smooth title scrolling."""
    target = root if root is not None else content
    panels: list[CollapsibleGroupBox] = []
    if isinstance(target, CollapsibleGroupBox):
        panels.append(target)
    panels.extend(target.findChildren(CollapsibleGroupBox))
    for panel in panels:
        panel.expanded.connect(
            lambda p=panel: smooth_scroll_to_panel(
                scroll_area, content, p, duration=duration
            )
        )
        panel.collapsed.connect(
            lambda p=panel: smooth_scroll_to_panel(
                scroll_area,
                content,
                p,
                duration=duration,
                only_upward=True,
            )
        )
    return panels
