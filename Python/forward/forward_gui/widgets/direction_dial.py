"""Circular direction dial for the flow angle psi."""

import math

from PySide6.QtCore import QPointF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QSlider

from ..markdown_math import md_latex
from ..theme import (
    AXIS_COLOR,
    BLUE,
    BORDER,
    BORDER_HOVER,
    MUTED,
    ORANGE,
    TEXT,
)


class FlowDirectionDial(QSlider):
    """A circular slider that shows the flow direction over the full circle.

    The underlying QSlider value runs from 0 to maximum and represents
    psi = (-pi ... +pi), with +pi excluded (the top tick corresponds to the
    angle just below +pi). The dial wraps around continuously.

    A second, differently coloured arrow can show the instantaneous external
    flow direction (``set_live_flow``) without changing the slider value.
    """

    def __init__(self, parent=None):
        super().__init__(Qt.Orientation.Horizontal, parent)
        self.setFixedSize(108, 108)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._live_angle = None
        self._live_scale = 1.0
        self._dimmed = False
        self.setToolTip(md_latex(
            "Drag on the circle to set the starting flow direction $\\psi$ "
            "(orange arrow). The blue arrow shows the instantaneous external "
            "flow direction when it is available.",
            font_px=13,
        ))

    def sizeHint(self):
        return QSize(108, 108)

    def minimumSizeHint(self):
        return QSize(108, 108)

    def set_live_flow(self, angle, dimmed: bool = False, scale: float = 1.0):
        """Show/hide the instantaneous external-flow arrow (does not move psi).

        ``scale`` is the relative flow amplitude in [0, 1]: the arrow length is
        proportional to it so sinusoidal flow shrinks smoothly through zero and
        grows again in the reversed direction.
        """
        try:
            live = None if angle is None else float(angle)
        except (TypeError, ValueError):
            live = None
        if live is not None and not math.isfinite(live):
            live = None
        try:
            live_scale = float(scale)
        except (TypeError, ValueError):
            live_scale = 0.0
        if not math.isfinite(live_scale):
            live_scale = 0.0
        live_scale = max(0.0, min(1.0, live_scale))
        if live is None:
            live_scale = 0.0
        dimmed = bool(dimmed)
        if (
            live == self._live_angle
            and dimmed == self._dimmed
            and abs(live_scale - self._live_scale) <= 1e-12
        ):
            return
        self._live_angle = live
        self._live_scale = live_scale
        self._dimmed = dimmed
        self.update()

    def _metrics(self):
        cx = self.width() / 2.0
        cy = self.height() / 2.0
        # Reserve room for labels on all four sides so quarter-period labels
        # are never clipped.
        margin = 24.0
        radius = max(12.0, min(self.width(), self.height()) / 2.0 - margin)
        return cx, cy, radius

    def _full_span(self) -> int:
        return max(1, self.maximum() - self.minimum() + 1)

    def _angle(self) -> float:
        frac = (self.value() - self.minimum()) / self._full_span()
        return -math.pi + frac * 2.0 * math.pi

    def _set_from_position(self, pos):
        cx, cy, _ = self._metrics()
        dx = pos.x() - cx
        dy = pos.y() - cy
        angle = math.atan2(-dy, dx)
        if angle >= math.pi - 1e-9:
            angle = -math.pi
        frac = (angle + math.pi) / (2.0 * math.pi)
        lo, hi = self.minimum(), self.maximum()
        span = self._full_span()
        tick = int(round(frac * span))
        tick = max(0, min(span - 1, tick))
        self.setValue(max(lo, min(hi, lo + tick)))
        self.update()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.setFocus()
            self._set_from_position(event.position())
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if event.buttons() & Qt.MouseButton.LeftButton:
            self._set_from_position(event.position())
            event.accept()
            return
        super().mouseMoveEvent(event)

    def keyPressEvent(self, event):
        step = max(1, self._full_span() // 100)
        if event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Down):
            self.setValue(max(self.minimum(), self.value() - step))
            self.update()
            event.accept()
            return
        if event.key() in (Qt.Key.Key_Right, Qt.Key.Key_Up):
            self.setValue(min(self.maximum(), self.value() + step))
            self.update()
            event.accept()
            return
        super().keyPressEvent(event)

    @staticmethod
    def _draw_arrow(painter, cx, cy, angle, length, color, width):
        ux = math.cos(angle)
        uy = -math.sin(angle)
        ex = cx + length * ux
        ey = cy + length * uy
        pen = QPen(color, width)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.drawLine(QPointF(cx, cy), QPointF(ex, ey))

        head_len = min(11.0, 0.24 * max(0.0, length))
        if head_len >= 0.8:
            head_angle = math.radians(28)
            left_angle = angle + math.pi - head_angle
            right_angle = angle + math.pi + head_angle
            p1 = QPointF(
                ex + head_len * math.cos(left_angle),
                ey - head_len * math.sin(left_angle),
            )
            p2 = QPointF(
                ex + head_len * math.cos(right_angle),
                ey - head_len * math.sin(right_angle),
            )
            painter.drawLine(QPointF(ex, ey), p1)
            painter.drawLine(QPointF(ex, ey), p2)
        return ex, ey

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        cx, cy, radius = self._metrics()
        label_font = QFont(painter.font())
        label_font.setPointSize(7)
        painter.setFont(label_font)
        fm = painter.fontMetrics()

        # Full circle track
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(BORDER), 2))
        painter.drawEllipse(QPointF(cx, cy), radius, radius)

        # Neutral full-circle track (psi covers the whole circle)
        polygon = QPolygonF()
        for idx in range(181):
            angle = -math.pi + (idx / 180.0) * 2.0 * math.pi
            polygon.append(QPointF(
                cx + radius * math.cos(angle),
                cy - radius * math.sin(angle),
            ))
        painter.setPen(QPen(QColor(BORDER_HOVER), 3))
        painter.drawPolyline(polygon)

        # Cardinal tick marks
        painter.setPen(QPen(QColor(AXIS_COLOR), 1))
        for angle in (-math.pi, -math.pi / 2.0, 0.0, math.pi / 2.0):
            x1 = cx + (radius - 6) * math.cos(angle)
            y1 = cy - (radius - 6) * math.sin(angle)
            x2 = cx + (radius + 3) * math.cos(angle)
            y2 = cy - (radius + 3) * math.sin(angle)
            painter.drawLine(QPointF(x1, y1), QPointF(x2, y2))

        # Starting flow-direction arrow (psi), drawn a little shorter so the
        # instantaneous arrow remains visible even when directions coincide.
        psi = self._angle()
        alpha = 145 if self._dimmed else 255
        start_color = QColor(ORANGE)
        start_color.setAlpha(alpha)
        start_len = radius * 0.82
        self._draw_arrow(
            painter, cx, cy, psi, start_len, start_color, 3.0
        )

        # Instantaneous external-flow arrow (distinct colour).  Its length is
        # scaled by the relative flow amplitude so the direction change through
        # zero is smooth.  The psi arrow above always keeps unit norm.
        if self._live_angle is not None and self._live_scale > 1e-4:
            live_color = QColor(BLUE)
            live_color.setAlpha(175 if self._dimmed else 255)
            live_len = radius * 0.98 * self._live_scale
            lx, ly = self._draw_arrow(
                painter, cx, cy, self._live_angle, live_len,
                live_color, 2.6,
            )
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(live_color)
            painter.drawEllipse(
                QPointF(lx, ly),
                max(1.5, 4.0 * self._live_scale),
                max(1.5, 4.0 * self._live_scale),
            )

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(TEXT))
        painter.drawEllipse(QPointF(cx, cy), 4, 4)

        # Quarter-period labels, positioned from the font metrics so they stay
        # completely inside the widget.
        painter.setPen(QColor(MUTED))
        baseline_mid = cy + (fm.ascent() - fm.descent()) / 2.0
        zero_w = fm.horizontalAdvance("0")
        painter.drawText(
            QPointF(cx + radius + 4.0, baseline_mid), "0"
        )
        top_w = fm.horizontalAdvance("+π/2")
        painter.drawText(
            QPointF(cx - top_w / 2.0, cy - radius - 5.0), "+π/2"
        )
        bot_w = fm.horizontalAdvance("-π/2")
        painter.drawText(
            QPointF(cx - bot_w / 2.0, cy + radius + 5.0 + fm.ascent()),
            "-π/2",
        )
        left_w = fm.horizontalAdvance("±π")
        painter.drawText(
            QPointF(cx - radius - 4.0 - left_w, baseline_mid), "±π"
        )
        # No numeric angle value at the centre: the arrows and labels are enough
        # and the value box beside the dial remains readable/editable.
        _ = zero_w
        painter.end()
