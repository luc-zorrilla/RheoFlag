"""Circular direction dial for the flow angle psi."""

import math

from PySide6.QtCore import QPointF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QSlider


class FlowDirectionDial(QSlider):
    """A circular slider that shows the flow direction over the full circle.

    The underlying QSlider value runs from 0 to maximum and represents
    psi = (-pi ... +pi), with +pi excluded (the top tick corresponds to the
    angle just below +pi). The dial wraps around continuously.
    """

    def __init__(self, parent=None):
        super().__init__(Qt.Orientation.Horizontal, parent)
        self.setFixedSize(116, 116)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def sizeHint(self):
        return QSize(116, 116)

    def minimumSizeHint(self):
        return QSize(116, 116)

    def _metrics(self):
        cx = self.width() / 2.0
        cy = self.height() / 2.0
        radius = min(self.width(), self.height()) / 2.0 - 20.0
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

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        cx, cy, radius = self._metrics()

        # Full circle track
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor("#283548"), 2))
        painter.drawEllipse(QPointF(cx, cy), radius, radius)

        # Colored full-circle arc (psi covers the whole circle)
        polygon = QPolygonF()
        for idx in range(181):
            angle = -math.pi + (idx / 180.0) * 2.0 * math.pi
            polygon.append(QPointF(
                cx + radius * math.cos(angle),
                cy - radius * math.sin(angle),
            ))
        painter.setPen(QPen(QColor("#6cb6ff"), 5))
        painter.drawPolyline(polygon)

        # Cardinal tick marks
        painter.setPen(QPen(QColor("#6f8198"), 1))
        for angle in (-math.pi, -math.pi / 2.0, 0.0, math.pi / 2.0):
            x1 = cx + (radius - 7) * math.cos(angle)
            y1 = cy - (radius - 7) * math.sin(angle)
            x2 = cx + (radius + 3) * math.cos(angle)
            y2 = cy - (radius + 3) * math.sin(angle)
            painter.drawLine(QPointF(x1, y1), QPointF(x2, y2))

        # Flow-direction arrow
        psi = self._angle()
        ux, uy = math.cos(psi), -math.sin(psi)
        ex = cx + radius * ux
        ey = cy + radius * uy
        painter.setPen(QPen(QColor("#ff7b8a"), 3))
        painter.drawLine(QPointF(cx, cy), QPointF(ex, ey))

        head_len = 10.0
        head_angle = math.radians(28)
        left_angle = psi + math.pi - head_angle
        right_angle = psi + math.pi + head_angle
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

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#6cb6ff"))
        painter.drawEllipse(QPointF(cx, cy), 4, 4)
        painter.setBrush(QColor("#ff7b8a"))
        painter.drawEllipse(QPointF(ex, ey), 5, 5)

        # Labels in multiples of pi
        painter.setPen(QColor("#a3b4c9"))
        font = QFont(painter.font())
        font.setPointSize(7)
        painter.setFont(font)
        painter.drawText(QPointF(cx + radius - 2, cy + 3), "0")
        painter.drawText(QPointF(cx - 11, cy - radius - 4), "+π/2")
        painter.drawText(QPointF(cx - 11, cy + radius + 11), "-π/2")
        painter.drawText(QPointF(cx - radius - 20, cy + 3), "±π")
        value_pi = psi / math.pi
        painter.drawText(QPointF(cx - 16, cy + 3), f"{value_pi:.2f}π")
        painter.end()
