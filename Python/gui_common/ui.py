"""Small shared Qt/pyqtgraph presentation helpers."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from pyqtgraph.graphicsItems.LegendItem import ItemSample, drawSymbol
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap, QPolygonF
from PySide6.QtWidgets import QComboBox, QLabel

from .markdown_math import md_latex
from .theme import DISABLED, TEXT


class NoWheelComboBox(QComboBox):
    """Combo box that ignores mouse-wheel changes until the user clicks it.

    Scrolling inside long parameter panels or pass tables should scroll the
    surrounding view rather than silently changing a dropdown value.  The
    dropdown can still be opened and changed with an explicit click.
    """

    def wheelEvent(self, event):
        event.ignore()


class TraceLegendSample(ItemSample):
    """Legend swatch drawn from the same style options as the actual trace.

    PyQtGraph's default :class:`ItemSample` reads symbol style from the child
    ``scatter.opts``. Before a curve has received data, that child still holds
    its default purple brush even though the ``PlotDataItem`` itself is already
    configured with the real trace colour. Reading the item's own options here
    keeps the legend representation identical to the rendered trace.
    """

    def paint(self, painter, *args):
        item = self.item
        opts = getattr(item, "opts", {}) or {}
        if opts.get("antialias"):
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if not item.isVisible():
            super().paint(painter, *args)
            return

        if not isinstance(item, pg.ScatterPlotItem):
            pen = opts.get("pen")
            if pen is not None:
                painter.setPen(pg.mkPen(pen))
                painter.drawLine(0, 11, 20, 11)
            if (
                opts.get("fillLevel", None) is not None
                and opts.get("fillBrush", None) is not None
            ):
                painter.setBrush(pg.mkBrush(opts["fillBrush"]))
                painter.setPen(pg.mkPen(opts["pen"]))
                painter.drawPolygon(QPolygonF([
                    QPointF(2, 18), QPointF(18, 2), QPointF(18, 18),
                ]))
            symbol = opts.get("symbol")
            if symbol is not None:
                size = opts.get("symbolSize", 10)
                symbol_pen = opts.get("symbolPen", opts.get("pen"))
                symbol_brush = opts.get("symbolBrush", opts.get("pen"))
                painter.save()
                try:
                    painter.translate(10, 10)
                    drawSymbol(
                        painter,
                        symbol,
                        size,
                        pg.mkPen(symbol_pen),
                        pg.mkBrush(symbol_brush),
                    )
                finally:
                    painter.restore()
            return

        symbol = opts.get("symbol", "o")
        if symbol is not None:
            painter.save()
            try:
                painter.translate(10, 10)
                drawSymbol(
                    painter,
                    symbol,
                    opts.get("size", 10),
                    pg.mkPen(opts.get("pen")),
                    pg.mkBrush(opts.get("brush")),
                )
            finally:
                painter.restore()


# Historical private name retained for compatibility.
_TraceLegendSample = TraceLegendSample


def rich_label(markdown_text: str, font_px: int = 14,
               color: str = TEXT) -> QLabel:
    label = QLabel()
    label.setTextFormat(Qt.TextFormat.RichText)
    label.setText(md_latex(markdown_text, color=color, font_px=font_px))
    return label


_rich_label = rich_label


def _make_playback_icon(kind: str) -> QIcon:
    size = 32

    def draw(color: str) -> QPixmap:
        pixmap = QPixmap(size, size)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(color))
        s = float(size)
        if kind == "play":
            painter.drawPolygon(QPolygonF([
                QPointF(0.31 * s, 0.21 * s),
                QPointF(0.81 * s, 0.50 * s),
                QPointF(0.31 * s, 0.79 * s),
            ]))
        else:
            bar_w = 0.20 * s
            bar_h = 0.58 * s
            top = 0.21 * s
            painter.drawRoundedRect(
                QRectF(0.27 * s, top, bar_w, bar_h), 1.5, 1.5
            )
            painter.drawRoundedRect(
                QRectF(0.53 * s, top, bar_w, bar_h), 1.5, 1.5
            )
        painter.end()
        return pixmap

    icon = QIcon()
    icon.addPixmap(draw(TEXT), QIcon.Mode.Normal, QIcon.State.Off)
    icon.addPixmap(draw(DISABLED), QIcon.Mode.Disabled, QIcon.State.Off)
    return icon


def play_icon() -> QIcon:
    return _make_playback_icon("play")


def pause_icon() -> QIcon:
    return _make_playback_icon("pause")


_play_icon = play_icon
_pause_icon = pause_icon


def downsample_xy(x, y, max_points: int = 20000):
    """Return finite, optionally decimated 1D series for display."""
    try:
        x_arr = np.asarray(x, dtype=float).ravel()
        y_arr = np.asarray(y, dtype=float).ravel()
    except (TypeError, ValueError):
        return np.array([], dtype=float), np.array([], dtype=float)
    n = min(x_arr.size, y_arr.size)
    if n == 0:
        return x_arr[:0], y_arr[:0]
    x_arr = x_arr[:n]
    y_arr = y_arr[:n]
    finite = np.isfinite(x_arr) & np.isfinite(y_arr)
    if not finite.all():
        x_arr = x_arr[finite]
        y_arr = y_arr[finite]
        n = x_arr.size
    if n > max_points:
        indices = np.linspace(0, n - 1, max_points).round().astype(int)
        x_arr = x_arr[indices]
        y_arr = y_arr[indices]
    return x_arr, y_arr


_downsample_xy = downsample_xy


def clear_curve(curve):
    """Clear a PlotDataItem and any stale scatter data kept hidden."""
    try:
        curve.setData([], [])
    except Exception:
        pass
    scatter = getattr(curve, "scatter", None)
    if scatter is not None:
        try:
            scatter.setData([], [])
        except Exception:
            pass


_clear_curve = clear_curve


def set_curve_data(curve, x, y, *, color=None, symbol=None):
    x_arr, y_arr = downsample_xy(x, y)
    try:
        log_mode = curve.opts.get("logMode", [False, False])
        x_log, y_log = bool(log_mode[0]), bool(log_mode[1])
    except Exception:
        x_log = y_log = False
    if x_log or y_log:
        mask = np.ones(x_arr.shape, dtype=bool)
        if x_log:
            mask &= x_arr > 0.0
        if y_log:
            mask &= y_arr > 0.0
        x_arr = x_arr[mask]
        y_arr = y_arr[mask]
    if x_arr.size == 0:
        clear_curve(curve)
        return
    kwargs = {"connect": "finite", "symbol": symbol}
    if symbol is not None:
        kwargs.update(symbolBrush=color, symbolPen=color)
    curve.setData(x_arr, y_arr, **kwargs)


_set_curve_data = set_curve_data


def refresh_legend_samples(*legends):
    """Repaint legend swatches after trace data or styling changes."""
    for legend in legends:
        for sample, _label in getattr(legend, "items", []):
            try:
                sample.update()
            except Exception:
                pass


_refresh_legend_samples = refresh_legend_samples


class PlotTextCache:
    """Avoid repeated Markdown-to-HTML rendering for unchanged plot text."""

    def __init__(self):
        self._titles = {}
        self._axis_labels = {}

    def set_title(self, plot, markdown_text: str, font_px: int = 15,
                  color: str = TEXT):
        key = id(plot)
        state = (markdown_text, font_px, color)
        if self._titles.get(key) == state:
            return
        self._titles[key] = state
        if markdown_text:
            plot.setTitle(md_latex(
                markdown_text, color=color, font_px=font_px
            ))
        else:
            plot.setTitle("")

    def set_axis_label(self, plot, axis: str, markdown_text: str,
                       font_px: int = 14, color: str = TEXT):
        key = (id(plot), axis)
        state = (markdown_text, font_px, color)
        if self._axis_labels.get(key) == state:
            return
        self._axis_labels[key] = state
        if markdown_text:
            plot.setLabel(
                axis, md_latex(markdown_text, color=color, font_px=font_px)
            )
        else:
            plot.setLabel(axis, "")
