"""Reusable automatic corner placement for plot legends.

A legend is placed in the corner of the plot viewport with the least overlap
with visible plot data and reference lines.  Callers that animate a plot can
cache the chosen corner across frames/iterations so the legend stays in one
position for the whole animation.
"""

from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QPointF, QRect

CORNER_ORDER = (
    "top-right",
    "top-left",
    "bottom-right",
    "bottom-left",
)
DEFAULT_MARGIN = 8

_MAX_SAMPLE_POINTS = 192
_POINT_WEIGHT = 1
_LINE_WEIGHT = 10


def plot_viewport_rect(graphics_widget, plot_item) -> QRect:
    """Return the plot's ViewBox rectangle in widget viewport coordinates."""
    try:
        vb_rect = plot_item.vb.sceneBoundingRect()
        top_left = graphics_widget.mapFromScene(vb_rect.topLeft())
        bottom_right = graphics_widget.mapFromScene(vb_rect.bottomRight())
        rect = QRect(top_left, bottom_right).normalized()
        viewport_rect = graphics_widget.viewport().rect()
        return rect.intersected(viewport_rect)
    except Exception:
        return QRect()


def pyqtgraph_legend_size(legend) -> tuple[int, int]:
    """Return the rendered pixel size of a pyqtgraph LegendItem."""
    if legend is None:
        return (0, 0)
    try:
        layout = getattr(legend, "layout", None)
        if layout is not None:
            layout.activate()
    except Exception:
        pass
    try:
        legend.adjustSize()
    except Exception:
        pass
    try:
        rect = legend.boundingRect()
        width = max(1, int(math.ceil(float(rect.width()))))
        height = max(1, int(math.ceil(float(rect.height()))))
        return (width, height)
    except Exception:
        return (0, 0)


def _sample_xy(xs, ys, max_points=_MAX_SAMPLE_POINTS):
    try:
        x_arr = np.asarray(xs, dtype=float).ravel()
        y_arr = np.asarray(ys, dtype=float).ravel()
    except Exception:
        return None
    count = min(x_arr.size, y_arr.size)
    if count <= 0:
        return None
    x_arr = x_arr[:count]
    y_arr = y_arr[:count]
    finite = np.isfinite(x_arr) & np.isfinite(y_arr)
    if not np.any(finite):
        return None
    x_arr = x_arr[finite]
    y_arr = y_arr[finite]
    count = x_arr.size
    if count >= 2:
        sample_count = min(int(max_points), max(2, count))
        if sample_count != count:
            sample = np.linspace(0.0, float(count - 1), sample_count)
            base = np.arange(count, dtype=float)
            x_arr = np.interp(sample, base, x_arr)
            y_arr = np.interp(sample, base, y_arr)
    return x_arr, y_arr


def _view_to_widget_transform(graphics_widget, plot_item):
    try:
        vb = plot_item.vb
        transform = vb.childTransform() * vb.sceneTransform()
        viewport_transform = getattr(
            graphics_widget, "viewportTransform", None
        )
        if callable(viewport_transform):
            transform = transform * viewport_transform()
        return transform
    except Exception:
        return None


def _item_data_xy(item):
    getter = getattr(item, "getData", None)
    if not callable(getter):
        return None
    try:
        data = getter()
    except Exception:
        return None
    if not isinstance(data, (tuple, list)) or len(data) < 2:
        return None
    return data[0], data[1]


def _collect_plot_clutter(
    plot_item, graphics_widget, extra_series=()
):
    rect = plot_viewport_rect(graphics_widget, plot_item)
    if not rect.isValid() or rect.width() <= 0 or rect.height() <= 0:
        return rect, [], [], []
    transform = _view_to_widget_transform(graphics_widget, plot_item)
    if transform is None:
        return rect, [], [], []

    points = []
    vertical_lines = []
    horizontal_lines = []

    def add_series(xs, ys):
        sampled = _sample_xy(xs, ys)
        if sampled is None:
            return
        x_arr, y_arr = sampled
        try:
            for x, y in zip(x_arr.tolist(), y_arr.tolist()):
                mapped = transform.map(QPointF(float(x), float(y)))
                px, py = float(mapped.x()), float(mapped.y())
                if math.isfinite(px) and math.isfinite(py):
                    points.append((px, py))
        except Exception:
            pass

    for item in list(getattr(plot_item, "items", ()) or ()):
        try:
            if not item.isVisible():
                continue
        except Exception:
            pass
        if isinstance(item, pg.InfiniteLine):
            try:
                pos = float(item.value())
                angle = abs(float(getattr(item, "angle", 0.0))) % 180.0
                if not math.isfinite(pos):
                    continue
                if abs(angle - 90.0) < 1e-6:
                    mapped = transform.map(QPointF(pos, 0.0))
                    if math.isfinite(mapped.x()):
                        vertical_lines.append(float(mapped.x()))
                elif angle < 1e-6 or abs(angle - 180.0) < 1e-6:
                    mapped = transform.map(QPointF(0.0, pos))
                    if math.isfinite(mapped.y()):
                        horizontal_lines.append(float(mapped.y()))
            except Exception:
                pass
            continue
        data = _item_data_xy(item)
        if data is not None:
            add_series(data[0], data[1])

    for series in extra_series or ():
        try:
            xs, ys = series
        except Exception:
            continue
        add_series(xs, ys)

    return rect, points, vertical_lines, horizontal_lines


def _corner_rects(rect, width, height, margin):
    left = rect.left() + margin
    top = rect.top() + margin
    right = rect.right() - width - margin + 1
    bottom = rect.bottom() - height - margin + 1
    return {
        "top-right": QRect(right, top, width, height),
        "top-left": QRect(left, top, width, height),
        "bottom-right": QRect(right, bottom, width, height),
        "bottom-left": QRect(left, bottom, width, height),
    }


def auto_legend_corner(
    plot_item,
    graphics_widget,
    legend_size,
    *,
    margin=DEFAULT_MARGIN,
    extra_series=(),
    view_rect=None,
) -> str:
    """Choose the least-occupied corner of the plot for a legend."""
    if view_rect is None:
        rect = plot_viewport_rect(graphics_widget, plot_item)
    else:
        rect = QRect(view_rect)
    if not rect.isValid() or rect.width() <= 0 or rect.height() <= 0:
        return CORNER_ORDER[0]

    try:
        width = int(math.ceil(float(legend_size[0])))
        height = int(math.ceil(float(legend_size[1])))
    except Exception:
        width, height = 1, 1
    width = max(1, min(width, max(1, rect.width() - 2 * margin)))
    height = max(1, min(height, max(1, rect.height() - 2 * margin)))

    candidates = _corner_rects(rect, width, height, margin)
    _, points, vertical_lines, horizontal_lines = _collect_plot_clutter(
        plot_item, graphics_widget, extra_series=extra_series
    )

    best_corner = CORNER_ORDER[0]
    best_score = None
    for order, name in enumerate(CORNER_ORDER):
        candidate = candidates[name]
        padded = candidate.adjusted(-4, -4, 4, 4)
        left = float(padded.left())
        right = float(padded.right())
        top = float(padded.top())
        bottom = float(padded.bottom())
        point_hits = sum(
            1
            for px, py in points
            if left <= px <= right and top <= py <= bottom
        )
        line_hits = sum(
            1 for line_x in vertical_lines if left <= line_x <= right
        ) + sum(
            1 for line_y in horizontal_lines if top <= line_y <= bottom
        )
        score = (
            _POINT_WEIGHT * point_hits + _LINE_WEIGHT * line_hits,
            order,
        )
        if best_score is None or score < best_score:
            best_score = score
            best_corner = name
    return best_corner


_ANCHOR_POINTS = {
    "top-right": ((1, 0), (1, 0), -1, 1),
    "top-left": ((0, 0), (0, 0), 1, 1),
    "bottom-right": ((1, 1), (1, 1), -1, -1),
    "bottom-left": ((0, 1), (0, 1), 1, -1),
}


def anchor_pyqtgraph_legend(
    plot_item, legend, corner, *, margin=DEFAULT_MARGIN
) -> str:
    """Anchor *legend* at *corner* inside *plot_item*'s ViewBox."""
    if legend is None:
        return str(corner or CORNER_ORDER[0])
    corner = str(corner or "")
    if corner not in _ANCHOR_POINTS:
        corner = CORNER_ORDER[0]
    item_pos, parent_pos, dx, dy = _ANCHOR_POINTS[corner]
    offset = (dx * margin, dy * margin)
    try:
        legend.anchor(
            itemPos=item_pos, parentPos=parent_pos, offset=offset
        )
    except Exception:
        try:
            legend.setOffset(offset)
        except Exception:
            pass
    return corner


def place_pyqtgraph_legend(
    plot_item,
    legend,
    graphics_widget,
    *,
    corner=None,
    margin=DEFAULT_MARGIN,
    extra_series=(),
) -> str:
    """Place *legend* automatically (or at *corner*) and return the corner."""
    if corner is None:
        corner = auto_legend_corner(
            plot_item,
            graphics_widget,
            pyqtgraph_legend_size(legend),
            margin=margin,
            extra_series=extra_series,
        )
    return anchor_pyqtgraph_legend(
        plot_item, legend, corner, margin=margin
    )


__all__ = [
    "CORNER_ORDER",
    "DEFAULT_MARGIN",
    "anchor_pyqtgraph_legend",
    "auto_legend_corner",
    "place_pyqtgraph_legend",
    "plot_viewport_rect",
    "pyqtgraph_legend_size",
]
